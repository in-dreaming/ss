/**
 * §2.1 — ONE geometry/depth trace shared by AO, diffuse GI and rough specular.
 *
 * A single WebGPU compute kernel writes, per half-resolution logical cell:
 *   - `u32` visibility bitmask (bits 0..15 primary, 16..31 peeled layer) into a
 *     real `array<u32>` storage buffer (NOT a float-encoded fake bitmask);
 *   - `vec4` field0 = (AO, bentNormal.x, bentNormal.y, coneSpread);
 *   - `vec4` field1 = (dominantHitUV.x, dominantHitUV.y, confidence, validity);
 *   - `vec4` field2 = (filteredDepth, primaryZ, peeledZ, geometryMask);
 *   - ONE `array<u32>` of `cellCount * 16` packed PER-SECTOR hit UVs. Each
 *     entry packs (u16 u, u16 v) (`0` = pure sky / off-screen / behind-plane
 *     miss sentinel) so the horizons found by this single trace can be gathered
 *     directionally by P07a without collapsing the hemisphere to one hit or
 *     leaking background radiance from behind the receiver tangent plane.
 *
 * Downstream passes read these storage buffers with `storage(...).toReadOnly()`
 * and NEVER repeat a horizon search or a `viewPositionAt()` reconstruction.
 * `P04a_AODepth`, `P07a_Transport` and `P07e_RoughSpecular` therefore consume
 * exactly the same `u32` mask — this is the `shared_representation` contract.
 */
import { Vector2, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  acos,
  asComputeRenderer,
  bitAnd,
  bitOr,
  clamp,
  cos,
  cross,
  decodeNormal,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  fract,
  instanceIndex,
  int,
  length,
  max,
  min,
  mix,
  mod,
  normalize,
  select,
  shiftLeft,
  shiftRight,
  sin,
  step,
  storage,
  StorageBufferAttribute,
  textureLevel,
  uint,
  uniform,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  DEEP_LAYER_BIT_OFFSET,
  VISIBILITY_BINS,
  VISIBILITY_STEPS,
  sectorElevation,
  sectorWeight,
} from './visibilityBitmask.js';
import { selectNearestDepth2x2Tsl } from '../reconstruction/jointBilateralUpsample.js';
import { octDecode, octEncode } from '../materials/octNormal.js';

/** Ordering-only semantic signal: the compute pass writes storage, not an RT. */
export const SHARED_VISIBILITY_SIGNAL: LocalSignal = 'transport:SharedVisibility';
/** Second-layer peeled geometry + matched radiance MRT written by `P04j_DepthPeel`. */
export const DEEP_LAYER_SIGNAL: LocalSignal = 'gi:DeepLayer';

export interface SharedVisibilityUniforms {
  readonly grid: TslUniform<Vector2>;
  readonly activeCells: TslUniform<number>;
  readonly resolution: TslUniform<Vector2>;
  readonly rotation: TslUniform<number>;
  /** §14.5 Screen Oracle per-batch radial R2 offset (0 during normal rendering). */
  readonly radialOffset: TslUniform<number>;
  readonly radiusScale: TslUniform<number>;
  readonly guardScale: TslUniform<Vector2>;
  readonly deepLayerOn: TslUniform<number>;
  readonly strictOn: TslUniform<number>;
  readonly enabled: TslUniform<number>;
  /** 1 only when `post:ImportanceFeedback` has been written since the last history reset. */
  readonly impHistoryValid: TslUniform<number>;
}

export interface SharedVisibilityStats {
  readonly cells: number;
  readonly maskMean: number;
  readonly openSectorFraction: number;
  readonly deepLayerFraction: number;
  readonly aoMean: number;
  readonly confidenceMean: number;
  readonly nonZeroMasks: number;
  /** Mean fraction of DISTINCT per-sector horizon hit UVs in [0,1]. */
  readonly distinctSectorHits: number;
}

const TAU = 6.283185307179586;

/** Reconstruct view-space position from a positive linear viewZ scalar. */
export function viewPositionFromLinearZ(
  sampleUV: TslNode,
  linearZ: TslNode,
  tanHalfFov: TslUniform<number>,
  aspect: TslUniform<number>,
): TslNode {
  const ndc = vec2(sampleUV.x.mul(2).sub(1), float(1).sub(sampleUV.y.mul(2)));
  return vec3(
    ndc.x.mul(tanHalfFov).mul(aspect).mul(linearZ),
    ndc.y.mul(tanHalfFov).mul(linearZ),
    linearZ.mul(-1),
  );
}

/** Reconstruct view-space position from the 1x fp16 sceneDepth sample. */
export function viewPositionFromSample(
  sampleUV: TslNode,
  sd: TslNode,
  tanHalfFov: TslUniform<number>,
  aspect: TslUniform<number>,
): TslNode {
  return viewPositionFromLinearZ(sampleUV, sd.g, tanHalfFov, aspect);
}

export class SharedVisibilityField {
  readonly uniforms: SharedVisibilityUniforms;
  readonly masksRead: TslStorageNode;
  readonly field0Read: TslStorageNode;
  readonly field1Read: TslStorageNode;
  readonly field2Read: TslStorageNode;
  /** §8.3: Co-located octahedral view-space normal + nearest Z for each 2×2 guide cell. */
  readonly guideNormalRead: TslStorageNode;
  readonly sectorHitsRead: TslStorageNode;

  private readonly session: RenderSession;
  private readonly maxGridWidth: number;
  private readonly maxGridHeight: number;
  private readonly capacityCells: number;
  private gridWidth: number;
  private gridHeight: number;
  private cellCount: number;
  private readonly masksAttribute: TslStorageAttribute;
  private readonly field0Attribute: TslStorageAttribute;
  private readonly field1Attribute: TslStorageAttribute;
  private readonly field2Attribute: TslStorageAttribute;
  private readonly guideNormalAttribute: TslStorageAttribute;
  private readonly sectorHitsAttribute: TslStorageAttribute;
  private readonly kernel: TslNode;

  constructor(session: RenderSession) {
    this.session = session;
    const { width, height } = session.platform;
    this.maxGridWidth = Math.max(2, Math.ceil(Math.max(width, 1920) / 2));
    this.maxGridHeight = Math.max(2, Math.ceil(Math.max(height, 1080) / 2));
    this.capacityCells = this.maxGridWidth * this.maxGridHeight;

    this.gridWidth = Math.min(this.maxGridWidth, Math.max(2, Math.ceil(width / 2)));
    this.gridHeight = Math.min(this.maxGridHeight, Math.max(2, Math.ceil(height / 2)));
    this.cellCount = this.gridWidth * this.gridHeight;

    this.uniforms = {
      grid: uniform(new Vector2(this.gridWidth, this.gridHeight)),
      activeCells: uniform(this.cellCount),
      resolution: uniform(new Vector2(width, height)),
      rotation: uniform(0),
      radialOffset: uniform(0),
      radiusScale: uniform(1),
      guardScale: uniform(new Vector2(1, 1)),
      deepLayerOn: uniform(0),
      strictOn: uniform(1),
      enabled: uniform(1),
      impHistoryValid: uniform(0),
    };
    session.registerUniforms({
      visGrid: this.uniforms.grid,
      visActiveCells: this.uniforms.activeCells,
      visResolution: this.uniforms.resolution,
      visRotation: this.uniforms.rotation,
      visRadiusScale: this.uniforms.radiusScale,
      visGuardScale: this.uniforms.guardScale,
      svDeepLayerOn: this.uniforms.deepLayerOn,
      svStrictOn: this.uniforms.strictOn,
      visEnabled: this.uniforms.enabled,
      visImpHistoryValid: this.uniforms.impHistoryValid,
    });

    this.masksAttribute = new StorageBufferAttribute(this.capacityCells, 1, Uint32Array) as TslStorageAttribute;
    this.field0Attribute = new StorageBufferAttribute(this.capacityCells, 4) as TslStorageAttribute;
    this.field1Attribute = new StorageBufferAttribute(this.capacityCells, 4) as TslStorageAttribute;
    this.field2Attribute = new StorageBufferAttribute(this.capacityCells, 4) as TslStorageAttribute;
    this.guideNormalAttribute = new StorageBufferAttribute(this.capacityCells, 4) as TslStorageAttribute;
    const sectorHitCapacity = this.capacityCells * VISIBILITY_BINS;
    this.sectorHitsAttribute = new StorageBufferAttribute(
      sectorHitCapacity, 1, Uint32Array,
    ) as TslStorageAttribute;

    const masksWrite = storage(this.masksAttribute, 'uint', this.capacityCells);
    const field0Write = storage(this.field0Attribute, 'vec4', this.capacityCells);
    const field1Write = storage(this.field1Attribute, 'vec4', this.capacityCells);
    const field2Write = storage(this.field2Attribute, 'vec4', this.capacityCells);
    const guideNormalWrite = storage(this.guideNormalAttribute, 'vec4', this.capacityCells);
    const sectorHitsWrite = storage(this.sectorHitsAttribute, 'uint', sectorHitCapacity);
    this.masksRead = storage(this.masksAttribute, 'uint', this.capacityCells).toReadOnly();
    this.field0Read = storage(this.field0Attribute, 'vec4', this.capacityCells).toReadOnly();
    this.field1Read = storage(this.field1Attribute, 'vec4', this.capacityCells).toReadOnly();
    this.field2Read = storage(this.field2Attribute, 'vec4', this.capacityCells).toReadOnly();
    this.guideNormalRead = storage(this.guideNormalAttribute, 'vec4', this.capacityCells).toReadOnly();
    this.sectorHitsRead = storage(this.sectorHitsAttribute, 'uint', sectorHitCapacity).toReadOnly();

    // `gi:DeepLayer` is a 2-attachment RGBA16F MRT:
    //   attachment #0 (`output`):  (encoded view normal.rgb, positive linear viewZ)
    //   attachment #1 (`deepRad`): (matched direct+emissive radiance.rgb, valid)
    // Created eagerly so its Texture identities are stable for the compute kernel.
    const deepTarget = session.ensureLocalSignalTarget(DEEP_LAYER_SIGNAL, 'render', {
      count: 2,
      depth: true,
      hdr: true,
    });
    if (deepTarget.textures[0]) deepTarget.textures[0].name = 'output';
    if (deepTarget.textures[1]) deepTarget.textures[1].name = 'deepRad';
    const deepTex = deepTarget.textures[0]!;
    const sceneDepthTex = session.sceneDepth.textures[0]!;
    const g1Tex = session.gbuffer.textures[1]!;
    const f = session.frameUniforms;
    const u = this.uniforms;

    this.kernel = Fn(() => {
      If(float(instanceIndex).lessThan(u.activeCells), () => {
        const cell = float(instanceIndex);
        const gx = mod(cell, u.grid.x);
        const gy = floor(cell.div(u.grid.x));
        // §8.3 (`three.js#35641` DepthAwareDownsample): pick the nearest valid
        // geometry texel within each 2×2 full-res block and fetch its co-located
        // normal — never average foreground & background depths across silhouettes.
        const nearRep = selectNearestDepth2x2Tsl(sceneDepthTex, gx, gy, u.resolution);
        const baseUV = nearRep.uv;

        const sd = textureLevel(sceneDepthTex, baseUV, 0);
        const centerZ = nearRep.linearZ;
        const centerPos = viewPositionFromSample(baseUV.sub(f.jitter), sd, f.camTanHalfFov, f.camAspect);
        const n = session.decodeGBufferNormalLevel(baseUV, 0);
        const guideOctN = octEncode(n);
        const ref = select(abs(n.y).greaterThan(0.95), vec3(1, 0, 0), vec3(0, 1, 0));
        const tangent = normalize(cross(ref, n));
        const bitangent = cross(n, tangent);
        const geom = nearRep.geom;

        // §13.1 T14 Strict Isolation: P04f feeds AOFilteredDepth -> P05a -> SourceRadiance,
        // so P04f MUST remain strictly independent of post:ImportanceFeedback (which is consumed
        // downstream by P15_TemporalOutput after P06_Source). This guarantees bit-exact
        // SourceRadiance maxAbsDiff === 0.00e+0 even when ALL 14 post passes (incl. DOF & MB) are ON.
        const worldRadius = clamp(centerZ.mul(0.16), 0.12, 2.0).mul(u.radiusScale);
        const bounceReach = clamp(centerZ.mul(0.32), 0.35, 2.4).mul(u.radiusScale);
        const uvPerMetre = vec2(
          float(1).div(max(f.camTanHalfFov.mul(f.camAspect).mul(centerZ).mul(2), float(0.0001))),
          float(1).div(max(f.camTanHalfFov.mul(centerZ).mul(2), float(0.0001))),
        );

        const edgeX = float(1).sub(u.guardScale.x).mul(0.5);
        const edgeY = float(1).sub(u.guardScale.y).mul(0.5);
        const hasGuard = step(float(0.0005), max(edgeX, edgeY));
        const deepAllowed = u.deepLayerOn.mul(float(1).sub(u.strictOn)).mul(geom);

        const mask = uint(0).toVar('visMask');
        const openSum = float(0).toVar('visOpen');
        const weightSum = float(0).toVar('visWeight');
        const bent = vec3(0, 0, 0).toVar('visBent');
        const hitUV = vec2(baseUV.x, baseUV.y).toVar('visHitUV');
        const hitWeight = float(0).toVar('visHitWeight');
        const depthSum = sd.r.toVar('visDepthSum');
        const depthWeight = float(1).toVar('visDepthWeight');
        const confSum = float(0).toVar('visConfSum');
        const maxPeeledZ = float(0).toVar('visMaxPeeledZ');

        // Frame-invariant per-cell 2D spatial Interleaved Gradient Noise (Jimenez 2014):
        // uniformly randomises sector azimuth AND radial step offset across pixels,
        // breaking coherent silhouette replicas (which the 3-level SVGF À-Trous
        // wavelet denoiser in P07b then integrates into smooth continuous GI).
        const ign1 = fract(
          float(52.9829189).mul(fract(gx.mul(0.06711056).add(gy.mul(0.00583715)))),
        );
        const ign2 = fract(
          float(52.9829189).mul(fract(gx.mul(0.00583715).add(gy.mul(0.06711056)).add(0.381966))).add(u.radialOffset),
        );
        const radialJitter = ign2.mul(0.84).add(0.08);

        // §10.3 Warp-uniform VRRT tile class (all 64 threads in an 8x8 tile share the
        // exact same class: 0 = Stable half-rate 8x3, 1 = Normal 16x3, 2 = Unstable 16x4).
        // CRITICAL: `activeSteps` normalises `uNorm` to [0, 1] for BOTH 3-step and 4-step
        // tiers so Stable/Normal/Unstable tiles span the EXACT SAME near-field `worldRadius`
        // and far-field `bounceReach` (zero 16x16 brightness seam at silhouette boundaries!).
        // On Stable tiles, `azimuthSpan` widens to `TAU / 8` so the 8 even bins uniformly
        // cover the entire [0, 2pi) circle across neighboring IGN pixels with zero bias.
        const vrrtClass = session.vrrt.readTileClassForHalfCell(gx, gy);
        const vrrtOn = session.vrrt.uniforms.enabled;
        const isStableTile = vrrtOn.greaterThan(0.5).and(vrrtClass.lessThan(uint(1)));
        const isFullSteps = vrrtOn.lessThan(0.5).or(vrrtClass.greaterThan(uint(1)));
        const activeSteps = select(isFullSteps, float(VISIBILITY_STEPS), float(VISIBILITY_STEPS - 1));
        const activeAzimuthJitter = ign1.mul(
          select(isStableTile, float(TAU / (VISIBILITY_BINS / 2)), float(TAU / VISIBILITY_BINS)),
        );
        const prevEvenPacked = uint(0).toVar('visPrevPacked');
        const prevEvenBlocked = float(0).toVar('visPrevBlocked');
        const prevEvenSmoothOpen = float(1).toVar('visPrevSmoothOpen');
        const prevEvenDeepBlocked = float(0).toVar('visPrevDeepBlocked');
        const prevEvenConf = float(1).toVar('visPrevConf');
        const prevEvenBestUV = vec2(baseUV.x, baseUV.y).toVar('visPrevBestUV');

        for (let bin = 0; bin < VISIBILITY_BINS; bin += 1) {
          const baseAngle = float((TAU * (bin + 0.5)) / VISIBILITY_BINS).add(u.rotation);
          const angle = float((TAU * bin) / VISIBILITY_BINS).add(activeAzimuthJitter).add(u.rotation);
          const dir2 = vec2(cos(angle), sin(angle));
          const unjitteredDir2 = vec2(cos(baseAngle), sin(baseAngle));
          const w = sectorWeight(bin, VISIBILITY_BINS);
          const zenith = sectorElevation(bin);
          const sinZ = Math.sin(zenith);
          const cosZ = Math.cos(zenith);
          const isOddBin = (bin & 1) === 1;

          const horizon = float(0).toVar('visHorizon');
          const bestUV = vec2(baseUV.x, baseUV.y).toVar('visBestUV');
          const farUV = vec2(baseUV.x, baseUV.y).toVar('visFarUV');
          const farValid = float(0).toVar('visFarValid');
          const deepHorizon = float(0).toVar('visDeepHorizon');
          const bestDeepUV = vec2(baseUV.x, baseUV.y).toVar('visBestDeepUV');
          const sectorConf = float(1).toVar('visSectorConf');

          const traceSectorSteps = (): void => {
          for (let s = 1; s <= VISIBILITY_STEPS; s += 1) {
            const runStep = (): void => {
            const uNorm = float(s - 1).add(radialJitter).div(activeSteps);
            // Steps 1..2 stay tight inside `worldRadius` for crisp contact AO;
            // steps 3..4 expand smoothly up to `bounceReach` to gather room-scale GI.
            const r = mix(worldRadius.mul(uNorm), bounceReach.mul(uNorm.mul(uNorm)), uNorm);
            const rawTapUV = baseUV.add(dir2.mul(r).mul(uvPerMetre));
            const inTex = step(0.001, rawTapUV.x).mul(step(rawTapUV.x, 0.999))
              .mul(step(0.001, rawTapUV.y)).mul(step(rawTapUV.y, 0.999));
            const rawClampedUV = clamp(rawTapUV, vec2(0.001), vec2(0.999));
            // Snap horizon taps to exact 1x texel centres so `LinearFilter` on
            // `sceneDepth` never blends foreground/background silhouette depths
            // into phantom mid-air sheets (`doc §6.1`).
            const tapUV = floor(rawClampedUV.mul(u.resolution)).add(vec2(0.5)).div(u.resolution);

            // §2.6 Guard-band confidence measured at the deterministic near-field
            // `worldRadius` footprint (1 inside strict inset, smooth decay in outer ring).
            if (s === VISIBILITY_STEPS - 1) {
              const aoEndUV = baseUV.add(unjitteredDir2.mul(worldRadius).mul(uvPerMetre));
              const inAoTex = step(0.001, aoEndUV.x).mul(step(aoEndUV.x, 0.999))
                .mul(step(0.001, aoEndUV.y)).mul(step(aoEndUV.y, 0.999));
              const distEdgeX = min(aoEndUV.x, float(1).sub(aoEndUV.x));
              const distEdgeY = min(aoEndUV.y, float(1).sub(aoEndUV.y));
              const bandConfX = select(
                edgeX.greaterThan(0.0005),
                clamp(distEdgeX.div(max(edgeX, float(0.0005))), 0, 1),
                float(1),
              );
              const bandConfY = select(
                edgeY.greaterThan(0.0005),
                clamp(distEdgeY.div(max(edgeY, float(0.0005))), 0, 1),
                float(1),
              );
              sectorConf.assign(
                select(hasGuard.greaterThan(0.5), min(bandConfX, bandConfY), float(1)).mul(inAoTex),
              );
            }

            const tap = textureLevel(sceneDepthTex, tapUV, 0);
            const tapGeom = step(0.5, tap.a).mul(inTex);
            // Match `centerPos`'s unjittered reconstruction so TAA Halton jitter
            // never tilts flat walls into spurious horizon elevation noise.
            const tapPos = viewPositionFromSample(tapUV.sub(f.jitter), tap, f.camTanHalfFov, f.camAspect);
            const diff = tapPos.sub(centerPos);
            const dist = max(length(diff), float(0.02));
            const dirToTap = diff.div(dist);
            const cosN = dot(dirToTap, n);
            const elev = clamp(cosN.sub(0.03).div(0.97), 0, 1);
            // Smooth quadratic distance falloff: preserves crisp near-field contact AO
            // while cleanly eliminating floating dark halos behind distant silhouette edges.
            const distFrac = clamp(dist.div(max(worldRadius.mul(1.45), float(0.05))), 0, 1);
            const oneMinusDist = float(1).sub(distFrac);
            const rangeAtten = oneMinusDist.mul(oneMinusDist);
            const h = elev.mul(rangeAtten).mul(tapGeom);
            If(h.greaterThan(horizon), () => {
              horizon.assign(h);
              bestUV.assign(tapUV);
            });

            // Physical radiosity visibility gate for open-sector colour bleeding:
            // REQUIRE strictly positive receiver elevation (`cosN > 0.06`, rejecting
            // coplanar taps on the SAME wall so an emissive panel never stamps
            // shifted copies onto its own wall!) AND emitter facing (`cosEmit > 0.06`,
            // rejecting parallel same-facing box faces and back-faces).
            const tapN = session.decodeGBufferNormalLevel(tapUV, 0);
            const cosEmit = dot(dirToTap.negate(), tapN);
            If(
              tapGeom.greaterThan(0.5)
                .and(cosN.greaterThan(0.06))
                .and(cosEmit.greaterThan(0.06)),
              () => {
                farUV.assign(tapUV);
                farValid.assign(1);
              },
            );

            depthSum.addAssign(tap.r.mul(tapGeom));
            depthWeight.addAssign(tapGeom);

            // §2.6 Per-sector second-depth-layer horizon probe (`gi:DeepLayer#0`).
            If(deepAllowed.greaterThan(0.5), () => {
              const deepTap = textureLevel(deepTex, tapUV, 0);
              const deepZ = deepTap.a;
              const hasDeep = step(0.02, deepZ).mul(inTex);
              If(hasDeep.greaterThan(0.5), () => {
                const deepPos = viewPositionFromLinearZ(tapUV.sub(f.jitter), deepZ, f.camTanHalfFov, f.camAspect);
                const deepDiff = deepPos.sub(centerPos);
                const deepDist = max(length(deepDiff), float(0.02));
                const deepDir = deepDiff.div(deepDist);
                const deepElev = max(dot(deepDir, n), float(0));
                const deepN = normalize(decodeNormal(deepTap.rgb).add(vec3(0, 0, 0.0001)));
                // Accept parallel/angled front walls behind occluders (`dot(n, deepN) > -0.25`),
                // reject opposing back-shells (`selectDeepLayer` contract).
                const normalCompat = clamp(dot(n, deepN).add(0.25).div(0.75), 0, 1);
                const deepRange = clamp(
                  float(1).sub(deepDist.div(max(worldRadius.mul(2.0), float(0.05)))),
                  0,
                  1,
                );
                const dh = deepElev.mul(deepRange).mul(normalCompat);
                If(dh.greaterThan(deepHorizon), () => {
                  deepHorizon.assign(dh);
                  bestDeepUV.assign(tapUV);
                  maxPeeledZ.assign(max(maxPeeledZ, deepZ));
                });
              });
            });
            }; // end runStep

            if (s === VISIBILITY_STEPS) {
              If(isFullSteps, runStep);
            } else {
              runStep();
            }
          }
          }; // end traceSectorSteps

          const blocked = float(0).toVar('visBinBlocked');
          const smoothOpen = float(1).toVar('visBinSmoothOpen');
          const deepBlocked = float(0).toVar('visBinDeepBlocked');
          const packedSectorHit = uint(0).toVar('visBinPacked');
          const finalConf = float(1).toVar('visBinConf');

          const commitTracedSector = (): void => {
            traceSectorSteps();
            const b = step(0.12, horizon);
            const o = float(1).sub(b);
            // Continuous smoothstep occlusion for AO & BentNormal eliminates binary
            // `step(0.12, horizon)` IGN stipple bands around glossy silhouettes while
            // keeping the discrete 32-bit sector bitmask unchanged.
            const hNorm = clamp(horizon.sub(0.06).div(0.36), float(0), float(1));
            const smoothB = hNorm.mul(hNorm).mul(float(3).sub(hNorm.mul(2)));
            const db = step(0.06, deepHorizon).mul(o).mul(deepAllowed);
            const fallbackOpenUV = select(db.greaterThan(0.5), bestDeepUV, farUV);
            const sectorUV = select(b.greaterThan(0.5), bestUV, fallbackOpenUV);
            const hasAnyHit = max(b, max(db, farValid)).mul(geom);
            const packedU = uint(clamp(clamp(sectorUV.x, 0, 1).mul(65534).add(1.5), 1, 65535));
            const packedV = uint(clamp(clamp(sectorUV.y, 0, 1).mul(65534).add(1.5), 1, 65535));
            const nonZeroPacked = bitOr(shiftLeft(packedU, uint(16)), packedV);
            blocked.assign(b);
            smoothOpen.assign(float(1).sub(smoothB));
            deepBlocked.assign(db);
            packedSectorHit.assign(select(hasAnyHit.greaterThan(0.5), nonZeroPacked, uint(0)));
            finalConf.assign(select(b.greaterThan(0.5), float(1), sectorConf));
          };

          if (isOddBin) {
            // Warp-uniform VRRT Stable tile skip: mirror previous even sector at 0 fetch cost!
            If(isStableTile, () => {
              blocked.assign(prevEvenBlocked);
              smoothOpen.assign(prevEvenSmoothOpen);
              deepBlocked.assign(prevEvenDeepBlocked);
              packedSectorHit.assign(prevEvenPacked);
              finalConf.assign(prevEvenConf);
              bestUV.assign(prevEvenBestUV);
            }).Else(() => {
              commitTracedSector();
            });
          } else {
            commitTracedSector();
            prevEvenBlocked.assign(blocked);
            prevEvenSmoothOpen.assign(smoothOpen);
            prevEvenDeepBlocked.assign(deepBlocked);
            prevEvenPacked.assign(packedSectorHit);
            prevEvenConf.assign(finalConf);
            prevEvenBestUV.assign(bestUV);
          }

          sectorHitsWrite.element(
            instanceIndex.mul(uint(VISIBILITY_BINS)).add(uint(bin)),
          ).assign(packedSectorHit);

          const bit = shiftLeft(uint(1), uint(bin));
          const deepBit = shiftLeft(uint(1), uint(bin + DEEP_LAYER_BIT_OFFSET));
          mask.assign(bitOr(mask, select(blocked.greaterThan(0.5), bit, uint(0))));
          mask.assign(bitOr(mask, select(deepBlocked.greaterThan(0.5), deepBit, uint(0))));

          const dir3 = normalize(
            tangent.mul(dir2.x.mul(sinZ))
              .add(bitangent.mul(dir2.y.mul(sinZ)))
              .add(n.mul(cosZ)),
          );
          const sw = float(w);
          openSum.addAssign(smoothOpen.mul(sw));
          weightSum.addAssign(sw);
          bent.addAssign(dir3.mul(smoothOpen.mul(sw)));
          If(blocked.mul(sw).greaterThan(hitWeight), () => {
            hitWeight.assign(blocked.mul(sw));
            hitUV.assign(bestUV);
          });
          confSum.addAssign(finalConf);
        }

        const ao = clamp(openSum.div(max(weightSum, float(0.0001))), 0, 1);
        const bentFallback = select(length(bent).greaterThan(0.0001), normalize(bent), n);
        // Mirrors CPU `coneSpreadFromAo(ao) = acos(clamp01(ao))` in [0, pi/2].
        const cone = acos(ao);
        const confidence = clamp(
          confSum.div(VISIBILITY_BINS).mul(geom).mul(u.enabled),
          0,
          1,
        );
        const filtered = depthSum.div(max(depthWeight, float(1)));
        const validity = geom.mul(u.enabled);

        masksWrite.element(instanceIndex).assign(mask);
        field0Write.element(instanceIndex).assign(vec4(ao, bentFallback.x, bentFallback.y, cone));
        field1Write.element(instanceIndex).assign(vec4(hitUV.x, hitUV.y, confidence, validity));
        field2Write.element(instanceIndex).assign(vec4(filtered, centerZ, maxPeeledZ, geom));
        guideNormalWrite.element(instanceIndex).assign(vec4(guideOctN.x, guideOctN.y, centerZ, geom));
      });
      return float(0);
    })().compute(this.cellCount, [64]);
  }

  /** Flat storage index for a full-screen [0,1] UV (dynamic-grid safe). */
  cellIndex(uvNode: TslNode): TslNode {
    const xy = clamp(floor(uvNode.mul(this.uniforms.grid)), vec2(0), this.uniforms.grid.sub(vec2(1)));
    return int(xy.y).mul(int(this.uniforms.grid.x)).add(int(xy.x));
  }

  readMask(uvNode: TslNode): TslNode {
    return this.masksRead.element(this.cellIndex(uvNode));
  }

  readField0(uvNode: TslNode): TslNode {
    return this.field0Read.element(this.cellIndex(uvNode));
  }

  readField1(uvNode: TslNode): TslNode {
    return this.field1Read.element(this.cellIndex(uvNode));
  }

  readField2(uvNode: TslNode): TslNode {
    return this.field2Read.element(this.cellIndex(uvNode));
  }

  /** §8.3: Decode co-located view-space normal of the 2×2 nearest-depth guide representative. */
  readGuideNormal(uvNode: TslNode): TslNode {
    return octDecode(this.guideNormalRead.element(this.cellIndex(uvNode)).rg);
  }

  /** `1` when bit `bin` of the shared mask is set (occluded). */
  maskBit(uvNode: TslNode, bin: number): TslNode {
    return bitAnd(shiftRight(this.readMask(uvNode), uint(bin)), uint(1));
  }

  /**
   * Unpack sector `bin`'s horizon hit UV written by `P04f`.
   * `valid` is `0` when the packed entry is `0u` (pure sky / behind-plane miss).
   */
  readSectorHit(uvNode: TslNode, bin: number): { readonly uv: TslNode; readonly valid: TslNode } {
    const index = int(this.cellIndex(uvNode)).mul(int(VISIBILITY_BINS)).add(int(bin));
    const packed = this.sectorHitsRead.element(index);
    const valid = select(packed.notEqual(uint(0)), float(1), float(0));
    const hi = bitAnd(shiftRight(packed, uint(16)), uint(65535));
    const lo = bitAnd(packed, uint(65535));
    const decoded = vec2(
      max(float(hi).sub(1), float(0)),
      max(float(lo).sub(1), float(0)),
    ).div(65534);
    return { uv: decoded, valid };
  }

  readSectorHitUv(uvNode: TslNode, bin: number): TslNode {
    return this.readSectorHit(uvNode, bin).uv;
  }

  run(): void {
    asComputeRenderer(this.session.platform.renderer).compute(this.kernel);
  }

  resize(width: number, height: number): void {
    this.gridWidth = Math.min(this.maxGridWidth, Math.max(2, Math.ceil(width / 2)));
    this.gridHeight = Math.min(this.maxGridHeight, Math.max(2, Math.ceil(height / 2)));
    this.cellCount = this.gridWidth * this.gridHeight;
    this.uniforms.grid.value.set(this.gridWidth, this.gridHeight);
    this.uniforms.activeCells.value = this.cellCount;
    this.uniforms.resolution.value.set(width, height);
    (this.kernel as unknown as { count?: number }).count = this.cellCount;
  }

  async readStats(): Promise<SharedVisibilityStats> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    const masks = new Uint32Array(await renderer.getArrayBufferAsync(this.masksAttribute));
    const field0 = new Float32Array(await renderer.getArrayBufferAsync(this.field0Attribute));
    const field1 = new Float32Array(await renderer.getArrayBufferAsync(this.field1Attribute));
    const sectorHits = new Uint32Array(await renderer.getArrayBufferAsync(this.sectorHitsAttribute));
    let maskSum = 0;
    let openSectors = 0;
    let deep = 0;
    let aoSum = 0;
    let confSum = 0;
    let nonZero = 0;
    let distinctSum = 0;
    const count = Math.min(this.cellCount, masks.length);
    const distinctStep = Math.max(1, Math.floor(count / 4096));
    let distinctCells = 0;
    for (let i = 0; i < count; i += 1) {
      const m = masks[i] ?? 0;
      maskSum += m;
      if (m !== 0) nonZero += 1;
      let open = 0;
      for (let b = 0; b < VISIBILITY_BINS; b += 1) if (((m >>> b) & 1) === 0) open += 1;
      openSectors += open;
      if ((m >>> DEEP_LAYER_BIT_OFFSET) !== 0) deep += 1;
      aoSum += field0[i * 4] ?? 0;
      confSum += field1[i * 4 + 2] ?? 0;
      if (i % distinctStep === 0 && (field1[i * 4 + 3] ?? 0) > 0.5) {
        const hits = new Set<number>();
        let validBins = 0;
        for (let b = 0; b < VISIBILITY_BINS; b += 1) {
          const h = sectorHits[i * VISIBILITY_BINS + b] ?? 0;
          if (h !== 0) {
            hits.add(h);
            validBins += 1;
          }
        }
        if (validBins > 0) {
          distinctSum += hits.size / validBins;
          distinctCells += 1;
        }
      }
    }
    const denom = Math.max(1, count);
    return {
      cells: count,
      maskMean: maskSum / denom,
      openSectorFraction: openSectors / (denom * VISIBILITY_BINS),
      deepLayerFraction: deep / denom,
      aoMean: aoSum / denom,
      confidenceMean: confSum / denom,
      nonZeroMasks: nonZero,
      distinctSectorHits: distinctSum / Math.max(1, distinctCells),
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    // Release GPU storage buffers & CPU backing references on tear-down.
    disposeStorageAttributes(renderer, [
      this.masksAttribute,
      this.field0Attribute,
      this.field1Attribute,
      this.field2Attribute,
      this.guideNormalAttribute,
      this.sectorHitsAttribute,
    ]);
  }
}
