/**
 * §2.1 / §2.2 / §2.3 / §2.5 / §2.6 — unified screen transport feature.
 *
 * `P07a_Transport` gathers radiance from the ONE `u32` visibility bitmask +
 * the 16 packed per-sector horizon hit UVs produced by `P04f`, evaluates the
 * compact SH2 field (Ramamoorthi cosine convolution, matching `sh2.ts`),
 * queries real Parallax-Corrected Local Probes for `registered_probe` misses,
 * and swaps cleanly to the replaceable Radiance Cascades backend. `P07a_SH`
 * publishes the signed L1 anisotropy vector (without clamping negative lobes).
 * `P07e_RoughSpecular` integrates the SAME field over a roughness-widened lobe
 * without double-multiplying local AO (`doc §6.2`), and `P10_OpaqueCompose`
 * hands off screen-space specular to sharp SSR with a C1 roughness weight.
 */
import { MeshBasicNodeMaterial, Vector2 } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  assignMaterialNodes,
  clamp,
  cos,
  cross,
  decodeNormal,
  dot,
  exp,
  float,
  floor,
  length,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  mrt,
  normalize,
  pow,
  select,
  sin,
  sqrt,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { REFLECTION_PROBE_ATLAS_SIGNAL } from '../reflection/reflectionProbes.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  DEEP_LAYER_SIGNAL,
  SHARED_VISIBILITY_SIGNAL,
} from '../transport/sharedVisibility.js';
import { SH_Y0, SH_Y1 } from '../transport/sh2.js';
import { RC_CASCADE_SIGNALS, RC_MERGED_SIGNAL } from './radianceCascadesFeature.js';
import { RESTIR_SPATIAL_SIGNAL } from './ssRestirFeature.js';
import { SHARC_CACHE_SIGNAL } from '../transport/sharcCache.js';
import { historyAlphaFromMaxFrames, type MissPolicy } from '../transport/incrementalInputs.js';
import { RC_CASCADES, cascadeAtlasLayout } from '../transport/radianceCascades.js';
import { VISIBILITY_BINS, sectorElevation, sectorWeight } from '../transport/visibilityBitmask.js';
import {
  jointBilateralUpsampleDualTsl,
  jointBilateralUpsampleTsl,
} from '../reconstruction/jointBilateralUpsample.js';
import {
  reblurAgeRelaxedLumaPhiTsl,
  reblurDualHistoryTsl,
} from '../reconstruction/reblurLite.js';
import { makePassSpec, type RenderFeature } from './types.js';
import { VRRT_GRADIENT_SIGNAL } from './vrrtFeature.js';
import { octDecode } from '../materials/octNormal.js';

export const DIRECTIONAL_SH_SIGNAL: LocalSignal = 'transport:DirectionalSH';
export const ROUGH_SPECULAR_SIGNAL: LocalSignal = 'transport:RoughSpecular';
/** §8.4 REBLUR-lite true cross-frame 2–3 frame fast luminance history (render-tier). */
export const GI_FAST_HISTORY_SIGNAL: LocalSignal = 'transport:GIFastHistory';

export const TRANSPORT_LOCAL_SIGNALS: readonly LocalSignal[] = [
  DIRECTIONAL_SH_SIGNAL,
  ROUGH_SPECULAR_SIGNAL,
  GI_FAST_HISTORY_SIGNAL,
];

const TRANSPORT_BACKEND_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'transport.backend', equals: 'ssilvb' },
    { kind: 'flag', path: 'transport.backend', equals: 'radiance_cascades' },
    { kind: 'flag', path: 'transport.backend', equals: 'ss_restir' },
  ],
};

export const TRANSPORT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07a_Transport',
    'P07a Transport · single-pass 2-MRT SH2 diffuse radiance + signed L1 anisotropy (SSILVB / RC / SS-ReSTIR)',
    'transport',
    'M2',
    ['SourceRadiance', 'GBufferDepth', 'AOFilteredDepth'],
    ['DirectionalRadiance', DIRECTIONAL_SH_SIGNAL],
    'transport',
    {
      extent: 'half',
      requiresFeatures: ['ssilvb_ao_diffuse'],
      optionalReads: [
        SHARED_VISIBILITY_SIGNAL,
        RC_MERGED_SIGNAL,
        RC_CASCADE_SIGNALS[0]!,
        RESTIR_SPATIAL_SIGNAL,
        SHARC_CACHE_SIGNAL,
        DEEP_LAYER_SIGNAL,
        REFLECTION_PROBE_ATLAS_SIGNAL,
      ],
      condition: TRANSPORT_BACKEND_CONDITION,
    },
  ),
  makePassSpec(
    'P07b_DiffuseResolve',
    'P07b Diffuse resolve · tangent-plane JBU + REBLUR-lite dual fast/slow anti-lag & age-aware À-Trous',
    'diffuse',
    'M2',
    ['DirectionalRadiance', 'AOFilteredDepth', 'GBufferDepth', 'VelocityBuffer'],
    ['IndirectDiffuseIrradiance', GI_FAST_HISTORY_SIGNAL],
    'reconstruction',
    {
      optionalReads: [VRRT_GRADIENT_SIGNAL],
      historyReads: ['GIHistory', GI_FAST_HISTORY_SIGNAL],
      usesHistory: true,
    },
  ),
  makePassSpec(
    'P07e_RoughSpecular',
    'P07e RoughSpecularGI · wide SH2 lobe integration from shared visibility',
    'specular',
    'M2',
    ['DirectionalRadiance', DIRECTIONAL_SH_SIGNAL, 'GBufferDepth', 'AOFilteredDepth'],
    [ROUGH_SPECULAR_SIGNAL],
    'rough_specular_gi',
    { condition: TRANSPORT_BACKEND_CONDITION },
  ),
];

export interface TransportFeatureUniforms {
  readonly giStrength: TslUniform<number>;
  readonly giHistoryValid: TslUniform<number>;
  readonly giHistoryAlpha: TslUniform<number>;
  readonly rcOn: TslUniform<number>;
  readonly missPolicy: TslUniform<number>;
  readonly deepLayerOn: TslUniform<number>;
  readonly probeOn: TslUniform<number>;
  readonly strictOn: TslUniform<number>;
  readonly signalUseJbu: TslUniform<number>;
  readonly rcC0ProbeSize: TslUniform<Vector2>;
  readonly rcC0AtlasSize: TslUniform<Vector2>;
}

const MISS_POLICY_CODE: Readonly<Record<MissPolicy, number>> = {
  zero_with_confidence: 0,
  environment_fallback: 1,
  registered_probe: 2,
};

const SH_RATIO = SH_Y1 / SH_Y0;

export function createSsilvbTransportFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: TransportFeatureUniforms } {
  const [initRenderW, initRenderH] = session.resolutionTiers.renderSize;
  const initialC0 = cascadeAtlasLayout(initRenderW, initRenderH, RC_CASCADES[0]!);
  const c0ProbeVec = session.frameUniforms.resolution.value.clone().set(initialC0.probeWidth, initialC0.probeHeight);
  const c0AtlasVec = session.frameUniforms.resolution.value.clone().set(initialC0.atlasWidth, initialC0.atlasHeight);

  const deterministicOn = uniform(0);
  const uniforms: TransportFeatureUniforms = {
    giStrength: uniform(1),
    giHistoryValid: uniform(0),
    giHistoryAlpha: uniform(0),
    rcOn: uniform(0),
    missPolicy: uniform(0),
    deepLayerOn: uniform(0),
    probeOn: uniform(0),
    strictOn: uniform(1),
    signalUseJbu: uniform(0),
    rcC0ProbeSize: uniform(c0ProbeVec),
    rcC0AtlasSize: uniform(c0AtlasVec),
  };

  session.registerUniforms({
    giStrength: uniforms.giStrength,
    giHistoryValid: uniforms.giHistoryValid,
    giHistoryAlpha: uniforms.giHistoryAlpha,
    rcOn: uniforms.rcOn,
    visMissPolicy: uniforms.missPolicy,
    visDeepLayerOn: uniforms.deepLayerOn,
    visProbeOn: uniforms.probeOn,
    visStrictOn: uniforms.strictOn,
    signalUseJbu: uniforms.signalUseJbu,
    giDeterministicOn: deterministicOn,
  });
  session.onResetHistory(() => {
    uniforms.giHistoryValid.value = 0;
  });
  session.onResize((w, h) => {
    const nextC0 = cascadeAtlasLayout(w, h, RC_CASCADES[0]!);
    c0ProbeVec.set(nextC0.probeWidth, nextC0.probeHeight);
    c0AtlasVec.set(nextC0.atlasWidth, nextC0.atlasHeight);
  });

  // `DIRECTIONAL_SH_SIGNAL` is now attachment #1 of `DirectionalRadiance` (single-pass 2-MRT);
  // keep `ROUGH_SPECULAR_SIGNAL` as a render-tier local RT.
  session.ensureLocalSignalTarget(ROUGH_SPECULAR_SIGNAL, 'render', { hdr: true });

  return {
    id: 'ssilvb_transport',
    passes: TRANSPORT_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      if (ctx.history.resetReason !== null) uniforms.giHistoryValid.value = 0;
      const cfg = ctx.config;
      const strict = cfg.inputMode === 'strict_screen';
      uniforms.giStrength.value = cfg.transport.backend === 'none' ? 0 : cfg.transport.scale * 2;
      uniforms.giHistoryAlpha.value = historyAlphaFromMaxFrames(cfg.transport.historyMaxFrames);
      uniforms.rcOn.value = cfg.transport.backend === 'radiance_cascades' ? 1 : 0;
      uniforms.missPolicy.value = strict ? 0 : (MISS_POLICY_CODE[cfg.transport.missPolicy] ?? 0);
      uniforms.deepLayerOn.value = cfg.transport.deepLayer && !strict ? 1 : 0;
      uniforms.probeOn.value = !strict && cfg.transport.missPolicy === 'registered_probe' ? 1 : 0;
      uniforms.strictOn.value = strict ? 1 : 0;
      // §8.3: Zero-cost direct read when signal tier matches render tier (`scale >= 0.99`),
      // tangent-plane JBU upsample whenever signal tier runs at sub-resolution.
      uniforms.signalUseJbu.value = session.resolutionTiers.signalScale < 0.99 ? 1 : 0;
      deterministicOn.value = session.deterministicCapture ? 1 : 0;
      const channels = ctx.replayFrame?.environment?.channels ?? null;
      session.envState.giMissFallbackOn.value = !strict
        && Boolean(channels?.giMissFallback)
        && cfg.transport.missPolicy === 'environment_fallback'
        ? 1
        : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const f = session.frameUniforms;
      const env = session.envState;
      const probes = session.reflectionProbes;
      const field = session.sharedVisibility;
      const envAllowed = float(1).sub(f.strictMiss);
      const luma = (c: ReturnType<typeof vec3>) => dot(c, vec3(0.2126, 0.7152, 0.0722));

      /** Build the local tangent frame once, in view space. */
      const surfaceFrame = () => {
        const n = session.decodeGBufferNormal();
        const ref = mix(vec3(0, 1, 0), vec3(1, 0, 0), step(0.95, abs(n.y)));
        const tangent = normalize(cross(ref, n));
        const bitangent = cross(n, tangent);
        return { n, tangent, bitangent };
      };

      /**
       * §2.6 Miss radiance per declared policy (`missRadiance` in incrementalInputs.ts):
       *  - `zero_with_confidence` (0): zero;
       *  - `environment_fallback` (1): world-normal diffuse HDRI gated by `giMissFallbackOn`;
       *  - `registered_probe`     (2): scene-registered Box/Sphere Parallax-Corrected Probes
       *    evaluated at coarse diffuse LOD (`roughness = 1`), handing off smoothly outside probe bounds.
       */
      const evaluateMissPolicy = (nView: ReturnType<typeof vec3>, confidence: ReturnType<typeof float>) => Fn(() => {
        const allowed = float(1).sub(uniforms.strictOn).mul(envAllowed);
        const envPolicy = step(0.5, uniforms.missPolicy).mul(step(uniforms.missPolicy, 1.5));

        // §14.4 Arm D SHaRC World-Space Hash Radiance Cache: first-priority directional
        // off-screen GI miss fallback along the open-hemisphere bent normal (strictly
        // gated off in `strict_screen`).
        const sharcRad = vec3(0).toVar('giSharcMissRad');
        const sharcHit = float(0).toVar('giSharcMissHit');
        If(session.sharc.uniforms.enabled.mul(allowed).greaterThan(0.5), () => {
          const cVp = session.viewPosition();
          const worldPos = env.viewToWorldPos(cVp.position.xyz);
          // Reconstruct open-hemisphere bent normal from P04f field0.yz so SHaRC
          // probes toward the unoccluded off-screen opening/wall instead of isotropically along N.
          const f0 = field.readField0(uv());
          const bx = f0.y;
          const by = f0.z;
          const bz = sqrt(max(float(1).sub(bx.mul(bx)).sub(by.mul(by)), float(0.0001)));
          const bentViewRaw = normalize(vec3(bx, by, bz));
          const bentView = select(dot(bentViewRaw, nView).greaterThan(0.05), bentViewRaw, nView);
          const queryDirWorld = normalize(env.viewToWorldDir(bentView));
          const sh = session.sharc.queryMissRayTsl(worldPos, queryDirWorld);
          sharcRad.assign(sh.radiance);
          sharcHit.assign(sh.hit);
        });

        const envRaw = max(env.envTexNode.rgb.mul(env.envIntensity), vec3(0));
        // Matches P07c / P10 `envDiffAvg` soft-knee contract (`raw / (1 + raw / 4)`).
        const envCompressed = envRaw.div(vec3(1).add(envRaw.div(4)));
        const envMiss = envCompressed.mul(env.giMissFallbackOn).mul(envPolicy).mul(allowed);

        const probeMiss = vec3(0).toVar('giRegisteredProbeMiss');
        If(uniforms.probeOn.mul(allowed).greaterThan(0.5), () => {
          const cVp = session.viewPosition();
          const worldPos = env.viewToWorldPos(cVp.position.xyz);
          const worldN = env.viewToWorldDir(nView);
          const pcc = probes.evaluateParallaxProbesTsl(worldPos, worldN, float(1));
          const probeRaw = max(pcc.radiance, vec3(0));
          // Pure local-probe irradiance (soft-knee bounded, never mixed with sky HDRI
          // so `registered_probe` stays physically isolated from `environment_fallback`).
          const probeBounded = probeRaw.div(vec3(1).add(probeRaw.mul(0.25)));
          probeMiss.assign(probeBounded);
        });

        const fallbackMiss = envMiss.add(probeMiss);
        return mix(fallbackMiss, sharcRad, sharcHit).mul(confidence);
      })();

      /**
       * Compact SH2 accumulation over the shared bitmask, mirroring `sh2.ts`:
       *  - Blocked sectors gather primary `SourceRadiance` at `P04f`'s sector hit UV;
       *  - Open sectors occluded by the second depth layer gather matched peeled
       *    surface radiance from `gi:DeepLayer` attachment #1 (`deepRad`);
       *  - Remaining open sectors gather valid in-hemisphere distant `SourceRadiance`
       *    plus the declared boundary miss policy on unresolved horizon openness;
       *  - `l1` carries signed direction * normalised anisotropy in [0, 1] (zero
       *    for an isotropic or black field, never forced to unit length).
       */
      const accumulateSh = (withMissPolicy: boolean) => {
        const { n, tangent, bitangent } = surfaceFrame();
        const centerVp = session.viewPosition();
        const centerPos = centerVp.position.xyz;
        const field1 = field.readField1(uv());
        const confidence = clamp(field1.z, 0, 1);
        const validity = clamp(field1.a, 0, 1);
        const allowed = float(1).sub(uniforms.strictOn).mul(envAllowed);
        const deepGate = uniforms.deepLayerOn.mul(allowed);
        const missTerm = withMissPolicy ? evaluateMissPolicy(n, confidence) : vec3(0);

        let l0 = vec3(0, 0, 0);
        let l1Raw = vec3(0, 0, 0);
        let wsum = float(0);
        for (let bin = 0; bin < VISIBILITY_BINS; bin += 1) {
          const angle = (2 * Math.PI * (bin + 0.5)) / VISIBILITY_BINS;
          const zenith = sectorElevation(bin);
          const sinZ = Math.sin(zenith);
          const cosZ = Math.cos(zenith);
          const dir3 = normalize(
            tangent.mul(Math.cos(angle) * sinZ)
              .add(bitangent.mul(Math.sin(angle) * sinZ))
              .add(n.mul(cosZ)),
          );
          const w = float(sectorWeight(bin, VISIBILITY_BINS))
            .mul(max(dot(dir3, n), float(0)));
          const blocked = float(field.maskBit(uv(), bin));
          const deepBlocked = float(field.maskBit(uv(), bin + 16)).mul(deepGate);
          const open = float(1).sub(blocked);

          const hit = field.readSectorHit(uv(), bin);
          const sampleUV = clamp(hit.uv, vec2(0.001), vec2(0.999));

          // Physical 3D two-cosine radiosity form factor:
          //   G(x, y) ~ max(0, n_x . omega) * max(0, n_y . -omega) / (1 + c * d^2)
          // Coplanar taps on the SAME wall (`n_x . omega == 0`) or parallel
          // same-facing slabs (`n_y . -omega <= 0`) evaluate to EXACTLY ZERO
          // transfer, eliminating the 16-petal rectangular ghosting around
          // wall-mounted emitters while preserving 90° Cornell-Box colour bleed!
          const hitVp = session.viewPositionAt(sampleUV);
          const hitN = session.decodeGBufferNormal(sampleUV);
          const diff3 = hitVp.position.xyz.sub(centerPos);
          const dist3 = max(length(diff3), float(0.08));
          const omega = diff3.div(dist3);
          const cosRecv = clamp(dot(n, omega).sub(0.04).div(0.96), 0, 1);
          const cosEmit = clamp(dot(hitN, omega.negate()).sub(0.04).div(0.96), 0, 1);
          const distAtten = float(1).div(float(1).add(dist3.mul(dist3).mul(0.08)));
          const formFactor = clamp(cosRecv.mul(cosEmit).mul(distAtten).mul(18.0), 0, 3.2)
            .mul(step(0.5, hitVp.geom));

          // Nyquist-matched solid-angle cone gather at the actual hit `sampleUV`
          // over the 7-level (`1/2 .. 1/128`) prefiltered `SourceRadiance` pyramid:
          // `coneDiameterPx = spanPx * 1.65` strictly exceeds radial & arc spacing
          // without mixing unrelated midpoint radiance into foreground silhouettes.
          const spanPx = length(sampleUV.sub(uv()).mul(f.resolution));
          const farConePx = max(spanPx.mul(1.65), float(4.0));
          const baseFar = session.sampleSignalLevel('SourceRadiance', sampleUV, 0).rgb;
          const coneSrc = session.sourcePyramid.sampleCone(baseFar, sampleUV, farConePx);

          const rawPrimary = coneSrc
            .mul(hit.valid)
            .mul(formFactor);
          const rawPeak = max(rawPrimary.r, max(rawPrimary.g, rawPrimary.b));
          const excess = max(rawPeak.sub(1.5), float(0));
          const hotspotScale = float(1.5).add(excess.div(float(1).add(excess)))
            .div(max(rawPeak, float(0.0001)));
          const primarySrc = mix(rawPrimary, rawPrimary.mul(hotspotScale), step(float(1.5), rawPeak));

          // Uniform-gated deep-layer fetch: skips 2 texture loads/bin (32/pixel)
          // whenever `deepLayerOn == 0` (e.g. `strict_screen` mode).
          const deepSrc = Fn(() => {
            const out = vec3(0).toVar('binDeepSrc');
            If(uniforms.deepLayerOn.greaterThan(0.5), () => {
              const deepGeom = session.sampleSignalAttachmentLevel(DEEP_LAYER_SIGNAL, 0, sampleUV, 0);
              const deepN = normalize(decodeNormal(deepGeom.rgb).add(vec3(0, 0, 0.0001)));
              const deepCos = clamp(dot(deepN, omega.negate()).add(0.2), 0, 1);
              out.assign(
                session.sampleSignalAttachmentLevel(DEEP_LAYER_SIGNAL, 1, sampleUV, 0).rgb
                  .mul(hit.valid).mul(deepBlocked).mul(open).mul(deepCos).mul(distAtten).mul(1.8),
              );
            });
            return out;
          })();

          const directScreenTerm = primarySrc.mul(
            blocked.add(open.mul(float(1).sub(deepBlocked))),
          ).add(deepSrc);
          // Near-field open sectors receive boundary fallback proportionally to
          // unresolved openness (100% on pure sky misses, attenuated when a far
          // visible wall already contributed screen radiance).
          const unresolvedOpen = open.mul(float(1).sub(deepBlocked)).mul(
            float(1).sub(hit.valid.mul(0.35)),
          );
          const radiance = directScreenTerm.add(missTerm.mul(unresolvedOpen));

          // Tangent-plane directional deviation for L1 so a uniform white-furnace
          // hemisphere preserves `|l1| = 0` and exact `E/pi = L0` energy conservation.
          // Prefer the actual hit direction `omega` projected onto the tangent plane
          // when a valid hit exists so P04f IGN azimuth jitter / rotation stays aligned.
          const fallbackTangent = tangent.mul(Math.cos(angle) * sinZ)
            .add(bitangent.mul(Math.sin(angle) * sinZ));
          const omegaTangentRaw = omega.sub(n.mul(dot(omega, n)));
          const omegaTangentLen = length(omegaTangentRaw);
          const omegaTangent = omegaTangentRaw.div(max(omegaTangentLen, float(1e-4))).mul(sinZ);
          const useHitDir = hit.valid.mul(step(float(1e-3), omegaTangentLen));
          const tangentDir = mix(fallbackTangent, omegaTangent, useHitDir);
          l0 = l0.add(radiance.mul(w));
          l1Raw = l1Raw.add(tangentDir.mul(luma(radiance).mul(w)));
          wsum = wsum.add(w);
        }

        const safeW = max(wsum, float(0.0001));
        const l0Mean = l0.div(safeW);
        const l1Norm = length(l1Raw);
        const meanLuma = max(luma(l0Mean), float(0.00001));
        const aniso = clamp(l1Norm.div(meanLuma.mul(max(safeW, float(1)))), 0, 1);
        const l1Vec = l1Raw.div(max(l1Norm, float(0.000001))).mul(aniso);
        // `l0Mean` is already the cosine-weighted hemisphere integral `E(n)/pi`.
        const diffuseRad = l0Mean;
        const lobeWidth = acosApproxFromAniso(aniso);
        return { l0Mean, diffuseRad, l1Vec, aniso, lobeWidth, n, confidence, validity };
      };

      // §8.4: Single-pass 2-MRT `P07a_Transport` — runs the 16-bin `accumulateSh()`
      // loop ONCE and writes both `DirectionalRadiance` (`output`, attachment #0)
      // and signed `transport:DirectionalSH` (`directionalSh`, attachment #1).
      // NOTE: Do NOT set `fragmentNode` on an MRT material in Three.js r187 —
      // `fragmentNode` overrides `mrtNode` and drops attachment #1!
      const directionalShMaterial = new MeshBasicNodeMaterial();
      directionalShMaterial.depthTest = false;
      directionalShMaterial.depthWrite = false;
      {
        const sh = accumulateSh(true);
        const gi = sh.diffuseRad.mul(uniforms.giStrength);
        const outRad = max(
          vec4(gi.mul(geometryMask).mul(sh.validity), sh.confidence),
          vec4(0),
        );
        // Signed RGBA16F output: NEVER clamp `.xyz` with `max(..., 0)` so -X/-Y/-Z
        // directional anisotropy lobes stay exact for `P07e_RoughSpecular`.
        const outSh = vec4(sh.l1Vec.mul(sh.validity), clamp(sh.lobeWidth, 0, Math.PI / 2));
        assignMaterialNodes(directionalShMaterial, {
          mrtNode: mrt({
            output: outRad,
            directionalSh: outSh,
          }),
        });
      }

      const c0TileCols = Math.ceil(Math.sqrt(RC_CASCADES[0]!.directions));
      const c0TileRows = Math.ceil(RC_CASCADES[0]!.directions / c0TileCols);

      // Single-pass 2-MRT Radiance Cascades transport + 4-cardinal L1 extractor.
      const directionalRcMaterial = new MeshBasicNodeMaterial();
      directionalRcMaterial.depthTest = false;
      directionalRcMaterial.depthWrite = false;
      {
        const field1 = field.readField1(uv());
        const confidence = clamp(field1.z, 0, 1);
        const validity = clamp(field1.a, 0, 1);
        const { n } = surfaceFrame();
        const rcSample = session.sampleSignal(RC_MERGED_SIGNAL);
        const rcTransmittance = clamp(rcSample.a, 0, 1);
        const missTerm = evaluateMissPolicy(n, confidence).mul(rcTransmittance);
        const gi = rcSample.rgb.add(missTerm).mul(uniforms.rcOn).mul(uniforms.giStrength);
        const outRad = max(
          vec4(gi.mul(geometryMask).mul(validity), confidence),
          vec4(0),
        );

        const probeXY = floor(uv().mul(uniforms.rcC0ProbeSize));
        const cardinals = [0, 4, 8, 12] as const;
        let l1Raw = vec3(0, 0, 0);
        let lumaSum = float(0);
        for (const bin of cardinals) {
          const tx = bin % c0TileCols;
          const ty = Math.floor(bin / c0TileCols);
          const atlasUV = vec2(
            probeXY.x.mul(c0TileCols).add(tx + 0.5),
            probeXY.y.mul(c0TileRows).add(ty + 0.5),
          ).div(uniforms.rcC0AtlasSize);
          const sample = session.sampleSignalLevel(RC_CASCADE_SIGNALS[0]!, atlasUV, 0).rgb;
          const a = (2 * Math.PI * (bin + 0.5)) / RC_CASCADES[0]!.directions;
          // §11.4 Screen-plane aligned view direction: RC bin angle traces WebGPU UV
          // `(+U = +X_view, +V = -Y_view)`, projected onto the surface's upper hemisphere.
          const screenDir = vec3(Math.cos(a), -Math.sin(a), 0);
          const hemiDir = screenDir.sub(n.mul(min(dot(screenDir, n), float(0))));
          const dir3 = normalize(hemiDir.mul(0.85).add(n.mul(0.52)));
          const y = luma(sample);
          l1Raw = l1Raw.add(dir3.mul(y));
          lumaSum = lumaSum.add(y);
        }
        const norm = length(l1Raw);
        const aniso = clamp(norm.div(max(lumaSum, float(0.0001))), 0, 1);
        const l1Vec = l1Raw.div(max(norm, float(0.000001))).mul(aniso);
        const outSh = vec4(l1Vec.mul(validity), acosApproxFromAniso(aniso));
        assignMaterialNodes(directionalRcMaterial, {
          mrtNode: mrt({
            output: outRad,
            directionalSh: outSh,
          }),
        });
      }

      // §11.3 Single-pass 2-MRT Screen-Space ReSTIR GI transport adapter feeding
      // the exact same `P07b_DiffuseResolve` À-Trous denoiser and `P07e_RoughSpecular`.
      const directionalRestirMaterial = new MeshBasicNodeMaterial();
      directionalRestirMaterial.depthTest = false;
      directionalRestirMaterial.depthWrite = false;
      {
        const restirGi = textureLevel(session.ssRestir.resolvedGiTexture, uv(), 0);
        const restirSh = textureLevel(session.ssRestir.resolvedShTexture, uv(), 0);
        const gi = max(restirGi.rgb, vec3(0)).mul(uniforms.giStrength).mul(geometryMask);
        const conf = clamp(restirGi.a, 0, 1);
        assignMaterialNodes(directionalRestirMaterial, {
          mrtNode: mrt({
            output: max(vec4(gi, conf), vec4(0)),
            directionalSh: vec4(restirSh.xyz.mul(geometryMask), clamp(restirSh.w, 0, Math.PI / 2)),
          }),
        });
      }

      session.onDispose(() => {
        directionalShMaterial.dispose();
        directionalRcMaterial.dispose();
        directionalRestirMaterial.dispose();
      });

      executors.set('P07a_Transport', (ctx) => {
        session.clearSignalOverride('DirectionalRadiance');
        session.platform.quad.material = ctx.config.transport.backend === 'radiance_cascades'
          ? directionalRcMaterial
          : ctx.config.transport.backend === 'ss_restir'
            ? directionalRestirMaterial
            : directionalShMaterial;
        const target = session.pool.current('DirectionalRadiance');
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('DirectionalRadiance');
      });

      // 3-pass cascaded SVGF + REBLUR-lite À-Trous edge-stopping wavelet denoiser
      // (`stride = 1, 2, 4` px, spanning a 29×29 effective receptive field):
      //  - When `signalScale < 1`, a dedicated full-screen tangent-plane +
      //    co-located-normal JBU pass upsamples `DirectionalRadiance` first so
      //    ALL 17 À-Trous taps consume clean upsampled radiance (`scale === 1`
      //    uses the direct zero-JBU material with zero wasted texture fetches);
      //  - Luminance edge-stopping relaxes up to 3× on freshly disoccluded pixels
      //    (`ageNorm ≈ 0`) and tightens to 1× once temporal history converges;
      //  - Contact-occlusion / hit-proximity shrinks À-Trous stride in crevices
      //    to prevent contact light leak;
      //  - Step 2 integrates true cross-frame dual fast (`transport:GIFastHistory`,
      //    ~2.5 frames) vs slow (`GIHistory`) REBLUR-lite anti-lag blending and
      //    encodes the updated normalized history age into `.a`.
      session.ensureLocalSignalTarget(GI_FAST_HISTORY_SIGNAL, 'render', { hdr: true });
      const [rw, rh] = session.resolutionTiers.renderSize;
      const atrousPing = makeRenderTarget(rw, rh, { hdr: true });
      const atrousPong = makeRenderTarget(rw, rh, { hdr: true });
      const fastScratch = makeRenderTarget(rw, rh, { hdr: true });
      session.onResize((w, h) => {
        atrousPing.setSize(w, h);
        atrousPong.setSize(w, h);
        fastScratch.setSize(w, h);
      });

      const ATROUS_WAVELET_TAPS = [
        [0, 0, 6.0],
        [1, 0, 4.0], [-1, 0, 4.0], [0, 1, 4.0], [0, -1, 4.0],
        [1, 1, 2.5], [-1, -1, 2.5], [1, -1, 2.5], [-1, 1, 2.5],
        [2, 0, 1.0], [-2, 0, 1.0], [0, 2, 1.0], [0, -2, 1.0],
        [2, 2, 0.5], [-2, -2, 0.5], [2, -2, 0.5], [-2, 2, 0.5],
      ] as const;

      // Dedicated tangent-plane + co-located-normal JBU upsample pass for
      // `DirectionalRadiance` when `transport.scale < 1` (writes to `atrousPong`
      // before À-Trous step 0; completely skipped at `scale === 1`).
      const jbuDirectionalMat = makeFullscreenMaterial(() => {
        const vp = session.viewPosition();
        const n = session.decodeGBufferNormal();
        const upsampled = jointBilateralUpsampleTsl({
          coordinate: uv(),
          lowSize: max(f.signalResolution, vec2(2, 2)),
          centerPos: vp.position.xyz,
          centerNormal: n,
          centerZ: max(vp.z, float(0.05)),
          tanHalfFov: f.camTanHalfFov,
          aspect: f.camAspect,
          jitterUV: f.jitter,
          sampleLowGuideAndValue: (tapUV) => {
            const aoDepth = session.sampleSignalLevel('AOFilteredDepth', tapUV, 0);
            return {
              z: max(aoDepth.r.mul(f.depthScale), float(0.02)),
              geom: step(0.0001, aoDepth.r),
              normal: octDecode(vec2(aoDepth.g, aoDepth.b)),
              value: session.sampleSignalLevel('DirectionalRadiance', tapUV, 0),
            };
          },
          planeSigma: 0.04,
          normalPower: 8,
        });
        return max(vec4(upsampled.rgb.mul(geometryMask), upsampled.a), vec4(0));
      });

      const buildAtrousStep = (
        stridePx: number,
        sampleInput: (coord: TslNode) => TslNode,
        withTemporalHistory: boolean,
      ) => makeFullscreenMaterial(() => {
        const texel = vec2(1, 1).div(f.resolution);
        const centerVp = session.viewPosition();
        const centerZ = max(centerVp.z, float(0.05));
        const centerPos = centerVp.position.xyz;
        const centerN = session.decodeGBufferNormal();
        const centerRad = sampleInput(uv());
        const centerLuma = luma(centerRad);

        // §8.4: Contact-proximity / occlusion-guided À-Trous kernel scaling:
        // keep Level-0 (`stridePx === 1`) at exact integer 1-px spacing so the
        // 3×3 base wavelet cleanly integrates the 2×2 IGN noise pattern, and
        // tighten wider levels (`stridePx >= 2`) inside occluded crevices (`ao → 0`).
        const centerAo = clamp(field.readField0(uv()).r, 0, 1);
        const hitStrideScale = stridePx <= 1
          ? float(1)
          : mix(float(0.7), float(1.0), centerAo);

        // Read previous temporal age (`GIHistory.a`) to relax luminance edge-stopping
        // on fresh/disoccluded pixels (REBLUR-lite age-aware À-Trous).
        const velocity = session.sampleSignal('VelocityBuffer').rg;
        const rawUV = uv().sub(velocity);
        const inBounds = step(0, rawUV.x).mul(step(rawUV.x, 1))
          .mul(step(0, rawUV.y)).mul(step(rawUV.y, 1));
        const historyUV = clamp(rawUV, vec2(0), vec2(1));
        const histSample = session.sampleSignal('GIHistory', historyUV);
        const prevAge = clamp(histSample.a, 0, 1).mul(uniforms.giHistoryValid).mul(inBounds);
        // Under deterministicCapture (frozen seed & zero jitter), evaluate the
        // steady-state lumaPhi immediately so consecutive captures reach an exact
        // 0.000000 fixed point without waiting for cold-start age ramp-up.
        const effectiveAge = max(prevAge, deterministicOn);
        const lumaPhi = reblurAgeRelaxedLumaPhiTsl(effectiveAge, 0.45);
        const planeSigma = max(centerZ.mul(0.055), float(0.025));

        let spatial = vec3(0, 0, 0);
        let sw = float(0);
        let neighMin = centerRad;
        let neighMax = centerRad;

        for (const [ox, oy, kw] of ATROUS_WAVELET_TAPS) {
          const p = clamp(
            uv().add(vec2(ox * stridePx, oy * stridePx).mul(texel).mul(hitStrideScale)),
            vec2(0.001),
            vec2(0.999),
          );
          const tapVp = session.viewPositionAt(p);
          const tn = session.decodeGBufferNormal(p);
          // §8.3/§8.4: Tangent-plane distance replaces scalar `|Δz|/z` so slanted
          // walls keep continuous spatial filtering without silhouette bleed.
          const planeDist = abs(dot(tapVp.position.xyz.sub(centerPos), centerN));
          const planeW = exp(planeDist.div(planeSigma).mul(-2.2));
          const normalW = pow(max(dot(centerN, tn), float(0)), 12);
          const tapRad = (ox === 0 && oy === 0) ? centerRad : sampleInput(p);
          const tapLuma = luma(tapRad);
          const relLumaDiff = abs(tapLuma.sub(centerLuma)).div(max(max(centerLuma, tapLuma), float(0.05)));
          const lumaW = exp(relLumaDiff.div(max(lumaPhi, float(0.05))).negate());
          const w = (ox === 0 && oy === 0)
            ? float(kw)
            : planeW.mul(normalW).mul(lumaW).mul(kw);
          spatial = spatial.add(tapRad.mul(w));
          sw = sw.add(w);
          if (withTemporalHistory && (ox !== 0 || oy !== 0)) {
            const validTap = mix(centerRad, tapRad, step(float(0.25), planeW.mul(normalW)));
            neighMin = min(neighMin, validTap);
            neighMax = max(neighMax, validTap);
          }
        }

        const denoised = spatial.div(max(sw, float(0.0001)));
        if (!withTemporalHistory) {
          return max(vec4(denoised.mul(geometryMask), 1), vec4(0));
        }

        const rawPrevious = histSample.rgb;
        const prevFastSample = session.sampleSignal(GI_FAST_HISTORY_SIGNAL, historyUV);
        const histValidMask = uniforms.giHistoryValid.mul(inBounds);
        const motionGate = clamp(length(velocity).mul(300), 0, 1);
        // §8.4 REBLUR-lite true cross-frame dual fast/slow anti-lag:
        // compares the persistent ~2.5-frame fast luminance history against
        // slow `GIHistory` so single-frame spikes stay below the deadzone while
        // real light steps attenuate history weight cleanly (`t90<=12, t95<=18`).
        const { antiLag } = reblurDualHistoryTsl(
          luma(denoised),
          luma(rawPrevious),
          prevFastSample.r,
          histValidMask,
          0.08,
          0.28,
        );
        const margin = max(neighMax.sub(neighMin).mul(0.25), vec3(0.015));
        const clampedPrevious = clamp(rawPrevious, max(neighMin.sub(margin), vec3(0)), neighMax.add(margin));
        const clampGate = max(motionGate, antiLag.mul(0.4));
        const previous = mix(rawPrevious, clampedPrevious, clampGate);
        const vrrtAlphaBoost = session.vrrt.readTileGradAtUv(uv()).a
          .mul(session.vrrt.uniforms.enabled);
        const disoccAtten = float(1).sub(
          max(motionGate.mul(0.45), max(antiLag.mul(0.65), vrrtAlphaBoost.mul(0.55))),
        );
        const historyWeight = uniforms.giHistoryAlpha
          .mul(histValidMask)
          .mul(disoccAtten);
        // Advance normalised temporal age in `.a` (resets on disocclusion / light step).
        const nextAge = clamp(
          prevAge.mul(disoccAtten).add(float(0.18)),
          0,
          1,
        ).mul(geometryMask);
        return max(vec4(mix(denoised, previous, historyWeight).mul(geometryMask), nextAge), vec4(0));
      });

      const atrousMat0Direct = buildAtrousStep(
        1,
        (c) => session.sampleSignal('DirectionalRadiance', c).rgb,
        false,
      );
      const atrousMat0FromJbu = buildAtrousStep(
        1,
        (c) => texture(atrousPong.textures[0]!, c).rgb,
        false,
      );
      const atrousMat1 = buildAtrousStep(
        2,
        (c) => texture(atrousPing.textures[0]!, c).rgb,
        false,
      );
      const atrousMat2 = buildAtrousStep(
        4,
        (c) => texture(atrousPong.textures[0]!, c).rgb,
        true,
      );

      // Persist cross-frame ~2.5-frame fast luminance history (`transport:GIFastHistory`)
      // via ping-pong scratch RT so WebGPU never reads & writes the same texture.
      const fastHistUpdateMat = makeFullscreenMaterial(() => {
        const velocity = session.sampleSignal('VelocityBuffer').rg;
        const rawUV = uv().sub(velocity);
        const inBounds = step(0, rawUV.x).mul(step(rawUV.x, 1))
          .mul(step(0, rawUV.y)).mul(step(rawUV.y, 1));
        const historyUV = clamp(rawUV, vec2(0), vec2(1));
        const prevFast = session.sampleSignal(GI_FAST_HISTORY_SIGNAL, historyUV).r;
        const currLuma = luma(texture(atrousPong.textures[0]!, uv()).rgb);
        const valid = uniforms.giHistoryValid.mul(inBounds);
        const nextFast = mix(currLuma, mix(currLuma, prevFast, float(0.55)), valid);
        return vec4(max(nextFast, float(0)), float(0), float(0), valid);
      });
      const fastHistCopyMat = makeFullscreenMaterial(() => texture(fastScratch.textures[0]!, uv()));

      // §8.3/§8.4: Dual direct / JBU materials for `P07e_RoughSpecular` so
      // `scale === 1` pays zero JBU overhead while `scale < 1` upsamples both
      // L0 radiance and signed L1 anisotropy with tangent-plane + normal JBU.
      const buildRoughSpecMat = (useJbu: boolean) => makeFullscreenMaterial(() => {
        const cVp = session.viewPosition();
        const n = session.decodeGBufferNormal();
        const viewRay = normalize(cVp.position.xyz);
        const r = normalize(reflectDir(viewRay, n));
        let l0: TslNode;
        let l1: TslNode;
        let confidence: TslNode;
        if (useJbu) {
          // Single-pass dual JBU: evaluates the 4-tap `AOFilteredDepth` guide and
          // tangent-plane/normal weights ONCE to upsample both L0 and signed L1.
          const dualUp = jointBilateralUpsampleDualTsl({
            coordinate: uv(),
            lowSize: max(f.signalResolution, vec2(2, 2)),
            centerPos: cVp.position.xyz,
            centerNormal: n,
            centerZ: max(cVp.z, float(0.05)),
            tanHalfFov: f.camTanHalfFov,
            aspect: f.camAspect,
            jitterUV: f.jitter,
            sampleLowGuideAndDualValues: (tapUV) => {
              const aoD = session.sampleSignalLevel('AOFilteredDepth', tapUV, 0);
              return {
                z: max(aoD.r.mul(f.depthScale), float(0.02)),
                geom: step(0.0001, aoD.r),
                normal: octDecode(vec2(aoD.g, aoD.b)),
                valueA: session.sampleSignalAttachmentLevel('DirectionalRadiance', 0, tapUV, 0),
                valueB: session.sampleSignalAttachmentLevel('DirectionalRadiance', 1, tapUV, 0),
              };
            },
            planeSigma: 0.04,
            normalPower: 8,
          });
          l0 = dualUp.valueA.rgb;
          confidence = clamp(dualUp.valueA.a, 0, 1);
          l1 = dualUp.valueB.xyz;
        } else {
          const radSample = session.sampleSignal('DirectionalRadiance');
          const shSample = session.sampleSignalAttachment('DirectionalRadiance', 1);
          l0 = radSample.rgb;
          confidence = clamp(radSample.a, 0, 1);
          l1 = shSample.xyz;
        }
        const roughness = clamp(session.gbufferSample(1).b, 0.04, 1);
        const metallic = session.gbufferSample(0).a;
        const albedo = session.gbufferSample(0).rgb;
        const cosV = clamp(dot(n, viewRay.negate()), 0, 1);
        const f0 = mix(vec3(0.04), albedo, metallic);
        const fresnel = f0.add(vec3(1).sub(f0).mul(pow(float(1).sub(cosV), 5)));
        const lobeGain = exp(roughness.mul(roughness).mul(-3.5));
        const directionalGain = max(
          float(1).add(dot(l1, r).mul(lobeGain).mul(SH_RATIO)),
          float(0),
        );
        const wide = l0.mul(directionalGain.div(Math.PI));
        return max(vec4(wide.mul(fresnel).mul(geometryMask).mul(confidence), confidence), vec4(0));
      });
      const roughSpecDirectMat = buildRoughSpecMat(false);
      const roughSpecJbuMat = buildRoughSpecMat(true);

      session.onDispose(() => {
        atrousPing.dispose();
        atrousPong.dispose();
        fastScratch.dispose();
        jbuDirectionalMat.dispose();
        atrousMat0Direct.dispose();
        atrousMat0FromJbu.dispose();
        atrousMat1.dispose();
        atrousMat2.dispose();
        fastHistUpdateMat.dispose();
        fastHistCopyMat.dispose();
        roughSpecDirectMat.dispose();
        roughSpecJbuMat.dispose();
      });

      executors.set('P07b_DiffuseResolve', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        const useJbu = session.resolutionTiers.signalScale < 0.99;

        if (useJbu) {
          quad.material = jbuDirectionalMat;
          renderer.setRenderTarget(atrousPong);
          quad.render(renderer);
        }

        quad.material = useJbu ? atrousMat0FromJbu : atrousMat0Direct;
        renderer.setRenderTarget(atrousPing);
        quad.render(renderer);

        quad.material = atrousMat1;
        renderer.setRenderTarget(atrousPong);
        quad.render(renderer);

        session.clearSignalOverride('IndirectDiffuseIrradiance');
        const outTarget = session.pool.current('IndirectDiffuseIrradiance');
        quad.material = atrousMat2;
        renderer.setRenderTarget(outTarget);
        quad.render(renderer);

        // Update persistent cross-frame fast luminance history (`transport:GIFastHistory`).
        quad.material = fastHistUpdateMat;
        renderer.setRenderTarget(fastScratch);
        quad.render(renderer);

        session.clearSignalOverride(GI_FAST_HISTORY_SIGNAL);
        quad.material = fastHistCopyMat;
        renderer.setRenderTarget(session.pool.current(GI_FAST_HISTORY_SIGNAL));
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap('IndirectDiffuseIrradiance');
        session.pool.swap(GI_FAST_HISTORY_SIGNAL);
      });

      executors.set('P07e_RoughSpecular', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        session.clearSignalOverride(ROUGH_SPECULAR_SIGNAL);
        quad.material = session.resolutionTiers.signalScale < 0.99
          ? roughSpecJbuMat
          : roughSpecDirectMat;
        renderer.setRenderTarget(session.pool.current(ROUGH_SPECULAR_SIGNAL));
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(ROUGH_SPECULAR_SIGNAL);
      });

      return executors;
    },
  };
}

/** Monotone [0, pi/2] lobe half-angle from normalised anisotropy in [0, 1]. */
function acosApproxFromAniso(aniso: ReturnType<typeof float>) {
  return float(1).sub(clamp(aniso, 0, 1)).mul(Math.PI / 2);
}

/** View-space mirror reflection about `n` for an incident ray pointing at the surface. */
function reflectDir(incident: ReturnType<typeof vec3>, n: ReturnType<typeof vec3>) {
  return incident.sub(n.mul(dot(incident, n).mul(2)));
}

/** TSL smoothstep equivalent of the CPU `ssrBlendWeight` helper. */
export function ssrWeightNode(roughness: ReturnType<typeof float>) {
  const t = clamp(roughness.sub(0.12).div(0.36), 0, 1);
  return float(1).sub(t.mul(t).mul(float(3).sub(t.mul(2))));
}
