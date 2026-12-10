/**
 * §3 AVBOIT (Adaptive Voxel-Based Order-Independent Transparency,
 * Michał Drobot, SIGGRAPH 2025) + Deterministic Compute GPU Particles.
 *
 * Strictly replaces/upgrades `P14_Transparency` in `deferred_screen_space` with
 * four explicit RenderGraph passes (`P14a_OITBoundsWarp`,
 * `P14b_OITExtinctionSplat`, `P14c_OITIntegrate`, `P14d_OITAccumulateResolve`)
 * using pipeline-local signals (`oit:*`) and `TransparentAccum`.
 *
 * Explicitly FORBIDS WOIT / MBOIT / WBOIT and global `SceneColor` R/W.
 */
import {
  Color,
  CustomBlending,
  DoubleSide,
  GreaterEqualDepth,
  LessEqualDepth,
  MeshBasicNodeMaterial,
  NoBlending,
  OneFactor,
  type Material,
  type Mesh,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  If,
  assignMaterialNodes,
  clamp,
  color,
  dot,
  exp,
  float,
  log,
  makeFullscreenMaterial,
  max,
  mix,
  mrt,
  normalMap,
  normalView,
  normalize,
  positionView,
  pow,
  screenUV,
  select,
  sqrt,
  step,
  struct,
  texture,
  textureLevel,
  uniform,
  uv,
  vec3,
  vec4,
  type TslNode,
} from '../../platform/three/tsl.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { buildSunShadowVisibility } from '../lighting/shadowSampling.js';
import type { RenderSession } from '../session/RenderSession.js';
import { AVBOIT_SPLAT_INV_SAMPLES } from '../transparency/avboitState.js';
import { createBoundTransparentMaterial } from './transparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Ordering-only local signal for `P14a_OITBoundsWarp` (1D Depth Warp LUT + bounds). */
export const OIT_BOUNDS_WARP_SIGNAL: LocalSignal = 'oit:BoundsWarp';
/** Ordering-only local signal for `P14b_OITExtinctionSplat` (packed u32 atomics). */
export const OIT_EXTINCTION_SIGNAL: LocalSignal = 'oit:ExtinctionVolume';
/** Ordering-only local signal for `P14c_OITIntegrate` (3D transmittance LUT + early-out). */
export const OIT_TRANSMITTANCE_LUT_SIGNAL: LocalSignal = 'oit:TransmittanceLUT';
/** Full-res RGBA16F exact RGB background transmittance + weighted optical depth. */
export const OIT_TRANSMITTANCE_SIGNAL: LocalSignal = 'oit:Transmittance';

export const AVBOIT_LOCAL_SIGNALS: readonly LocalSignal[] = [
  OIT_BOUNDS_WARP_SIGNAL,
  OIT_EXTINCTION_SIGNAL,
  OIT_TRANSMITTANCE_LUT_SIGNAL,
  OIT_TRANSMITTANCE_SIGNAL,
] as const;

export const AVBOIT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P14a_OITBoundsWarp',
    'P14a AVBOIT Bounds + GPU auto-halving 1D Depth Warp LUT + GPU particles',
    'transparency',
    'M3',
    [],
    [OIT_BOUNDS_WARP_SIGNAL],
    'transparency',
  ),
  makePassSpec(
    'P14b_OITExtinctionSplat',
    'P14b AVBOIT 1/8 packed u32 atomic extinction splat (8|8|8|8 mono, 10|10|10 color)',
    'transparency',
    'M3',
    ['GBufferDepth', OIT_BOUNDS_WARP_SIGNAL],
    [OIT_EXTINCTION_SIGNAL],
    'transparency',
  ),
  makePassSpec(
    'P14c_OITIntegrate',
    'P14c AVBOIT prefix transmittance integration + 16x16 Early-Out indirect tiles',
    'transparency',
    'M3',
    [OIT_BOUNDS_WARP_SIGNAL, OIT_EXTINCTION_SIGNAL],
    [OIT_TRANSMITTANCE_LUT_SIGNAL],
    'transparency',
  ),
  makePassSpec(
    'P14d_OITAccumulateResolve',
    'P14d AVBOIT unordered accumulate (-2.0 slice offset) + fog/shadow + resolve',
    'transparency',
    'M3',
    ['GBufferDepth', OIT_BOUNDS_WARP_SIGNAL, OIT_TRANSMITTANCE_LUT_SIGNAL],
    ['TransparentAccum', OIT_TRANSMITTANCE_SIGNAL],
    'transparency',
    {
      optionalReads: ['ShadowDepth', 'FogPrefix', 'FroxelGrid'],
    },
  ),
];

export interface AvboitMaterialSet {
  readonly main: MeshBasicNodeMaterial;
  readonly splat: MeshBasicNodeMaterial;
  readonly baseline: MeshBasicNodeMaterial;
}

/**
 * Build the AVBOIT transparent material trio (Accumulate + Extinction Splat +
 * Baseline A/B fallback) for a layer-1 transparent surface.
 */
export function createAvboitTransparentMaterials(
  options: Record<string, unknown>,
  session: RenderSession,
): AvboitMaterialSet {
  const ctx = session.transparencyContext;
  const avboit = session.avboit;
  const [fr, fg, fb, fa] = factorRGBA(options['baseColorFactor'], [1, 1, 1, 1]);
  const ef = factorRGBA(options['emissive'], [0, 0, 0, 1]);
  const opacityUniform = uniform((options['opacity'] as number | undefined) ?? 0.55);
  const side: Side = options['side'] !== undefined ? (options['side'] as Side) : DoubleSide;
  const rawTint = options['transmissionTint'] as readonly [number, number, number] | undefined;
  const hasTint = Array.isArray(rawTint) && rawTint.length === 3;
  const tintVec = hasTint
    ? vec3(
      Math.min(1, Math.max(0, rawTint[0]!)),
      Math.min(1, Math.max(0, rawTint[1]!)),
      Math.min(1, Math.max(0, rawTint[2]!)),
    )
    : vec3(0, 0, 0);

  // ---- 1. P14b Extinction Splat Material (1/8 grid, atomic u32 writes) ---
  const splat = new MeshBasicNodeMaterial();
  splat.side = side;
  splat.depthTest = false;
  splat.depthWrite = false;
  splat.colorWrite = false;
  splat.blending = NoBlending;

  const splatFrag = Fn(() => {
    const mapSample = options['map'] ? texture(options['map'], uv()) : null;
    const texAlpha = mapSample ? mapSample.a : float(1);
    const rawAlphaTest = options['alphaTest'];
    if (typeof rawAlphaTest === 'number' && rawAlphaTest > 0 && mapSample) {
      texAlpha.mul(fa).lessThanEqual(float(rawAlphaTest)).discard();
    }

    const fragViewZ = max(positionView.z.mul(-1), float(0));
    const sd = ctx.sceneDepthTexNode;
    const occBias = max(float(0.025), sd.g.mul(0.005));
    sd.a.greaterThan(0.5).and(fragViewZ.greaterThan(sd.g.add(occBias))).discard();

    const effAlpha = clamp(texAlpha.mul(opacityUniform).mul(fa), 0, 0.995);
    effAlpha.lessThanEqual(0.004).discard();

    const sub = avboit.splatSubsampleInfoNode(screenUV);
    const warp = avboit.sampleDepthWarpNode(fragViewZ);

    if (hasTint) {
      const alphaAbs = vec3(
        effAlpha.mul(float(1).sub(tintVec.r)),
        effAlpha.mul(float(1).sub(tintVec.g)),
        effAlpha.mul(float(1).sub(tintVec.b)),
      );
      const tauRgbSub = vec3(
        log(max(float(1).sub(alphaAbs.r), float(0.0001))).mul(-AVBOIT_SPLAT_INV_SAMPLES),
        log(max(float(1).sub(alphaAbs.g), float(0.0001))).mul(-AVBOIT_SPLAT_INV_SAMPLES),
        log(max(float(1).sub(alphaAbs.b), float(0.0001))).mul(-AVBOIT_SPLAT_INV_SAMPLES),
      );
      If(warp.allowInterpNext.greaterThan(0.5).and(warp.slice1.notEqual(warp.slice0)), () => {
        avboit.splatColorSliceNode(sub.cellIdx, warp.slice0, tauRgbSub.mul(float(1).sub(warp.frac)), sub.dither);
        avboit.splatColorSliceNode(sub.cellIdx, warp.slice1, tauRgbSub.mul(warp.frac), sub.dither);
      }).Else(() => {
        avboit.splatColorSliceNode(sub.cellIdx, warp.slice0, tauRgbSub, sub.dither);
      });
    } else {
      const tauMonoSub = log(max(float(1).sub(effAlpha), float(0.0001))).mul(-AVBOIT_SPLAT_INV_SAMPLES);
      If(warp.allowInterpNext.greaterThan(0.5).and(warp.slice1.notEqual(warp.slice0)), () => {
        avboit.splatMonoSliceNode(sub.cellIdx, warp.slice0, tauMonoSub.mul(float(1).sub(warp.frac)), sub.dither);
        avboit.splatMonoSliceNode(sub.cellIdx, warp.slice1, tauMonoSub.mul(warp.frac), sub.dither);
      }).Else(() => {
        avboit.splatMonoSliceNode(sub.cellIdx, warp.slice0, tauMonoSub, sub.dither);
      });
    }
    return vec4(0, 0, 0, 0);
  })();
  assignMaterialNodes(splat, { fragmentNode: splatFrag });

  // ---- 2. P14d Unordered 4-MRT Accumulation Material ---------------------
  const main = new MeshBasicNodeMaterial();
  main.side = side;
  main.transparent = true;
  main.depthTest = true;
  main.depthWrite = false;
  main.blending = CustomBlending;
  main.blendSrc = OneFactor;
  main.blendDst = OneFactor;
  main.blendSrcAlpha = OneFactor;
  main.blendDstAlpha = OneFactor;

  const evalAlphaAndDepth = (doDiscard: boolean): {
    readonly fragViewZ: TslNode;
    readonly effAlpha: TslNode;
    readonly alphaEffRgb: TslNode;
    readonly tauExactRgb: TslNode;
  } => {
    const mapSample = options['map'] ? texture(options['map'], uv()) : null;
    const texAlpha = mapSample ? mapSample.a : float(1);
    const rawAlphaTest = options['alphaTest'];
    if (doDiscard && typeof rawAlphaTest === 'number' && rawAlphaTest > 0 && mapSample) {
      texAlpha.mul(fa).lessThanEqual(float(rawAlphaTest)).discard();
    }

    const fragViewZ = max(positionView.z.mul(-1), float(0));
    const opaqueGeom = ctx.sceneDepthTexNode.a;
    const opaqueViewZ = ctx.sceneDepthTexNode.g;
    const occBias = max(float(0.015), opaqueViewZ.mul(0.003));
    const isOccluded = opaqueGeom.greaterThan(0.5).and(fragViewZ.greaterThan(opaqueViewZ.add(occBias)));
    if (doDiscard) {
      isOccluded.discard();
    }

    const unoccludedMask = float(1).sub(
      step(0.5, opaqueGeom).mul(step(opaqueViewZ.add(occBias), fragViewZ)),
    );
    const effAlpha = clamp(texAlpha.mul(opacityUniform).mul(fa), 0, 0.995).mul(unoccludedMask);
    if (doDiscard) {
      effAlpha.lessThanEqual(0.004).discard();
    }

    const alphaEffRgb = hasTint
      ? vec3(
        effAlpha.mul(float(1).sub(tintVec.r)),
        effAlpha.mul(float(1).sub(tintVec.g)),
        effAlpha.mul(float(1).sub(tintVec.b)),
      )
      : vec3(effAlpha, effAlpha, effAlpha);

    const tauExactRgb = vec3(
      log(max(float(1).sub(alphaEffRgb.r), float(0.0001))).mul(-1),
      log(max(float(1).sub(alphaEffRgb.g), float(0.0001))).mul(-1),
      log(max(float(1).sub(alphaEffRgb.b), float(0.0001))).mul(-1),
    );
    return { fragViewZ, effAlpha, alphaEffRgb, tauExactRgb };
  };

  // Single-pass 4-MRT evaluation: runs depth warp, 3D transmittance lookup,
  // 3D froxel prefix lookup, and sun shadow ONCE per transparent fragment.
  const TransMeshMrtStruct = struct(
    { output: 'vec4', g1: 'vec4', g2: 'vec4', g3: 'vec4' },
    'AvboitMeshMrt',
  );
  const meshMrt = Fn(() => {
    const s = evalAlphaAndDepth(true);
    const mapSample = options['map'] ? texture(options['map'], uv()) : null;
    let base = mapSample
      ? mapSample.rgb
      : color(options['baseColor'] ?? new Color(0.8, 0.8, 0.8));
    if (options['baseColorFactor']) base = base.mul(vec3(fr, fg, fb));

    const emissiveTerm = options['emissiveMap']
      ? texture(options['emissiveMap'], uv()).rgb.mul(vec3(ef[0], ef[1], ef[2]))
      : vec3(ef[0], ef[1], ef[2]);

    const viewNormal = options['normalMap']
      ? normalize(normalMap(texture(options['normalMap'], uv()).xyz))
      : normalize(normalView);
    // Main directional CSM + PCF/PCSS shadow linkage (excludes opaque-only
    // screen-space contact shadow since transparent geometry is not in sceneDepth).
    const shadowVis = buildSunShadowVisibility(
      session,
      vec4(positionView.xyz, 1),
      viewNormal,
      ctx.lightDirectionView,
      screenUV,
      { includeContactShadow: false },
    );
    const ndl = max(dot(viewNormal, normalize(ctx.lightDirectionView)), 0);
    const viewDir = normalize(positionView.xyz.mul(-1));
    const fresnel = float(0.04).add(
      float(0.96).mul(pow(clamp(float(1).sub(max(dot(viewNormal, viewDir), 0)), 0, 1), 5)),
    );
    const directTerm = ctx.lightColor.mul(ctx.lightIntensity).mul(ndl).mul(shadowVis).div(Math.PI);
    const lit = base
      .mul(directTerm.add(ctx.ambientColor))
      .add(ctx.lightColor.mul(fresnel.mul(0.18).mul(ctx.lightIntensity).mul(shadowVis).div(Math.PI)))
      .add(emissiveTerm);

    const warp = avboit.sampleDepthWarpNode(s.fragViewZ);
    const tBefore = avboit.sampleTransmittance3DNode(screenUV, warp.physCoord);

    const fv = session.froxelVolume;
    const froxelOn = step(float(0.5), fv.uniforms.froxelActive);
    const fragDist = sqrt(max(dot(positionView.xyz, positionView.xyz), float(0)));
    const pref3D = fv.samplePrefix3DNode(screenUV, fragDist);
    const tauFogAna = ctx.fogDensity.mul(fragDist);
    const tFogAna = exp(tauFogAna.mul(-1));
    const sFogAna = ctx.fogColor.mul(float(1).sub(tFogAna));
    const tFog = mix(vec3(tFogAna, tFogAna, tFogAna), pref3D.transmittanceRgb, froxelOn);
    const sFog = mix(sFogAna, pref3D.scatter, froxelOn);

    const premulFogged = lit.mul(s.alphaEffRgb).mul(tFog).add(sFog.mul(s.alphaEffRgb));
    const weightedRgb = tBefore.mul(premulFogged);
    const wRgb = tBefore.mul(s.alphaEffRgb);
    const wScalar = dot(wRgb, vec3(0.3333333, 0.3333333, 0.3333333));
    const optDepth = wScalar.mul(s.fragViewZ);
    const wApprox = dot(s.alphaEffRgb, vec3(0.3333333, 0.3333333, 0.3333333));

    return TransMeshMrtStruct(
      vec4(max(weightedRgb, vec3(0)), wScalar),
      vec4(wRgb, optDepth),
      vec4(0, 0, 0, wApprox.mul(session.frameUniforms.cameraMotionUV.x)),
      vec4(s.tauExactRgb, float(0)),
    );
  })().toVar('avboitMeshMrt');

  assignMaterialNodes(main, {
    mrtNode: mrt({
      output: meshMrt.get('output'),
      g1: meshMrt.get('g1'),
      g2: meshMrt.get('g2'),
      g3: meshMrt.get('g3'),
    }),
  });

  // ---- 3. Baseline Fallback Material (for signed A/B comparison) ---------
  const baseline = createBoundTransparentMaterial(options, ctx);

  main.userData['avboitSplatMaterial'] = splat;
  main.userData['avboitBaselineMaterial'] = baseline;
  main.userData['avboitHasTint'] = hasTint;

  return { main, splat, baseline };
}

export function createAvboitTransparencyFeature(session: RenderSession): RenderFeature {
  const clearZero = new Color(0, 0, 0);
  const avboit = session.avboit;
  session.ensureLocalSignalTarget(OIT_TRANSMITTANCE_SIGNAL, 'render', { hdr: true });

  // Fullscreen Resolve -> TransparentAccum
  const resolveColorMat = makeFullscreenMaterial(() => Fn(() => {
    const cov = textureLevel(avboit.accumTarget.textures[0]!, uv(), 0);
    const wt = textureLevel(avboit.accumTarget.textures[1]!, uv(), 0);
    const add = textureLevel(avboit.accumTarget.textures[2]!, uv(), 0);
    const tau = textureLevel(avboit.accumTarget.textures[3]!, uv(), 0).rgb;

    const tExact = vec3(
      exp(max(tau.r, float(0)).mul(-1)),
      exp(max(tau.g, float(0)).mul(-1)),
      exp(max(tau.b, float(0)).mul(-1)),
    );
    const oneMinusT = max(vec3(1, 1, 1).sub(tExact), vec3(0));
    const normR = select(
      wt.r.greaterThan(0.0001),
      clamp(oneMinusT.r.div(max(wt.r, float(0.0001))), 0.5, 1.5),
      float(0),
    );
    const normG = select(
      wt.g.greaterThan(0.0001),
      clamp(oneMinusT.g.div(max(wt.g, float(0.0001))), 0.5, 1.5),
      float(0),
    );
    const normB = select(
      wt.b.greaterThan(0.0001),
      clamp(oneMinusT.b.div(max(wt.b, float(0.0001))), 0.5, 1.5),
      float(0),
    );
    const resolvedRgb = cov.rgb.mul(vec3(normR, normG, normB)).add(add.rgb);
    const meanCoverage = clamp(dot(oneMinusT, vec3(0.3333333, 0.3333333, 0.3333333)), 0, 1);
    return vec4(max(resolvedRgb, vec3(0)), meanCoverage);
  })());

  // Fullscreen Resolve -> oit:Transmittance (exact RGB background transmittance + representative depth)
  const resolveTransMat = makeFullscreenMaterial(() => Fn(() => {
    const wt = textureLevel(avboit.accumTarget.textures[1]!, uv(), 0);
    const add = textureLevel(avboit.accumTarget.textures[2]!, uv(), 0).rgb;
    const tauG3 = textureLevel(avboit.accumTarget.textures[3]!, uv(), 0);
    const tau = tauG3.rgb;
    const tExact = vec3(
      exp(max(tau.r, float(0)).mul(-1)),
      exp(max(tau.g, float(0)).mul(-1)),
      exp(max(tau.b, float(0)).mul(-1)),
    );
    const wSum = dot(wt.rgb, vec3(0.3333333, 0.3333333, 0.3333333));
    const addLum = dot(max(add, vec3(0)), vec3(0.2126, 0.7152, 0.0722));
    const totalW = wSum.add(addLum);
    const optDepth = select(
      totalW.greaterThan(0.0001),
      wt.a.add(tauG3.a).div(max(totalW, float(0.0001))),
      float(0),
    );
    return vec4(clamp(tExact, vec3(0), vec3(1)), max(optDepth, float(0)));
  })());

  // Baseline mode -> oit:Transmittance mirror `(1 - a, 1 - a, 1 - a, 0)`
  const baselineTransMat = makeFullscreenMaterial(() => Fn(() => {
    const accum = session.sampleSignalLevel('TransparentAccum', uv(), 0);
    const tScalar = clamp(float(1).sub(accum.a), 0, 1);
    return vec4(tScalar, tScalar, tScalar, float(0));
  })());

  session.onDispose(() => {
    resolveColorMat.dispose();
    resolveTransMat.dispose();
    baselineTransMat.dispose();
  });

  let currentFrameIndex = 0;

  return {
    id: 'avboit_transparency',
    passes: AVBOIT_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      session.transparencyContext.sceneDepthTexNode.value = session.sceneDepth.textures[0];
      avboit.sceneDepthTexNode.value = session.sceneDepth.textures[0];
      const tc = ctx.config.transparency;
      avboit.mode = tc.mode;
      avboit.particlesEnabled = tc.particles;
      avboit.particlePreset = tc.particlePreset;
      avboit.uniforms.physicalBudget.value = tc.physicalSlices;
      avboit.uniforms.initialVirtualSlices.value = tc.virtualSlices;
      avboit.uniforms.depthOffsetSlices.value = tc.depthOffsetSlices;
      avboit.uniforms.earlyOutEnabled.value = tc.earlyOutDepth ? 1 : 0;
      currentFrameIndex = ctx.history.frameId;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const hasTransparentWork = (): boolean =>
        session.platform.queues.transparent.length > 0
        || (avboit.particlesEnabled && avboit.particlePreset !== 'off');

      executors.set('P14a_OITBoundsWarp', (ctx) => {
        if (avboit.mode !== 'avboit' || !hasTransparentWork()) return;
        avboit.runBoundsAndWarp(
          session.platform.camera,
          currentFrameIndex,
          ctx.config.coordinates.depth === 'reversed',
        );
      });

      executors.set('P14b_OITExtinctionSplat', () => {
        if (avboit.mode !== 'avboit' || !hasTransparentWork()) return;
        const renderer = session.platform.renderer;
        const scene = session.platform.scene;
        const camera = session.platform.camera;

        avboit.clearExtinctionBuffers();

        const savedMats: Array<{ mesh: Mesh; prev: Material | Material[] }> = [];
        for (const item of session.platform.queues.transparent) {
          const mesh = item.mesh;
          if (!mesh.visible || !mesh.layers.isEnabled(1)) continue;
          const mat = mesh.material as Material | undefined;
          const splatMat = mat && 'userData' in mat
            ? (mat.userData['avboitSplatMaterial'] as Material | undefined)
            : undefined;
          if (splatMat) {
            savedMats.push({ mesh, prev: mesh.material });
            mesh.material = splatMat;
          }
        }

        const prevSort = renderer.sortObjects;
        renderer.sortObjects = false;
        camera.layers.set(1);
        renderer.setRenderTarget(avboit.splatDummyTarget);
        renderer.setClearColor(clearZero, 0);
        renderer.clear();
        renderer.render(scene, camera);

        if (avboit.particlesEnabled && avboit.particlePreset !== 'off') {
          const prevAutoClear = renderer.autoClear;
          renderer.autoClear = false;
          camera.layers.set(0);
          renderer.render(avboit.particleSplatScene, camera);
          renderer.autoClear = prevAutoClear;
        }

        renderer.setRenderTarget(null);
        camera.layers.set(0);
        renderer.sortObjects = prevSort;
        for (const entry of savedMats) {
          entry.mesh.material = entry.prev;
        }
      });

      executors.set('P14c_OITIntegrate', () => {
        if (avboit.mode !== 'avboit' || !hasTransparentWork()) return;
        avboit.runIntegrateAndEarlyOut();
      });

      executors.set('P14d_OITAccumulateResolve', (ctx) => {
        // §10.2 Zero-cost empty-scene fast path: when neither transparent meshes nor
        // particles are present, skip all 1080p AVBOIT clear/resolve passes and bind
        // exact semantic fallbacks (TransparentAccum=0, oit:Transmittance=1).
        if (!hasTransparentWork()) {
          session.bindZeroFallback('TransparentAccum');
          session.bindWhiteFallback(OIT_TRANSMITTANCE_SIGNAL);
          return;
        }
        session.clearSignalOverride('TransparentAccum');
        session.clearSignalOverride(OIT_TRANSMITTANCE_SIGNAL);
        const renderer = session.platform.renderer;
        const rendererApi = renderer as unknown as { setClearDepth?: (d: number) => void };
        const scene = session.platform.scene;
        const camera = session.platform.camera;
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? GreaterEqualDepth : LessEqualDepth;
        const syncDepthFunc = (mat: Material | Material[] | undefined): void => {
          if (!mat) return;
          if (Array.isArray(mat)) {
            for (const m of mat) {
              if (m.depthFunc !== depthFunc) m.depthFunc = depthFunc;
            }
          } else if (mat.depthFunc !== depthFunc) {
            mat.depthFunc = depthFunc;
          }
        };

        if (avboit.mode === 'baseline') {
          const savedMats: Array<{ mesh: Mesh; prev: Material | Material[] }> = [];
          for (const item of session.platform.queues.transparent) {
            const mesh = item.mesh;
            if (!mesh.visible || !mesh.layers.isEnabled(1)) continue;
            const mat = mesh.material as Material | undefined;
            const baseMat = mat && 'userData' in mat
              ? (mat.userData['avboitBaselineMaterial'] as Material | undefined)
              : undefined;
            if (baseMat) {
              syncDepthFunc(baseMat);
              savedMats.push({ mesh, prev: mesh.material });
              mesh.material = baseMat;
            } else {
              syncDepthFunc(mat);
            }
          }
          const target = session.pool.current('TransparentAccum');
          camera.layers.set(1);
          renderer.setRenderTarget(target);
          renderer.setClearColor(clearZero, 0);
          rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
          renderer.clear();
          renderer.render(scene, camera);
          rendererApi.setClearDepth?.(1);
          renderer.setRenderTarget(null);
          camera.layers.set(0);
          for (const entry of savedMats) {
            entry.mesh.material = entry.prev;
          }
          session.pool.swap('TransparentAccum');

          // Mirror scalar transmittance into oit:Transmittance so P15 stays uniform
          session.platform.quad.material = baselineTransMat;
          renderer.setRenderTarget(session.pool.current(OIT_TRANSMITTANCE_SIGNAL));
          session.platform.quad.render(renderer);
          renderer.setRenderTarget(null);
          session.pool.swap(OIT_TRANSMITTANCE_SIGNAL);
          return;
        }

        // Sync Reversed-Z / Forward-Z depthFunc across early-out quad, transparent meshes, and GPU particles
        syncDepthFunc(avboit.earlyOutMesh.material as Material);
        syncDepthFunc(avboit.particleAccumMesh.material as Material);
        for (const item of session.platform.queues.transparent) {
          syncDepthFunc(item.mesh.material as Material | Material[]);
        }

        // ---- AVBOIT Step 1: Clear 4-MRT accumTarget + Optional Early-Out drawIndirect depth pre-pass
        const prevAutoClear = renderer.autoClear;
        const prevSort = renderer.sortObjects;

        renderer.setRenderTarget(avboit.accumTarget);
        renderer.setClearColor(clearZero, 0);
        rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
        renderer.clear(true, true, false);
        renderer.autoClear = false;
        renderer.sortObjects = false;

        if (avboit.uniforms.earlyOutEnabled.value > 0.5) {
          camera.layers.set(0);
          renderer.render(avboit.earlyOutScene, camera);
        }

        // ---- AVBOIT Step 2: Arbitrary-order rasterization of transparent meshes + GPU particles
        camera.layers.set(1);
        renderer.render(scene, camera);

        if (avboit.particlesEnabled && avboit.particlePreset !== 'off') {
          camera.layers.set(0);
          renderer.render(avboit.particleAccumScene, camera);
        }

        rendererApi.setClearDepth?.(1);
        renderer.autoClear = prevAutoClear;
        renderer.sortObjects = prevSort;
        camera.layers.set(0);

        // ---- AVBOIT Step 3: Fullscreen Resolve -> TransparentAccum & oit:Transmittance
        session.platform.quad.material = resolveColorMat;
        renderer.setRenderTarget(session.pool.current('TransparentAccum'));
        session.platform.quad.render(renderer);
        session.pool.swap('TransparentAccum');

        session.platform.quad.material = resolveTransMat;
        renderer.setRenderTarget(session.pool.current(OIT_TRANSMITTANCE_SIGNAL));
        session.platform.quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(OIT_TRANSMITTANCE_SIGNAL);
      });

      return executors;
    },
  };
}
