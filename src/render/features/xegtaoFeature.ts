/**
 * §2.4 — Independent XeGTAO control baseline (four-step pipeline).
 *
 * `P04g` weighted 5-level depth prefilter -> `P04h` 3-slice x 8-step x 2-side
 * GTAO horizon integration consuming the weighted depth pyramid + bent normal
 * -> `P04i` edge-preserving spatial denoise. `P04a_AODepth` selects this AO
 * when `lighting.aoBackend === 'xegtao'`, giving a signed A/B yardstick against
 * the shared SSILVB bitmask with a separate weighted depth MIP chain
 * (`docs/补充.md` §2: AO mips are weighted averages, SSR Hi-Z is Min/Max).
 */
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  fract,
  makeFullscreenMaterial,
  max,
  mix,
  normalize,
  pow,
  sin,
  sqrt,
  step,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
} from '../../platform/three/tsl.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { viewPositionFromLinearZ } from '../transport/sharedVisibility.js';
import { XEGTAO_SLICES, XEGTAO_STEPS, XEGTAO_THICKNESS } from '../transport/xegtao.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const XEGTAO_DEPTH_SIGNAL: LocalSignal = 'gi:XegtaoDepth';
export const XEGTAO_RAW_SIGNAL: LocalSignal = 'gi:XegtaoRaw';
export const XEGTAO_AO_SIGNAL: LocalSignal = 'gi:XegtaoAO';

export const XEGTAO_LOCAL_SIGNALS: readonly LocalSignal[] = [
  XEGTAO_DEPTH_SIGNAL,
  XEGTAO_RAW_SIGNAL,
  XEGTAO_AO_SIGNAL,
];

const XEGTAO_CONDITION: RenderPassSpec['condition'] = {
  kind: 'flag',
  path: 'lighting.aoBackend',
  equals: 'xegtao',
};

export const XEGTAO_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04g_XeGtaoPrefilter',
    'P04g XeGTAO PrefilterDepths · 5-level weighted depth MIP chain',
    'hierarchy',
    'M2',
    ['GBufferDepth'],
    [XEGTAO_DEPTH_SIGNAL],
    'xegtao',
    { extent: 'quarter', condition: XEGTAO_CONDITION },
  ),
  makePassSpec(
    'P04h_XeGtaoMain',
    'P04h XeGTAO MainPass · 3-slice GTAO horizon integral over weighted depth MIPs + bent normal',
    'hierarchy',
    'M2',
    [XEGTAO_DEPTH_SIGNAL, 'GBufferDepth'],
    [XEGTAO_RAW_SIGNAL],
    'xegtao',
    { extent: 'half', condition: XEGTAO_CONDITION },
  ),
  makePassSpec(
    'P04i_XeGtaoDenoise',
    'P04i XeGTAO Denoise · edge-preserving depth/normal bilateral filter',
    'hierarchy',
    'M2',
    [XEGTAO_RAW_SIGNAL, 'GBufferDepth'],
    [XEGTAO_AO_SIGNAL],
    'xegtao',
    { extent: 'half', condition: XEGTAO_CONDITION },
  ),
];

export function createXegtaoFeature(session: RenderSession): RenderFeature {
  const f = session.frameUniforms;
  session.ensureLocalSignalTarget(XEGTAO_DEPTH_SIGNAL, 'quarter', { hdr: true });
  session.ensureLocalSignalTarget(XEGTAO_RAW_SIGNAL, 'half', { hdr: true });
  session.ensureLocalSignalTarget(XEGTAO_AO_SIGNAL, 'half', { hdr: true });

  const pyramid = session.xegtaoPyramid;
  const sceneDepthTex = session.sceneDepth.textures[0]!;
  const rotation = uniform(0);
  const radiusScale = uniform(1);
  session.registerUniforms({ xegtaoRotation: rotation, xegtaoRadiusScale: radiusScale });

  /**
   * Sample linear viewZ + geometry flag at the mip level appropriate for step
   * `s`: steps 1..2 read 1x `sceneDepth` for crisp contact crevices; steps
   * 3..7 read weighted mips 0..2; step 8 reads the exported `gi:XegtaoDepth`
   * (mip 3) signal declared in `P04h_XeGtaoMain.reads`.
   */
  const sampleWeightedDepthTap = (s: number, tapUV: TslNode): { readonly z: TslNode; readonly geom: TslNode } => {
    if (s <= 2) {
      const sd = textureLevel(sceneDepthTex, tapUV, 0);
      return { z: sd.g, geom: step(0.5, sd.a) };
    }
    if (s <= 4) {
      const m0 = textureLevel(pyramid.mipTexture(0), tapUV, 0);
      return { z: m0.r, geom: step(0.5, m0.a) };
    }
    if (s <= 6) {
      const m1 = textureLevel(pyramid.mipTexture(1), tapUV, 0);
      return { z: m1.r, geom: step(0.5, m1.a) };
    }
    if (s === 7) {
      const m2 = textureLevel(pyramid.mipTexture(2), tapUV, 0);
      return { z: m2.r, geom: step(0.5, m2.a) };
    }
    const m3 = session.sampleSignalLevel(XEGTAO_DEPTH_SIGNAL, tapUV, 0);
    return { z: m3.r, geom: step(0.5, m3.a) };
  };

  const buildMainMaterial = (): ReturnType<typeof makeFullscreenMaterial> => {
    const cVp = session.viewPosition();
    const centerPos = cVp.position.xyz;
    const n = session.decodeGBufferNormal();
    const geometryMask = session.geometryMask();
    const worldRadius = clamp(cVp.z.mul(0.18), 0.12, 2.5).mul(radiusScale);
    const uvPerMetre = vec2(
      float(1).div(max(f.camTanHalfFov.mul(f.camAspect).mul(cVp.z).mul(2), float(0.0001))),
      float(1).div(max(f.camTanHalfFov.mul(cVp.z).mul(2), float(0.0001))),
    );

    // Frame-invariant spatial interleaved gradient noise (decorrelates slice
    // directions across the 3x3 bilateral denoiser without frame-to-frame A/A' noise).
    const halfPx = floor(uv().mul(f.resolution).mul(0.5));
    const spatialNoise = fract(
      float(52.9829189).mul(fract(halfPx.x.mul(0.06711056).add(halfPx.y.mul(0.00583715)))),
    );
    const sliceJitter = spatialNoise.mul(Math.PI / XEGTAO_SLICES);
    const stepJitter = fract(spatialNoise.mul(1.6180339)).mul(0.5);

    let visSum = float(0);
    let bent = vec3(0, 0, 0);
    for (let slice = 0; slice < XEGTAO_SLICES; slice += 1) {
      const angle = float((Math.PI * slice) / XEGTAO_SLICES).add(sliceJitter).add(rotation);
      const dir2 = vec2(cos(angle), sin(angle));
      // Track MAXIMUM occluder elevation sin(phi) in [0, 1] on each side, then
      // convert once to zenith sin(h) = cos(phi) = sqrt(1 - maxElev^2).
      // (Taking `max` on `sin(h)` directly locked any slice with a single open
      // step to sinH = 1.0 and collapsed whole-scene occlusion to ~0.998.)
      let maxElev1 = float(0);
      let maxElev2 = float(0);
      for (let s = 1; s <= XEGTAO_STEPS; s += 1) {
        const stepFrac = float(s - 0.75).add(stepJitter).div(XEGTAO_STEPS);
        const r = worldRadius.mul(stepFrac);
        for (const side of [1, -1] as const) {
          const rawTapUV = uv().add(dir2.mul(side).mul(r).mul(uvPerMetre));
          const inTex = step(0.001, rawTapUV.x).mul(step(rawTapUV.x, 0.999))
            .mul(step(0.001, rawTapUV.y)).mul(step(rawTapUV.y, 0.999));
          const tapUV = clamp(rawTapUV, vec2(0.001), vec2(0.999));
          const tap = sampleWeightedDepthTap(s, tapUV);
          const tapPos = viewPositionFromLinearZ(tapUV, tap.z, f.camTanHalfFov, f.camAspect);
          const diff = tapPos.sub(centerPos);
          const dist2 = max(dot(diff, diff), float(0.0004));
          const dist = sqrt(dist2);
          // XeGTAO piecewise-linear falloff (`XE_GTAO_DEFAULT_FALLOFF_RANGE = 0.615`):
          // full geometric weight inside the inner 60% of the radius, smooth fade to 0 at R.
          const falloffRange = max(worldRadius.mul(0.55), float(0.04));
          const falloffFrom = worldRadius.mul(0.60);
          const falloff = clamp(
            float(1).sub(max(dist.sub(falloffFrom), float(0)).div(falloffRange).mul(1 - XEGTAO_THICKNESS * 0.35)),
            0,
            1,
          );
          const rawSinPhi = clamp(dot(diff.div(dist), n).sub(0.02).div(0.98), 0, 1);
          const elevation = clamp(rawSinPhi.mul(tap.geom).mul(inTex).mul(falloff), 0, 1);
          if (side === 1) maxElev1 = max(maxElev1, elevation);
          else maxElev2 = max(maxElev2, elevation);
        }
      }
      const sinH1 = sqrt(max(float(1).sub(maxElev1.mul(maxElev1)), float(0)));
      const sinH2 = sqrt(max(float(1).sub(maxElev2.mul(maxElev2)), float(0)));
      const vis = clamp(sinH1.mul(sinH1).add(sinH2.mul(sinH2)).mul(0.5), 0, 1);
      visSum = visSum.add(vis);
      const tilt = maxElev2.sub(maxElev1);
      bent = bent.add(vec3(dir2.x.mul(tilt), dir2.y.mul(tilt), vis));
    }
    const rawAo = clamp(visSum.div(XEGTAO_SLICES), 0, 1);
    // Sky pixels resolve to AO=1 so bilateral neighbours never bleed sky-zero into silhouettes.
    const ao = mix(float(1), rawAo, geometryMask);
    const bentDir = normalize(bent.add(n.mul(0.35)).add(vec3(0, 0, 0.0001)));
    // .rgb = bent normal, .a = raw AO; the denoiser owns the final `.r` AO.
    return makeFullscreenMaterial(() => vec4(bentDir.x, bentDir.y, bentDir.z, ao));
  };

  const buildDenoiseMaterial = (): ReturnType<typeof makeFullscreenMaterial> => {
    const texel = vec2(1, 1).div(f.resolution).mul(2);
    const centerDepth = session.viewPosition().normDepth;
    const centerN = session.decodeGBufferNormal();
    const geometryMask = session.geometryMask();
    let sum = float(0);
    let wsum = float(0);
    let bent = vec3(0, 0, 0);
    const offsets = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]] as const;
    for (const [ox, oy] of offsets) {
      const p = clamp(uv().add(vec2(ox, oy).mul(texel)), vec2(0.001), vec2(0.999));
      const raw = session.sampleSignal(XEGTAO_RAW_SIGNAL, p);
      const vp = session.viewPositionAt(p);
      const td = vp.normDepth;
      const tn = session.decodeGBufferNormal(p);
      const depthW = clamp(float(1).sub(abs(td.sub(centerDepth)).mul(60)), 0, 1);
      const normalW = pow(max(dot(centerN, tn), float(0)), 4);
      const geomW = mix(float(1), step(0.5, vp.geom), geometryMask);
      const w = depthW.mul(normalW).mul(geomW);
      sum = sum.add(raw.a.mul(w));
      bent = bent.add(raw.rgb.mul(w));
      wsum = wsum.add(w);
    }
    const denoisedAo = mix(float(1), sum.div(max(wsum, float(0.0001))), geometryMask);
    const bentDir = normalize(bent.div(max(wsum, float(0.0001))).add(vec3(0, 0, 0.0001)));
    // P04a reads `.r` as AO; extra channels expose the bent normal for debug.
    return makeFullscreenMaterial(() => vec4(denoisedAo, bentDir.x, bentDir.y, bentDir.z));
  };

  return {
    id: 'xegtao_baseline',
    passes: XEGTAO_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      // Frame-invariant phase (spatial IGN inside shader handles per-pixel jitter).
      rotation.value = 0;
      radiusScale.value = 0.8 + ctx.config.transport.scale * 0.4;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const mainMaterial = buildMainMaterial();
      const denoiseMaterial = buildDenoiseMaterial();

      session.onDispose(() => {
        mainMaterial.dispose();
        denoiseMaterial.dispose();
      });

      executors.set('P04g_XeGtaoPrefilter', (ctx) => {
        session.clearSignalOverride(XEGTAO_DEPTH_SIGNAL);
        // §10.2 Shared 2-MRT L0 depth read: one `1x sceneDepth` pass populates both
        // Hi-Z Min/Max L0 (#0) and XeGTAO Weighted L0 (#1), stamping the frame so
        // P04b_HiZ skips its duplicate L0 pass.
        session.hizPyramid.buildSharedL0(session.platform.renderer, session.platform.quad);
        session.hizL0BuiltFrame = ctx.frameIndex;
        pyramid.build(
          session.platform.renderer,
          session.platform.quad,
          session.pool.current(XEGTAO_DEPTH_SIGNAL),
          true,
        );
        session.pool.swap(XEGTAO_DEPTH_SIGNAL);
      });

      executors.set('P04h_XeGtaoMain', () => {
        session.clearSignalOverride(XEGTAO_RAW_SIGNAL);
        session.platform.quad.material = mainMaterial;
        session.platform.renderer.setRenderTarget(session.pool.current(XEGTAO_RAW_SIGNAL));
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap(XEGTAO_RAW_SIGNAL);
      });

      executors.set('P04i_XeGtaoDenoise', () => {
        session.clearSignalOverride(XEGTAO_AO_SIGNAL);
        session.platform.quad.material = denoiseMaterial;
        session.platform.renderer.setRenderTarget(session.pool.current(XEGTAO_AO_SIGNAL));
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap(XEGTAO_AO_SIGNAL);
      });

      return executors;
    },
  };
}
