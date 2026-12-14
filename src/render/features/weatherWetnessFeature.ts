/**
 * §12.3 — Screen-Space Weather Feature (`P03b_Wetness`).
 *
 * Placed strictly AFTER `P03_Decal` and BEFORE `P04f_SharedVisibility` /
 * `P05a_DirectDiffuse`, using the EXACT SAME ping-pong GBuffer snapshot
 * contract as `P03_Decal` (zero read-write aliasing UB):
 *   1. Dirty-cached top-down `RainDepthMap` capture (keeps eaves/overhangs dry).
 *   2. Blit `G0..G3` -> `snapshot`.
 *   3. Apply physical porous wetness darkening, roughness drop, puddle normal
 *      flattening & animated concentric raindrop ripples back into `session.gbuffer`
 *      (`G0` albedo + `G1` re-encoded Oct normal & roughness; `G2`/`G3` verbatim).
 *   4. Emit `weather:WetnessMask` (`RGBA16F`: `.r=wetness, .g=puddle, .b=exposed, .a=ripple`).
 *
 * Pruned at ZERO GPU cost when `config.weather.enabled === false`.
 */
import { MeshBasicNodeMaterial, NoBlending, type RenderTarget } from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
  clamp,
  float,
  makeFullscreenMaterial,
  mix,
  mrt,
  step,
  struct,
  texture,
  uv,
  vec4,
  type TslNode,
} from '../../platform/three/tsl.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { makeGBufferRenderTarget } from '../../platform/three/createPlatform.js';
import type { RenderSession } from '../session/RenderSession.js';
import { octDecode, octEncode } from '../materials/octNormal.js';
import { WEATHER_WETNESS_SIGNAL } from '../materials/weatherWetness.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const WEATHER_LOCAL_SIGNALS: readonly LocalSignal[] = [WEATHER_WETNESS_SIGNAL];

export const WEATHER_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P03b_Wetness',
    'P03b Screen-Space Weather · ping-pong GBuffer wetness, puddles, rain-occlusion & ripples',
    'decal',
    'M5',
    ['GBufferDepth'],
    [WEATHER_WETNESS_SIGNAL],
    'weather',
    {
      optionalReads: [DECAL_REACTIVE_SIGNAL],
      requiresFeatures: ['screen_space_weather'],
      condition: { kind: 'flag', path: 'weather.enabled', equals: true },
    },
  ),
];

export function createWeatherWetnessFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(WEATHER_WETNESS_SIGNAL, 'render', { hdr: true });

  const snapshot: RenderTarget = makeGBufferRenderTarget(
    session.platform.width,
    session.platform.height,
    false,
  );
  session.onResize((w, h) => snapshot.setSize(w, h));
  session.onDispose(() => snapshot.dispose());

  return {
    id: 'screen_space_weather',
    passes: WEATHER_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const w = ctx.config.weather;
      const wu = session.weather.uniforms;
      wu.enabled.value = w.enabled ? 1 : 0;
      wu.wetness.value = w.wetness;
      wu.puddleStrength.value = w.puddleStrength;
      wu.rippleIntensity.value = w.rippleIntensity;
      wu.rainOcclusionOn.value = w.rainOcclusion ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const env = session.envState;

      // 1) Blit G0..G3 from session.gbuffer -> ping-pong snapshot
      const copyMat = new MeshBasicNodeMaterial();
      copyMat.depthTest = false;
      copyMat.depthWrite = false;
      copyMat.blending = NoBlending;
      assignMaterialNodes(copyMat, {
        mrtNode: mrt({
          output: texture(session.gbuffer.textures[0]!, uv()),
          g1: texture(session.gbuffer.textures[1]!, uv()),
          g2: texture(session.gbuffer.textures[2]!, uv()),
          g3: texture(session.gbuffer.textures[3]!, uv()),
        }),
      });

      // 2) Single-evaluation fused GBuffer wetness writer reading snapshot + sceneDepth
      const WetGbufStruct = struct(
        { g0: 'vec4', g1: 'vec4', g2: 'vec4', g3: 'vec4' },
        'WeatherGbufMrt',
      );
      const applyMat = new MeshBasicNodeMaterial();
      applyMat.depthTest = false;
      applyMat.depthWrite = false;
      applyMat.blending = NoBlending;
      {
        const wetMrt = Fn(() => {
          const snap0 = texture(snapshot.textures[0]!, uv());
          const snap1 = texture(snapshot.textures[1]!, uv());
          const snap2 = texture(snapshot.textures[2]!, uv());
          const snap3 = texture(snapshot.textures[3]!, uv());
          const vp = session.viewPosition();
          const worldPos = env.viewToWorldPos(vp.position.xyz);
          const worldN = env.viewToWorldDir(octDecode(snap1.rg));
          const materialAO = clamp(abs(snap2.a), float(0), float(1));

          const res = session.weather.evaluateWeatherTsl(
            snap0.rgb,
            snap0.a,
            snap1.b,
            materialAO,
            worldPos,
            worldN,
            snap1.a,
          );
          const hasWet = step(float(0.002), res.maskVec4.r).mul(vp.geom);
          const outViewN = env.worldToViewDir(res.outWorldNormal);
          const outG0 = mix(snap0, vec4(res.outAlbedo, snap0.a), hasWet);
          const outG1 = mix(snap1, vec4(octEncode(outViewN), res.outRoughness, snap1.a), hasWet);
          return WetGbufStruct(outG0, outG1, snap2, snap3);
        })().toVar('weatherGbufRes');
        assignMaterialNodes(applyMat, {
          mrtNode: mrt({
            output: wetMrt.get('g0'),
            g1: wetMrt.get('g1'),
            g2: wetMrt.get('g2'),
            g3: wetMrt.get('g3'),
          }),
        });
      }

      // 3) Emit `weather:WetnessMask` diagnostic/downstream signal (`wet, puddle, exposed, ripple`)
      const maskMat = makeFullscreenMaterial(() => Fn(() => {
        const snap0 = texture(snapshot.textures[0]!, uv());
        const snap1 = texture(snapshot.textures[1]!, uv());
        const snap2 = texture(snapshot.textures[2]!, uv());
        const vp = session.viewPosition();
        const worldPos = env.viewToWorldPos(vp.position.xyz);
        const worldN = env.viewToWorldDir(octDecode(snap1.rg));
        const materialAO = clamp(abs(snap2.a), float(0), float(1));
        const res = session.weather.evaluateWeatherTsl(
          snap0.rgb,
          snap0.a,
          snap1.b,
          materialAO,
          worldPos,
          worldN,
          snap1.a,
        );
        return res.maskVec4.mul(vp.geom);
      })());

      session.onDispose(() => {
        copyMat.dispose();
        applyMat.dispose();
        maskMat.dispose();
      });

      executors.set('P03b_Wetness', () => {
        if (session.weather.uniforms.wetness.value <= 0.001) {
          session.bindZeroFallback(WEATHER_WETNESS_SIGNAL);
          return;
        }
        session.clearSignalOverride(WEATHER_WETNESS_SIGNAL);
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        // 1. Update dirty-cached top-down RainDepthMap
        session.weather.captureRainOcclusionIfNeeded();

        // 2-4. Preserve hardware `session.gbuffer.depthTexture` (identical contract to P03_Decal)
        // while modifying GBuffer G0/G1 in-place via snapshot ping-pong.
        const prevAutoClear = renderer.autoClear;
        renderer.autoClear = false;
        try {
          // 2. Snapshot G0..G3 -> ping-pong RT
          quad.material = copyMat;
          renderer.setRenderTarget(snapshot);
          quad.render(renderer);

          // 3. Write wet/puddle/rippled G0 + G1 back into session.gbuffer
          quad.material = applyMat;
          renderer.setRenderTarget(session.gbuffer);
          quad.render(renderer);

          // 4. Emit weather:WetnessMask
          quad.material = maskMat;
          renderer.setRenderTarget(session.pool.current(WEATHER_WETNESS_SIGNAL));
          quad.render(renderer);
        } finally {
          renderer.setRenderTarget(null);
          renderer.autoClear = prevAutoClear;
        }
      });

      return executors;
    },
  };
}
