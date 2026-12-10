/**
 * §2.1 / §2.6 — Shared visibility RenderFeature.
 *
 * `P04f_SharedVisibility` is ONE compute dispatch producing the `u32` bitmask
 * + AO/bent/confidence field. `P04j_DepthPeel` renders the true second depth
 * layer (`viewZ > primaryViewZ + bias`) with per-surface material identity,
 * alpha-cutout preservation, matched view-space normals AND matched direct +
 * emissive surface radiance into a 2-attachment HDR MRT (`gi:DeepLayer`).
 */
import {
  Color,
  FrontSide,
  MeshBasicNodeMaterial,
  NoBlending,
  Vector3,
  type Material,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  If,
  assignMaterialNodes,
  color,
  dot,
  encodeNormal,
  float,
  makeFullscreenMaterial,
  max,
  mrt,
  normalMap,
  normalView,
  normalize,
  positionView,
  screenUV,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec3,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { MeshRenderItem } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  DEEP_LAYER_SIGNAL,
  SHARED_VISIBILITY_SIGNAL,
} from '../transport/sharedVisibility.js';
import { guardBandScale } from '../transport/incrementalInputs.js';
import { WEATHER_WETNESS_SIGNAL } from '../materials/weatherWetness.js';
import { VRRT_TILE_CLASS_SIGNAL } from './vrrtFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const SHARED_VISIBILITY_LOCAL_SIGNALS: readonly LocalSignal[] = [
  SHARED_VISIBILITY_SIGNAL,
  DEEP_LAYER_SIGNAL,
];

/** Shared trace is needed by any non-'none' AO or transport backend. */
const SHARED_VISIBILITY_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'lighting.aoBackend', equals: 'shared_ssilvb' },
    { kind: 'flag', path: 'lighting.aoBackend', equals: 'xegtao' },
    { kind: 'flag', path: 'transport.backend', equals: 'ssilvb' },
    { kind: 'flag', path: 'transport.backend', equals: 'radiance_cascades' },
  ],
};

/** Expanded-input modes only (strict_screen is rejected by the validator). */
const EXPANDED_INPUT_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'inputMode', equals: 'screen_projection' },
    { kind: 'flag', path: 'inputMode', equals: 'presentation' },
    { kind: 'flag', path: 'inputMode', equals: 'reference' },
  ],
};

export const SHARED_VISIBILITY_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04f_SharedVisibility',
    'P04f SharedVisibility · one u32 SSILVB horizon-slice bitmask compute trace',
    'hierarchy',
    'M2',
    ['GBufferDepth'],
    [SHARED_VISIBILITY_SIGNAL],
    'shared_visibility',
    {
      usage: 'storage',
      extent: 'half',
      optionalReads: [DEEP_LAYER_SIGNAL, VRRT_TILE_CLASS_SIGNAL, WEATHER_WETNESS_SIGNAL],
      condition: SHARED_VISIBILITY_CONDITION,
    },
  ),
  makePassSpec(
    'P04j_DepthPeel',
    'P04j DepthPeel · second depth layer (z > z_primary + bias) with matched normal + radiance MRT',
    'hierarchy',
    'M5',
    ['GBufferDepth'],
    [DEEP_LAYER_SIGNAL],
    'depth_peel',
    {
      condition: {
        kind: 'allOf',
        conditions: [
          { kind: 'flag', path: 'transport.deepLayer', equals: true },
          EXPANDED_INPUT_CONDITION,
        ],
      },
    },
  ),
];

export function createSharedVisibilityFeature(
  session: RenderSession,
): RenderFeature {
  const clearBlack = new Color(0, 0, 0);
  const field = session.sharedVisibility;
  const sceneDepthTex = session.sceneDepth.textures[0]!;

  // Shared lighting uniforms mirrored from `directLightingFeature` so the
  // peeled second layer carries physically matched diffuse + emissive radiance.
  const peelLightDirView: TslUniform<Vector3> =
    (session.allUniforms['lightDirectionView'] as TslUniform<Vector3> | undefined)
    ?? uniform(new Vector3(0.4, 0.8, 0.3).normalize());
  const peelLightColor: TslUniform<Color> =
    (session.allUniforms['lightColor'] as TslUniform<Color> | undefined)
    ?? uniform(new Color(1, 0.96, 0.9));
  const peelLightIntensity: TslUniform<number> =
    (session.allUniforms['lightIntensity'] as TslUniform<number> | undefined)
    ?? uniform(2.0);
  const peelAmbient = uniform(0.08);

  const peelCache = new WeakMap<MeshRenderItem['adapted'], MeshBasicNodeMaterial>();
  const allocatedPeelMaterials: MeshBasicNodeMaterial[] = [];

  const getPeelMaterial = (item: MeshRenderItem): MeshBasicNodeMaterial => {
    const cached = peelCache.get(item.adapted);
    if (cached) return cached;

    const desc = item.desc;
    const mat = new MeshBasicNodeMaterial();
    // Front-facing surfaces behind foreground occluders (preserving authored
    // DoubleSide / BackSide overrides), avoiding outer back-shells of solid walls.
    mat.side = (desc.side ?? FrontSide) as Side;
    mat.blending = NoBlending;
    mat.depthTest = true;
    mat.depthWrite = true;

    const mapNode = desc.map ? texture(desc.map, uv()) : null;
    let base = mapNode
      ? mapNode.rgb
      : color(new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]));
    const [fr, fg, fb, fa] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
    if (desc.baseColorFactor) base = base.mul(vec3(fr, fg, fb));

    const mr = desc.metallicRoughnessMap ? texture(desc.metallicRoughnessMap, uv()) : null;
    const metallic = mr ? mr.b : float(desc.metallic);

    const emissiveColor = new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]);
    const emissive = desc.emissiveMap
      ? texture(desc.emissiveMap, uv()).rgb.mul(color(emissiveColor))
      : color(emissiveColor);
    const proxyNode = (item.adapted.main as unknown as { userData?: Record<string, unknown> })
      ?.userData?.['enjinProxyCoupled'] as TslUniform<number> | undefined;
    const proxyMask = proxyNode ? float(1).sub(step(0.25, proxyNode)) : float(1);

    const cutoff = desc.alphaTest > 0
      ? desc.alphaTest
      : (desc.implicitAlphaMask && mapNode ? 0.5 : 0);

    const viewN = normalize(
      desc.normalMap ? normalMap(texture(desc.normalMap, uv()).xyz) : normalView,
    );

    const peelNode = Fn(() => {
      const primarySd = textureLevel(sceneDepthTex, screenUV, 0);
      const myZ = positionView.z.mul(-1);
      const minPeelZ = primarySd.g.add(max(float(0.04), primarySd.g.mul(0.015)));
      // True second-layer depth peel: reject sky and the already-captured primary surface.
      If(primarySd.a.lessThan(0.5).or(myZ.lessThanEqual(minPeelZ)), () => {
        float(0).discard();
      });
      if (cutoff > 0 && mapNode) {
        const alpha = texture(desc.map, uv()).a.mul(fa);
        If(alpha.lessThan(cutoff), () => {
          float(0).discard();
        });
      }
      return vec4(encodeNormal(viewN), myZ);
    })();

    const ndotl = max(dot(viewN, normalize(peelLightDirView)), float(0));
    const diffuseKd = base.mul(float(1).sub(metallic)).div(Math.PI);
    const directSun = diffuseKd.mul(peelLightColor).mul(peelLightIntensity).mul(ndotl);
    const bounceFill = base.mul(float(1).sub(metallic)).mul(peelAmbient);
    const deepRadNode = vec4(
      max(directSun.add(bounceFill).add(emissive.mul(proxyMask)), vec3(0)),
      float(1),
    );

    assignMaterialNodes(mat, {
      mrtNode: mrt({
        output: peelNode,
        deepRad: deepRadNode,
      }),
    });

    peelCache.set(item.adapted, mat);
    allocatedPeelMaterials.push(mat);
    return mat;
  };

  /** Clear both MRT attachments when the pass is pruned/disabled. */
  const clearMaterial = makeFullscreenMaterial(() => vec4(0, 0, 0, 0));
  assignMaterialNodes(clearMaterial, {
    mrtNode: mrt({
      output: vec4(float(0), float(0), float(0), float(0)),
      deepRad: vec4(float(0), float(0), float(0), float(0)),
    }),
  });

  session.onDispose(() => {
    for (const mat of allocatedPeelMaterials) mat.dispose();
    allocatedPeelMaterials.length = 0;
    clearMaterial.dispose();
  });

  return {
    id: 'shared_visibility',
    passes: SHARED_VISIBILITY_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const cfg = ctx.config;
      const strict = cfg.inputMode === 'strict_screen';
      const u = field.uniforms;
      u.strictOn.value = strict ? 1 : 0;
      u.deepLayerOn.value = cfg.transport.deepLayer && !strict ? 1 : 0;
      u.guardScale.value.set(
        ...guardBandScale(
          session.platform.width,
          session.platform.height,
          strict ? 0 : cfg.transport.guardBandPixels,
        ),
      );
      u.rotation.value = session.oracleRotationOffset;
      u.radialOffset.value = session.oracleRadialOffset;
      u.radiusScale.value = 0.75 + cfg.transport.scale * 0.5;
      u.enabled.value = cfg.transport.backend === 'none' && cfg.lighting.aoBackend === 'none' ? 0 : 1;
      // T14 invariance: P04f_SharedVisibility never consumes post:ImportanceFeedback
      // (downstream P15_TemporalOutput consumes post:ImportanceFeedback after P06_Source).
      u.impHistoryValid.value = 0;
      peelAmbient.value = peelLightIntensity.value > 0.01 ? 0.06 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      executors.set('P04f_SharedVisibility', () => {
        field.run();
      });

      executors.set('P04j_DepthPeel', (ctx) => {
        session.clearSignalOverride(DEEP_LAYER_SIGNAL);
        const renderer = session.platform.renderer;
        const target = session.pool.current(DEEP_LAYER_SIGNAL);
        if (!ctx.config.transport.deepLayer || ctx.config.inputMode === 'strict_screen') {
          session.platform.quad.material = clearMaterial;
          renderer.setRenderTarget(target);
          session.platform.quad.render(renderer);
          renderer.setRenderTarget(null);
          return;
        }
        const opaque = session.platform.queues.opaque;
        const transparent = session.platform.queues.transparent;
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? 6 : 3; // GreaterEqualDepth : LessEqualDepth
        const rendererApi = renderer as unknown as { setClearDepth?: (d: number) => void };
        const original = opaque.map((item) => item.mesh.material);
        for (const item of opaque) {
          const pm = getPeelMaterial(item) as unknown as Material;
          if (pm.depthFunc !== depthFunc) pm.depthFunc = depthFunc;
          item.mesh.material = pm;
        }
        for (const item of transparent) item.mesh.visible = false;
        renderer.setRenderTarget(target);
        renderer.setClearColor(clearBlack, 0);
        rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
        renderer.clear();
        renderer.render(session.platform.scene, session.platform.camera);
        rendererApi.setClearDepth?.(1);
        renderer.setRenderTarget(null);
        session.pool.swap(DEEP_LAYER_SIGNAL);
        for (let i = 0; i < opaque.length; i += 1) {
          opaque[i]!.mesh.material = original[i]!;
        }
        for (const item of transparent) item.mesh.visible = true;
      });

      return executors;
    },
  };
}
