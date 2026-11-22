import {
  Color,
  CustomBlending,
  DoubleSide,
  MeshBasicNodeMaterial,
  OneFactor,
  OneMinusSrcAlphaFactor,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  assignMaterialNodes,
  clamp,
  color,
  dot,
  exp,
  float,
  max,
  normalMap,
  normalView,
  normalize,
  positionView,
  pow,
  step,
  texture,
  uniform,
  uv,
  vec3,
  vec4,
} from '../../platform/three/tsl.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type { PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession, SharedTransparencyContext } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const TRANSPARENCY_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P14_Transparency',
  'P14 TransparentAccum · independent alpha pass',
  'transparency',
  'M3',
  ['GBufferDepth'],
  ['TransparentAccum'],
  'transparency',
);

/**
 * Build a premultiplied-alpha transparency material bound to an explicit
 * `SharedTransparencyContext` (zero module-level mutable globals!).
 */
export function createBoundTransparentMaterial(
  options: Record<string, unknown>,
  ctx: SharedTransparencyContext,
): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial();
  const [fr, fg, fb, fa] = factorRGBA(options['baseColorFactor'], [1, 1, 1, 1]);
  const ef = factorRGBA(options['emissive'], [0, 0, 0, 1]);
  const opacityUniform = uniform((options['opacity'] as number | undefined) ?? 0.55);

  const frag = Fn(() => {
    const mapSample = options['map'] ? texture(options['map'], uv()) : null;
    let base = mapSample
      ? mapSample.rgb
      : color(options['baseColor'] ?? new Color(0.8, 0.8, 0.8));
    if (options['baseColorFactor']) base = base.mul(vec3(fr, fg, fb));

    const emissiveTerm = options['emissiveMap']
      ? texture(options['emissiveMap'], uv()).rgb.mul(vec3(ef[0], ef[1], ef[2]))
      : vec3(ef[0], ef[1], ef[2]);

    const texAlpha = mapSample ? mapSample.a : float(1);
    const rawAlphaTest = options['alphaTest'];
    if (typeof rawAlphaTest === 'number' && rawAlphaTest > 0 && mapSample) {
      texAlpha.mul(fa).lessThanEqual(float(rawAlphaTest)).discard();
    }

    const fragViewZ = max(positionView.z.mul(-1), float(0));
    const opaqueGeom = ctx.sceneDepthTexNode.a;
    const opaqueViewZ = ctx.sceneDepthTexNode.g;
    const occBias = max(float(0.015), opaqueViewZ.mul(0.003));
    const isOccluded = opaqueGeom.greaterThan(0.5).and(fragViewZ.greaterThan(opaqueViewZ.add(occBias)));
    isOccluded.discard();

    const unoccludedMask = float(1).sub(
      step(0.5, opaqueGeom).mul(step(opaqueViewZ.add(occBias), fragViewZ)),
    );
    const effAlpha = clamp(texAlpha.mul(opacityUniform).mul(fa), 0, 1).mul(unoccludedMask);
    effAlpha.lessThanEqual(0.004).discard();

    const viewNormal = options['normalMap']
      ? normalize(normalMap(texture(options['normalMap'], uv()).xyz))
      : normalize(normalView);
    const ndl = max(dot(viewNormal, normalize(ctx.lightDirectionView)), 0);
    const viewDir = normalize(positionView.xyz.mul(-1));
    const fresnel = float(0.04).add(
      float(0.96).mul(pow(clamp(float(1).sub(max(dot(viewNormal, viewDir), 0)), 0, 1), 5)),
    );
    const directTerm = ctx.lightColor.mul(ctx.lightIntensity).mul(ndl).div(Math.PI);
    const lit = base
      .mul(directTerm.add(ctx.ambientColor))
      .add(ctx.lightColor.mul(fresnel.mul(0.18).mul(ctx.lightIntensity).div(Math.PI)))
      .add(emissiveTerm);

    const tau = ctx.fogDensity.mul(fragViewZ);
    const transT = exp(tau.mul(-1));
    const fogS = ctx.fogColor.mul(float(1).sub(transT));
    const premul = lit.mul(effAlpha).mul(transT).add(fogS.mul(effAlpha));
    return vec4(max(premul, vec3(0)), effAlpha);
  })();

  assignMaterialNodes(material, { fragmentNode: frag });
  material.transparent = true;
  material.depthTest = true;
  material.depthWrite = false;
  material.side = options['side'] !== undefined ? (options['side'] as Side) : DoubleSide;
  material.blending = CustomBlending;
  material.blendSrc = OneFactor;
  material.blendDst = OneMinusSrcAlphaFactor;
  material.blendSrcAlpha = OneFactor;
  material.blendDstAlpha = OneMinusSrcAlphaFactor;
  return material;
}

export function createTransparencyFeature(session: RenderSession): RenderFeature {
  const clearZero = new Color(0, 0, 0);

  return {
    id: 'independent_transparency',
    passes: [TRANSPARENCY_PASS_SPEC],
    update(): void {
      session.transparencyContext.sceneDepthTexNode.value = session.sceneDepth.textures[0];
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      executors.set('P14_Transparency', () => {
        session.clearSignalOverride('TransparentAccum');
        const target = session.pool.current('TransparentAccum');
        session.platform.camera.layers.set(1);
        // Also render Layer-2 refractive glass/water in forward_pbr_baseline so
        // switching pipelines never hides refractive surfaces.
        session.platform.camera.layers.enable(2);
        session.platform.renderer.setRenderTarget(target);
        session.platform.renderer.setClearColor(clearZero, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        session.platform.renderer.setRenderTarget(null);
        session.platform.camera.layers.set(0);
        session.pool.swap('TransparentAccum');
      });

      return executors;
    },
  };
}
