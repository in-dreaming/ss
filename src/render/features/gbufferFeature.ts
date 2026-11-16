import {
  Color,
  DoubleSide,
  MeshBasicNodeMaterial,
  Vector2,
  type Material,
  type Side,
} from 'three/webgpu';
import {
  abs,
  assignMaterialNodes,
  clamp,
  color,
  dotMatrixRows,
  encodeNormal,
  float,
  max,
  mix,
  modelViewProjection,
  mrt,
  normalMap,
  normalView,
   positionView,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type {
  AdaptedMeshMaterials,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession, SharedTransparencyContext } from '../session/RenderSession.js';
import { createBoundTransparentMaterial } from './transparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const MOTION_UV_RANGE = 0.02;

export const GBUFFER_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec('P02_GBuffer', 'P02 GBuffer · unlit 4-MRT + motion', 'gbuffer', 'M0', [], ['GBufferDepth'], 'gbuffer'),
  makePassSpec(
    'P03_Velocity',
    'P03 VelocityBuffer · camera reprojection + object motion',
    'velocity',
    'M1',
    ['GBufferDepth'],
    ['VelocityBuffer'],
    'velocity',
  ),
];

export interface GBufferMaterialBuildResult {
  readonly main: MeshBasicNodeMaterial;
  readonly shadow: MeshBasicNodeMaterial | undefined;
  readonly depth: MeshBasicNodeMaterial | undefined;
  readonly motionUniform: TslUniform<Vector2>;
}

/**
 * Unlit four-MRT GBuffer material bound to an explicit `depthScaleUniform`
 * (no module-level mutable `DEPTH_SCALE` singleton!).
 */
export function buildGBufferMaterialSet(
  options: Record<string, unknown>,
  depthScaleUniform: TslUniform<number>,
): GBufferMaterialBuildResult {
  const material = new MeshBasicNodeMaterial();
  const mapNode = options['map'] ? texture(options['map'], uv()) : null;
  let base = mapNode
    ? mapNode.rgb
    : color(options['baseColor'] ?? new Color(0.8, 0.8, 0.8));
  const [fr, fg, fb, fa] = factorRGBA(options['baseColorFactor'], [1, 1, 1, 1]);
  if (options['baseColorFactor']) base = base.mul(vec3(fr, fg, fb));

  const mr = options['metallicRoughnessMap'] ? texture(options['metallicRoughnessMap'], uv()) : null;
  const roughness = mr ? mr.g : uniform((options['roughness'] as number | undefined) ?? 0.8);
  const metallic = mr ? mr.b : uniform((options['metalness'] ?? options['metallic'] ?? 0) as number);

  const emissiveFactor = factorRGBA(options['emissive'], [0, 0, 0, 1]);
  const emissive = options['emissiveMap']
    ? texture(options['emissiveMap'], uv()).rgb.mul(vec3(emissiveFactor[0], emissiveFactor[1], emissiveFactor[2]))
    : uniform(options['emissive'] ?? new Color(0, 0, 0));

  const initialMotion = options['motion'] instanceof Vector2 ? options['motion'] : new Vector2(0, 0);
  const motion = uniform(initialMotion);
  const flags = uniform((options['flags'] as number | undefined) ?? 0);
  /**
   * §1.7 FLAG_EMISSIVE_PROXY_COUPLED uses the otherwise-free G3.a channel
   * (it was a constant 1). 0.5 marks a mesh whose emission is carried by an
   * analytic proxy light; P06_Source masks it out to prevent double billing.
   * G3.b stays untouched because P15 reads it as the dynamic-motion mask.
   */
  const proxyCoupled = uniform(options['emissiveProxyCoupled'] === true ? 0.5 : 0);
  const g3Validity = float(1).sub(proxyCoupled);
  const motionEncoded = motion.mul(0.5 / MOTION_UV_RANGE).add(0.5);
  const viewNormal = options['normalMap']
    ? normalMap(texture(options['normalMap'], uv()).xyz)
    : normalView;

  const linearDepth = max(
    clamp(positionView.z.mul(-1).div(depthScaleUniform), 0, 1),
    float(1 / 255),
  );

  assignMaterialNodes(material, {
    mrtNode: mrt({
      output: vec4(base, linearDepth),
      g1: vec4(encodeNormal(viewNormal), roughness),
      g2: vec4(emissive, metallic),
      g3: vec4(motionEncoded, flags, g3Validity),
    }),
  });

  if (options['side'] !== undefined) {
    material.side = options['side'] as Side;
  }

  let shadowMat: MeshBasicNodeMaterial | undefined;
  let depthMat: MeshBasicNodeMaterial | undefined;

  const rawAlphaTest = options['alphaTest'];
  const cutoff = typeof rawAlphaTest === 'number' && rawAlphaTest > 0
    ? rawAlphaTest
    : (options['implicitAlphaMask'] && mapNode ? 0.5 : 0);

  if (cutoff > 0 && mapNode) {
    const maskAlpha = texture(options['map'], uv()).a.mul(fa);
    assignMaterialNodes(material, { colorNode: vec4(base, maskAlpha) });
    material.alphaTest = cutoff;

    shadowMat = new MeshBasicNodeMaterial();
    shadowMat.side = options['side'] !== undefined ? (options['side'] as Side) : DoubleSide;
    assignMaterialNodes(shadowMat, {
      colorNode: vec4(clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1)),
      opacityNode: texture(options['map'], uv()).a.mul(fa),
    });
    shadowMat.alphaTest = cutoff;

    depthMat = new MeshBasicNodeMaterial();
    depthMat.side = material.side;
    assignMaterialNodes(depthMat, {
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(depthScaleUniform), 0, 1),
        positionView.z.mul(-1),
        0,
        1,
      ),
      opacityNode: texture(options['map'], uv()).a.mul(fa),
    });
    depthMat.alphaTest = cutoff;
  } else if (options['side'] !== undefined) {
    depthMat = new MeshBasicNodeMaterial();
    depthMat.side = options['side'] as Side;
    assignMaterialNodes(depthMat, {
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(depthScaleUniform), 0, 1),
        positionView.z.mul(-1),
        0,
        1,
      ),
    });
  }

  material.depthWrite = true;
  // Also populate userData for backwards compatibility with any external script inspecting it.
  if (shadowMat) material.userData['shadowMaterial'] = shadowMat;
  if (depthMat) material.userData['depthMaterial'] = depthMat;
  material.userData['motionUniform'] = motion;
  // §1.7: runtime-switchable FLAG_EMISSIVE_PROXY_COUPLED. 0.5 masks G2
  // emission in P06_Source; 0 leaves the raw emissive injection path intact.
  // Exposed as a uniform (not a literal) so the GPU harness can A/B it on the
  // SAME frame without rebuilding any material or pipeline.
  material.userData['enjinProxyCoupled'] = proxyCoupled;
  material.userData['enjinProxyCoupledDefault'] =
    options['emissiveProxyCoupled'] === true ? 0.5 : 0;

  return { main: material, shadow: shadowMat, depth: depthMat, motionUniform: motion };
}

/**
 * Deferred 4-MRT material adapter implementing `PipelineMaterialAdapter<PbrSurfaceDesc>`.
 */
export function createDeferredMaterialAdapter(
  depthScaleUniform: TslUniform<number>,
  transparencyContext: SharedTransparencyContext,
): PipelineMaterialAdapter<PbrSurfaceDesc> {
  return {
    id: 'deferred_4mrt_adapter',
    adaptSurface(desc: PbrSurfaceDesc): AdaptedMeshMaterials {
      if (desc.transparent) {
        const transMat = createBoundTransparentMaterial(
          {
            map: desc.map,
            normalMap: desc.normalMap,
            emissiveMap: desc.emissiveMap,
            baseColor: new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]),
            baseColorFactor: desc.baseColorFactor,
            emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
            opacity: desc.opacity,
            alphaTest: desc.alphaTest,
            side: desc.side,
          },
          transparencyContext,
        );
        return {
          main: transMat,
          dispose() {
            transMat.dispose();
          },
        };
      }

      const built = buildGBufferMaterialSet(
        {
          map: desc.map,
          normalMap: desc.normalMap,
          metallicRoughnessMap: desc.metallicRoughnessMap,
          emissiveMap: desc.emissiveMap,
          baseColor: new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]),
          baseColorFactor: desc.baseColorFactor,
          roughness: desc.roughness,
          metallic: desc.metallic,
          emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
          alphaTest: desc.alphaTest,
          implicitAlphaMask: desc.implicitAlphaMask,
          side: desc.side,
          flags: desc.flags,
          emissiveProxyCoupled: desc.emissiveProxyCoupled === true,
        },
        depthScaleUniform,
      );

      return {
        main: built.main,
        shadow: built.shadow,
        depth: built.depth,
        motionUniform: built.motionUniform,
        dispose() {
          built.shadow?.dispose();
          built.depth?.dispose();
          built.main.dispose();
        },
      };
    },
  };
}

export function createGBufferFeature(session: RenderSession): RenderFeature {
  const clearBlack = new Color(0, 0, 0);

  return {
    id: 'gbuffer_velocity',
    passes: GBUFFER_PASS_SPECS,
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();

      executors.set('P02_GBuffer', () => {
        session.clearSignalOverride('GBufferDepth');
        session.platform.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(session.gbuffer);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);

        // Render 1x fp16 linear sceneDepth using pre-classified flat opaque queue (0 scene.traverse!).
        const opaque = session.platform.queues.opaque;
        for (const item of opaque) {
          item.mesh.material = (item.adapted.depth ?? session.defaultDepthMaterial) as Material;
        }
        session.platform.renderer.setRenderTarget(session.sceneDepth);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        session.platform.renderer.setRenderTarget(null);
        for (const item of opaque) {
          item.mesh.material = item.adapted.main as Material;
        }
      });

      executors.set(
        'P03_Velocity',
        session.writeSignalPass('VelocityBuffer', () => {
          const { z, position } = session.viewPosition();
          const clip = dotMatrixRows(session.frameUniforms.prevRows, position);
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const prevNdc = clip.xyz.div(safeW);
          const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
          const cameraMotion = uv().sub(prevUV);
          const g3 = session.gbufferSample(3);
          const objectMotion = g3.rg.sub(0.5).mul(2 * MOTION_UV_RANGE);
          const valid = step(0, clip.w).mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
            .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
          const dynamicMask = float(1).sub(clamp(g3.b, 0, 1));
          const cameraVelocity = session.frameUniforms.cameraMotionUV
            .div(max(z, 0.5))
            .mul(0.5)
            .mul(dynamicMask);
          return vec4(
            cameraMotion.mul(valid).add(objectMotion).add(cameraVelocity).mul(geometryMask),
            0,
            1,
          );
        }),
      );

      return executors;
    },
  };
}
