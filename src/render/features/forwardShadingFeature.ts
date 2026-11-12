import {
  Color,
  DoubleSide,
  MeshBasicNodeMaterial,
  type Material,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
  clamp,
  color,
  dot,
  dotMatrixRows,
  float,
  max,
  mix,
  modelViewProjection,
  normalMap,
  normalView,
  normalize,
  positionView,
  pow,
  reflect,
  sqrt,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type {
  AdaptedMeshMaterials,
  LocalSignal,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { DirectLightingFeature } from './directLightingFeature.js';
import type { ShadowFeature } from './shadowFeature.js';
import { createBoundTransparentMaterial } from './transparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const FORWARD_OPAQUE_SIGNAL: LocalSignal = 'fwd:OpaqueHDR';

export const FORWARD_SHADING_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'F01_DepthPrepass',
    'F01 DepthPrepass · 1x fp16 linear view depth (no 4-MRT)',
    'prepass',
    'M1',
    [],
    ['GBufferDepth'],
    'gbuffer',
  ),
  makePassSpec(
    'P03_Velocity',
    'P03 VelocityBuffer · camera reprojection from prepass depth',
    'velocity',
    'M1',
    ['GBufferDepth'],
    ['VelocityBuffer'],
    'velocity',
  ),
  makePassSpec(
    'F02_ForwardOpaque',
    'F02 ForwardOpaque · direct PBR + PCF shadow + IBL (no GBuffer)',
    'forward',
    'M1',
    ['GBufferDepth'],
    [FORWARD_OPAQUE_SIGNAL],
    'direct',
    { optionalReads: ['ShadowDepth'] },
  ),
  makePassSpec(
    'F03_FoggedPassthrough',
    'F03 FoggedPassthrough · route OpaqueFogHDR to FoggedHDR',
    'fsss',
    'M3',
    ['OpaqueFogHDR'],
    ['FoggedHDR'],
    'fog',
  ),
];

/**
 * Forward single-target PBR material adapter (`PipelineMaterialAdapter<PbrSurfaceDesc>`).
 * Proves that scenes loaded via `SceneLoader` can switch cleanly between 4-MRT
 * Deferred GBuffer materials and single-attachment Forward lit materials.
 */
export function createForwardMaterialAdapter(
  session: RenderSession,
  shadowFeature: ShadowFeature,
  directFeature: DirectLightingFeature,
): PipelineMaterialAdapter<PbrSurfaceDesc> {
  const f = session.frameUniforms;
  const env = session.envState;
  const su = shadowFeature.uniforms;
  const lu = directFeature.uniforms;

  return {
    id: 'forward_pbr_adapter',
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
          session.transparencyContext,
        );
        return {
          main: transMat,
          dispose() {
            transMat.dispose();
          },
        };
      }

      const material = new MeshBasicNodeMaterial();
      if (desc.side !== undefined) material.side = desc.side as Side;
      material.depthWrite = true;
      material.depthTest = true;

      const [fr, fg, fb, fa] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
      const cutoff = desc.alphaTest > 0
        ? desc.alphaTest
        : (desc.implicitAlphaMask && desc.map ? 0.5 : 0);

      const frag = Fn(() => {
        const mapNode = desc.map ? texture(desc.map, uv()) : null;
        let albedo = mapNode
          ? mapNode.rgb
          : color(new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]));
        if (desc.baseColorFactor) albedo = albedo.mul(vec3(fr, fg, fb));

        if (cutoff > 0 && mapNode) {
          mapNode.a.mul(fa).lessThanEqual(float(cutoff)).discard();
        }

        const mr = desc.metallicRoughnessMap ? texture(desc.metallicRoughnessMap, uv()) : null;
        const roughness = mr ? mr.g : uniform(desc.roughness);
        const metallic = mr ? mr.b : uniform(desc.metallic);

        const emissiveBase = vec3(desc.emissive[0], desc.emissive[1], desc.emissive[2]);
        const emission = desc.emissiveMap
          ? texture(desc.emissiveMap, uv()).rgb.mul(emissiveBase)
          : emissiveBase;

        const nView = desc.normalMap
          ? normalize(normalMap(texture(desc.normalMap, uv()).xyz))
          : normalize(normalView);
        const lView = normalize(lu.lightDirectionView);
        const vDir = normalize(positionView.xyz.mul(-1));
        const hDir = normalize(lView.add(vDir));

        const ndl = max(dot(nView, lView), 0);
        const sinTheta = sqrt(max(float(1).sub(ndl.mul(ndl)), float(0)));

        // Direct shadow 3x3 PCF in forward view space.
        const biasedPos = vec4(
          positionView.xyz.add(nView.mul(su.shadowNormalBias.mul(float(0.35).add(sinTheta.mul(0.65))))),
          1,
        );
        const clip = dotMatrixRows(f.lightRows, biasedPos);
        const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
        const ndc = clip.xyz.div(safeW);
        const sUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5)));
        const inside = step(0, sUV.x).mul(step(sUV.x, 1))
          .mul(step(0, sUV.y)).mul(step(sUV.y, 1))
          .mul(step(0, ndc.z)).mul(step(ndc.z, 1));
        const receiver = ndc.z.sub(su.shadowBias.mul(float(1).add(sinTheta.mul(1.5))));
        let litTap = float(0);
        const offsets = [
          [-1, -1], [0, -1], [1, -1],
          [-1, 0], [0, 0], [1, 0],
          [-1, 1], [0, 1], [1, 1],
        ] as const;
        for (const [ox, oy] of offsets) {
          const outer = (ox === 0 && oy === 0) ? 0 : 1;
          const weight = mix(float(1 - outer), float(1), su.shadowPcf);
          const d = session.sampleSignal(
            'ShadowDepth',
            sUV.add(vec2(ox, oy).mul(su.shadowTexel).mul(su.shadowFilterRadius)),
          ).r;
          litTap = litTap.add(step(receiver, d).mul(weight));
        }
        const shadowVis = mix(
          float(1),
          mix(float(1), clamp(litTap.div(mix(float(1), float(9), su.shadowPcf)), 0, 1), inside),
          su.shadowOn,
        );

        const diffuse = albedo.mul(lu.lightColor).mul(lu.lightIntensity).mul(ndl)
          .mul(float(1).sub(metallic)).div(Math.PI).mul(shadowVis);
        const specPower = pow(float(2).div(max(roughness.mul(roughness), 0.02)), 2);
        const spec = pow(max(dot(nView, hDir), 0), specPower).mul(mix(0.04, 1, metallic));
        const directSpec = lu.lightColor.mul(spec).mul(lu.lightIntensity).div(Math.PI).mul(shadowVis);

        // Optional presentation IBL in world space.
        const envAllowed = float(1).sub(f.strictMiss);
        const nWorld = env.viewToWorldDir(nView);
        const rWorld = env.viewToWorldDir(reflect(vDir.mul(-1), nView));
        const envDiffRaw = max(
          session.createDynamicEnvTextureNode(env.equirectUV(nWorld)).rgb.mul(env.envIntensity),
          vec3(0),
        );
        const envReflRaw = max(
          session.createDynamicEnvTextureNode(env.equirectUV(rWorld)).rgb.mul(env.envIntensity),
          vec3(0),
        );
        const envDiffAvg = envDiffRaw.div(vec3(1).add(envDiffRaw.div(4)));
        const envReflAvg = envReflRaw.div(vec3(1).add(envReflRaw.div(6)));
        const envDiffuse = envDiffAvg.mul(albedo).mul(float(1).sub(metallic))
          .mul(env.envDiffuseOn).mul(envAllowed);
        const envSpec = mix(envReflAvg, envDiffAvg, clamp(roughness.mul(roughness), 0, 1))
          .mul(mix(0.04, 1, metallic)).mul(float(1).sub(roughness.mul(0.7)))
          .mul(env.envSpecularOn).mul(envAllowed);

        return vec4(max(diffuse.add(directSpec).add(envDiffuse).add(envSpec).add(emission), vec3(0)), 1);
      })();

      assignMaterialNodes(material, { fragmentNode: frag });

      let shadowMat: MeshBasicNodeMaterial | undefined;
      let depthMat: MeshBasicNodeMaterial | undefined;
      if (cutoff > 0 && desc.map) {
        shadowMat = new MeshBasicNodeMaterial();
        shadowMat.side = desc.side !== undefined ? (desc.side as Side) : DoubleSide;
        assignMaterialNodes(shadowMat, {
          colorNode: vec4(clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1)),
          opacityNode: texture(desc.map, uv()).a.mul(fa),
        });
        shadowMat.alphaTest = cutoff;

        depthMat = new MeshBasicNodeMaterial();
        depthMat.side = material.side;
        assignMaterialNodes(depthMat, {
          colorNode: vec4(
            clamp(positionView.z.mul(-1).div(f.depthScale), 0, 1),
            positionView.z.mul(-1),
            0,
            1,
          ),
          opacityNode: texture(desc.map, uv()).a.mul(fa),
        });
        depthMat.alphaTest = cutoff;
      } else if (desc.side !== undefined) {
        depthMat = new MeshBasicNodeMaterial();
        depthMat.side = desc.side as Side;
        assignMaterialNodes(depthMat, {
          colorNode: vec4(
            clamp(positionView.z.mul(-1).div(f.depthScale), 0, 1),
            positionView.z.mul(-1),
            0,
            1,
          ),
        });
      }

      return {
        main: material,
        shadow: shadowMat,
        depth: depthMat,
        dispose() {
          shadowMat?.dispose();
          depthMat?.dispose();
          material.dispose();
        },
      };
    },
  };
}

export function createForwardShadingFeature(session: RenderSession): RenderFeature {
  const clearBlack = new Color(0, 0, 0);
  const opaqueTarget = session.ensureLocalSignalTarget(FORWARD_OPAQUE_SIGNAL, 'render', {
    hdr: true,
    depth: true,
  });

  return {
    id: 'forward_pbr_shading',
    passes: FORWARD_SHADING_PASS_SPECS,
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;

      executors.set('F01_DepthPrepass', () => {
        session.clearSignalOverride('GBufferDepth');
        const opaque = session.platform.queues.opaque;
        for (const item of opaque) {
          item.mesh.material = (item.adapted.depth ?? session.defaultDepthMaterial) as Material;
        }
        session.platform.camera.layers.set(0);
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
          const { z, geom, position } = session.viewPosition();
          const clip = dotMatrixRows(f.prevRows, position);
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const prevNdc = clip.xyz.div(safeW);
          const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
          const cameraMotion = uv().sub(prevUV);
          const valid = step(0, clip.w).mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
            .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
          const cameraVelocity = f.cameraMotionUV.div(max(z, 0.5)).mul(0.5);
          return vec4(cameraMotion.mul(valid).add(cameraVelocity).mul(geom), 0, 1);
        }),
      );

      executors.set('F02_ForwardOpaque', () => {
        session.clearSignalOverride(FORWARD_OPAQUE_SIGNAL);
        session.platform.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(opaqueTarget);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap(FORWARD_OPAQUE_SIGNAL);
      });

      executors.set('F03_FoggedPassthrough', () => {
        session.aliasSignal('FoggedHDR', 'OpaqueFogHDR');
      });

      return executors;
    },
  };
}
