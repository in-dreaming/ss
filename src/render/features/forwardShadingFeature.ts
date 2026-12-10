import {
  Color,
  DoubleSide,
  GreaterEqualDepth,
  LessEqualDepth,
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
  dotMatrixRows,
  float,
  max,
  mix,
  modelViewProjection,
  normalMap,
  normalView,
  normalize,
  positionView,
  reflect,
  screenUV,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { accumulateDirectLights } from '../lighting/directLightLoop.js';
import { buildTsmClipKeepNode } from '../lighting/shadowAtlas.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import type {
  AdaptedMeshMaterials,
  LocalSignal,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { DirectLightingFeature } from './directLightingFeature.js';
import { isRefractiveOrWaterDesc } from './gbufferFeature.js';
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
    { optionalReads: ['ShadowDepth', LOCAL_SHADOW_ATLAS_SIGNAL, LIGHT_CULL_SIGNAL, AREA_LIGHT_PREFILTER_SIGNAL] },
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
  const lu = directFeature.uniforms;

  return {
    id: 'forward_pbr_adapter',
    adaptSurface(desc: PbrSurfaceDesc): AdaptedMeshMaterials {
      if (desc.transparent || isRefractiveOrWaterDesc(desc)) {
        const isWater = desc.isWater === true;
        const attCol = desc.attenuationColor ?? desc.baseColor;
        const forwardBase = isWater
          ? new Color(0.18, 0.48, 0.56)
          : isRefractiveOrWaterDesc(desc)
            ? new Color(
                desc.baseColor[0] * (0.45 + 0.55 * attCol[0]),
                desc.baseColor[1] * (0.45 + 0.55 * attCol[1]),
                desc.baseColor[2] * (0.45 + 0.55 * attCol[2]),
              )
            : new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]);
        const forwardOpacity = isWater
          ? 0.52
          : isRefractiveOrWaterDesc(desc)
            ? Math.max(0.24, Math.min(0.68, 1 - (desc.transmission ?? 0.85) * 0.65))
            : desc.opacity;
        const transMat = createBoundTransparentMaterial(
          {
            map: desc.map,
            normalMap: desc.normalMap,
            emissiveMap: desc.emissiveMap,
            baseColor: forwardBase,
            baseColorFactor: desc.baseColorFactor,
            emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
            opacity: forwardOpacity,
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
        const vDir = normalize(positionView.xyz.mul(-1));

        // §1.4/§1.5: forward F02 shares the exact CSM + PCSS shadow code path
        // with deferred P05a/P05b; only the surface inputs are real vertex
        // attributes instead of GBuffer / sceneDepth reconstruction.
        const shadowVis = shadowFeature.buildShadowVisibility(
          lu.lightDirectionView,
          vec4(positionView.xyz, 1),
          nView,
        );

        // M1 §1.2/§1.3: the forward baseline shares the same clustered light
        // list and the same Cook-Torrance GGX evaluation as deferred P05a/P05b.
        // Only the surface inputs differ (real vertex position/normal here).
        const direct = accumulateDirectLights(session, {
          P: positionView.xyz,
          N: nView,
          V: vDir,
          albedo,
          roughness,
          metallic,
          screenUV,
          viewZ: positionView.z.mul(-1),
          surfaceMask: float(1),
          sunVisibility: shadowVis,
          ltcEnabled: lu.ltcEnabled,
          iesEnabled: lu.iesEnabled,
          shapesEnabled: lu.shapesEnabled,
          analyticDiskEnabled: lu.analyticDiskEnabled,
          cosineQuadEnabled: lu.cosineQuadEnabled,
          // Forward baseline has no AOFilteredDepth target; hemisphere fill
          // therefore uses unit AO there (deferred uses the real AO target).
          ao: float(1),
        });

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

        return vec4(max(
          direct.diffuse.add(direct.specular).add(envDiffuse).add(envSpec).add(emission),
          vec3(0),
        ), 1);
      })();

      assignMaterialNodes(material, { fragmentNode: frag });

      let shadowMat: MeshBasicNodeMaterial | undefined;
      let depthMat: MeshBasicNodeMaterial | undefined;
      if (cutoff > 0 && desc.map) {
        shadowMat = new MeshBasicNodeMaterial();
        shadowMat.side = desc.side !== undefined ? (desc.side as Side) : DoubleSide;
        const shadowZ = clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1);
        assignMaterialNodes(shadowMat, {
          colorNode: vec4(shadowZ, shadowZ, shadowZ, 1),
          opacityNode: texture(desc.map, uv()).a.mul(fa).mul(buildTsmClipKeepNode(session.tsmClipCode)),
        });
        shadowMat.alphaTest = cutoff;

        const selfLum = (desc.emissive[0] + desc.emissive[1] + desc.emissive[2]) > 0.05 || Boolean(desc.emissiveMap);
        const casterFlag = (desc.noContactShadow === true || selfLum) ? 0 : 1;
        depthMat = new MeshBasicNodeMaterial();
        depthMat.side = material.side;
        assignMaterialNodes(depthMat, {
          colorNode: vec4(
            clamp(positionView.z.mul(-1).div(f.depthScale), 0, 1),
            positionView.z.mul(-1),
            casterFlag,
            1,
          ),
          opacityNode: texture(desc.map, uv()).a.mul(fa),
        });
        depthMat.alphaTest = cutoff;
      } else if (desc.side !== undefined) {
        const selfLum = (desc.emissive[0] + desc.emissive[1] + desc.emissive[2]) > 0.05 || Boolean(desc.emissiveMap);
        const casterFlag = (desc.noContactShadow === true || selfLum) ? 0 : 1;
        depthMat = new MeshBasicNodeMaterial();
        depthMat.side = desc.side as Side;
        assignMaterialNodes(depthMat, {
          colorNode: vec4(
            clamp(positionView.z.mul(-1).div(f.depthScale), 0, 1),
            positionView.z.mul(-1),
            casterFlag,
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

      executors.set('F01_DepthPrepass', (ctx) => {
        session.clearSignalOverride('GBufferDepth');
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? GreaterEqualDepth : LessEqualDepth;
        const rendererApi = session.platform.renderer as unknown as { setClearDepth?: (d: number) => void };
        const opaque = session.platform.queues.opaque;
        for (const item of opaque) {
          const d = item.desc;
          const selfLum = (d.emissive[0] + d.emissive[1] + d.emissive[2]) > 0.05 || Boolean(d.emissiveMap);
          const noContact = d.noContactShadow === true || selfLum;
          const fallbackDepth = noContact ? session.noCasterDepthMaterial : session.defaultDepthMaterial;
          const dm = (item.adapted.depth ?? fallbackDepth) as Material;
          if (dm.depthFunc !== depthFunc) dm.depthFunc = depthFunc;
          item.mesh.material = dm;
        }
        session.platform.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(session.sceneDepth);
        session.platform.renderer.setClearColor(clearBlack, 0);
        rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        rendererApi.setClearDepth?.(1);
        session.platform.renderer.setRenderTarget(null);
        for (const item of opaque) {
          item.mesh.material = item.adapted.main as Material;
        }
      });

      executors.set(
        'P03_Velocity',
        session.writeSignalPass('VelocityBuffer', () => {
          const { geom, position } = session.viewPosition();
          const clip = dotMatrixRows(f.prevRows, position);
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const prevNdc = clip.xyz.div(safeW);
          const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
          const cameraMotion = uv().sub(prevUV);
          const valid = step(0, clip.w).mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
            .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
          return vec4(cameraMotion.mul(valid).mul(geom), 0, 1);
        }),
      );

      executors.set('F02_ForwardOpaque', (ctx) => {
        session.clearSignalOverride(FORWARD_OPAQUE_SIGNAL);
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? GreaterEqualDepth : LessEqualDepth;
        const rendererApi = session.platform.renderer as unknown as { setClearDepth?: (d: number) => void };
        for (const item of session.platform.queues.opaque) {
          const mat = item.adapted.main as Material;
          if (mat.depthFunc !== depthFunc) mat.depthFunc = depthFunc;
        }
        session.platform.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(opaqueTarget);
        session.platform.renderer.setClearColor(clearBlack, 0);
        rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        rendererApi.setClearDepth?.(1);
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
