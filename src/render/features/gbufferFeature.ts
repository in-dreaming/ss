import {
  Color,
  DoubleSide,
  MeshBasicNodeMaterial,
  NoBlending,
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
  float,
  max,
  mix,
  modelViewProjection,
  mrt,
  normalMap,
  normalView,
  normalize,
  positionView,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type {
  AdaptedMeshMaterials,
  FrameContext,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  FLAG_EMISSIVE_PROXY_COUPLED,
  FLAG_REACTIVE_DECAL,
  octEncode,
  packG1Meta,
} from '../materials/octNormal.js';
import { hasExtendedSurfaceFeatures } from '../materials/materialRecords.js';
import { buildPomEvaluationTsl } from '../materials/pom.js';
import { createAvboitTransparentMaterials } from './avboitTransparencyFeature.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { GPU_CULL_SIGNAL } from './gpuCullingFeature.js';
import { createRefractiveWaterMaterial } from './refractionWaterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

/**
 * Legacy export retained for any external diagnostic script; under §6.1 `G3` is
 * `rg16float` storing true unclamped signed floating-point UV velocities.
 */
export const MOTION_UV_RANGE = 0.02;

export const GBUFFER_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P02_GBuffer',
    'P02 GBuffer · §4.3 24 B/sample 4-MRT (rgba8unorm/rgba16f/rgba16f/rg16f) + Oct normal + POM + §7 dynamic motion',
    'gbuffer',
    'M0',
    [],
    ['GBufferDepth'],
    'gbuffer',
    { optionalReads: [GPU_CULL_SIGNAL] },
  ),
  makePassSpec(
    'P03_Velocity',
    'P03 VelocityBuffer · camera reprojection + unclamped rg16f object/POM/skin/morph/instance motion + reactive mask',
    'velocity',
    'M1',
    ['GBufferDepth'],
    ['VelocityBuffer'],
    'velocity',
    { optionalReads: [DECAL_REACTIVE_SIGNAL] },
  ),
];

export interface GBufferMaterialBuildResult {
  readonly main: MeshBasicNodeMaterial;
  readonly shadow: MeshBasicNodeMaterial | undefined;
  readonly depth: MeshBasicNodeMaterial | undefined;
  readonly motionUniform: TslUniform<Vector2>;
}

/**
 * §6.1 / doc §4.3 24 B/sample 4-MRT GBuffer material:
 *  - G0 (`output`, rgba8unorm)  : linear BaseColor.rgb + Metallic.a
 *  - G1 (`g1`,     rgba16float) : Octahedral viewNormal.rg + Roughness.b + PackedMeta.a
 *  - G2 (`g2`,     rgba16float) : Unclamped linear HDR Emissive.rgb + MaterialAO.a
 *  - G3 (`g3`,     rg16float)   : Unclamped signed float UV object/POM velocity.rg
 */
export function buildGBufferMaterialSet(
  options: Record<string, unknown>,
  depthScaleUniform: TslUniform<number>,
  session?: RenderSession,
): GBufferMaterialBuildResult {
  const material = new MeshBasicNodeMaterial();
  material.blending = NoBlending;

  const heightMapTex = options['heightMap'] ?? null;
  const pomScaleVal = typeof options['pomScale'] === 'number' && options['pomScale'] > 0
    ? options['pomScale']
    : 0;
  const hasPom = Boolean(heightMapTex && pomScaleVal > 0 && session);

  let surfaceUV: TslNode = uv();
  let pomNormalView: TslNode | null = null;
  let pomSelfShadowAO: TslNode = float(1);
  let pomDeltaMotionUV: TslNode = vec2(0, 0);

  if (hasPom && session) {
    const pomEnabledU = session.allUniforms['pomEnabled'] ?? float(1);
    const lightDirU = session.allUniforms['lightDirectionView'] ?? vec3(0.4, 0.8, 0.3);
    const pom = buildPomEvaluationTsl({
      heightMap: heightMapTex,
      baseUV: uv(),
      viewPos: positionView.xyz,
      geomNormalView: normalView,
      lightDirView: lightDirU,
      pomScale: float(pomScaleVal),
      enabled: pomEnabledU,
    });
    surfaceUV = pom.displacedUV;
    pomNormalView = pom.viewNormal;
    pomSelfShadowAO = pom.selfShadowAO;

    // §6.5 Parallax-corrected previous-frame velocity: project both geometric
    // position and recessed POM relief position through prevRows and emit their
    // exact UV difference into unclamped G3.rg!
    const viewRay = normalize(positionView.xyz);
    const displacedPos = vec4(positionView.xyz.add(viewRay.mul(pom.depthOffsetMeters)), 1);
    const geomPos4 = vec4(positionView.xyz, 1);
    const prevGeomClip = dotMatrixRows(session.frameUniforms.prevRows, geomPos4);
    const prevDispClip = dotMatrixRows(session.frameUniforms.prevRows, displacedPos);
    const safeGeomW = mix(float(0.0001), prevGeomClip.w, step(float(0.0001), abs(prevGeomClip.w)));
    const safeDispW = mix(float(0.0001), prevDispClip.w, step(float(0.0001), abs(prevDispClip.w)));
    const prevGeomNdc = prevGeomClip.xyz.div(safeGeomW);
    const prevDispNdc = prevDispClip.xyz.div(safeDispW);
    const prevGeomUV = vec2(prevGeomNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevGeomNdc.y.mul(0.5)));
    const prevDispUV = vec2(prevDispNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevDispNdc.y.mul(0.5)));
    const validPrev = step(float(0.001), prevGeomClip.w).mul(step(float(0.001), prevDispClip.w));
    pomDeltaMotionUV = prevGeomUV.sub(prevDispUV).mul(validPrev).mul(pomEnabledU);
  }

  const mapNode = options['map'] ? texture(options['map'], surfaceUV) : null;
  let base = mapNode
    ? mapNode.rgb
    : color(options['baseColor'] ?? new Color(0.8, 0.8, 0.8));
  const [fr, fg, fb, fa] = factorRGBA(options['baseColorFactor'], [1, 1, 1, 1]);
  if (options['baseColorFactor']) base = base.mul(vec3(fr, fg, fb));

  const mr = options['metallicRoughnessMap'] ? texture(options['metallicRoughnessMap'], surfaceUV) : null;
  const roughness = mr ? mr.g : uniform((options['roughness'] as number | undefined) ?? 0.8);
  const metallic = mr ? mr.b : uniform((options['metalness'] ?? options['metallic'] ?? 0) as number);

  // §6.1: Unclamped linear HDR emissive stored directly into G2.rgb (`rgba16float`)
  const emissiveScale = uniform(1);
  const emissiveFactor = factorRGBA(options['emissive'], [0, 0, 0, 1]);
  const rawEmissive = options['emissiveMap']
    ? texture(options['emissiveMap'], surfaceUV).rgb.mul(vec3(emissiveFactor[0], emissiveFactor[1], emissiveFactor[2]))
    : uniform(options['emissive'] ?? new Color(0, 0, 0));
  const emissive = rawEmissive.mul(emissiveScale);

  // §6.1: Material AO stored in G2.a (`rgba16float`), combined with POM self-shadow AO
  const aoIntensity = typeof options['aoMapIntensity'] === 'number' ? options['aoMapIntensity'] : 1;
  const rawMatAo = options['aoMap']
    ? mix(float(1), texture(options['aoMap'], surfaceUV).r, float(aoIntensity))
    : float(1);
  const materialAO = clamp(rawMatAo.mul(pomSelfShadowAO), float(0), float(1));

  // §6.1 / §7.1: True unclamped signed float UV velocity stored directly in G3.rg (`rg16float`),
  // combining explicit motion uniform + POM parallax delta + per-object dynamic motion
  // (SkinnedMesh prev-bones / MorphTarget prev-weights / InstancedMesh / BatchedMesh prev-instance).
  const initialMotion = options['motion'] instanceof Vector2 ? options['motion'] : new Vector2(0, 0);
  const motion = uniform(initialMotion);
  const dynMotion = session
    ? session.dynamicMotion.buildDynamicMotionNode(session.frameUniforms.prevWorldToClipRows)
    : vec3(0, 0, 0);
  const totalObjectVelocity = motion.add(pomDeltaMotionUV).add(dynMotion.xy);
  const dynReactiveBit = step(float(0.5), dynMotion.z).mul(FLAG_REACTIVE_DECAL);

  // §6.1: Exact 11-bit FP16 metadata packed into G1.a (`0..2047`)
  // Runtime-switchable `enjinProxyCoupled` uniform (0 or 1) preserves same-frame A/B.
  const proxyCoupled = uniform(options['emissiveProxyCoupled'] === true ? 1 : 0);
  const baseMetaBits = packG1Meta({
    materialId: (options['materialId'] as number | undefined) ?? 0,
    emissiveProxyCoupled: false, // added dynamically via uniform below
    dynamicObject: (options['dynamicObject'] === true) || ((options['flags'] as number | undefined) ?? 0) > 0,
    skinSubsurface: options['skinSubsurface'] === true,
    reactiveDecal: false,
    hairStrand: options['hairStrand'] === true,
    extendedBrdf: options['extendedBrdf'] === true,
  });
  const packedMeta = float(baseMetaBits)
    .add(step(float(0.25), proxyCoupled).mul(FLAG_EMISSIVE_PROXY_COUPLED))
    .add(dynReactiveBit);

  const viewNormal = pomNormalView
    ? pomNormalView
    : (options['normalMap']
        ? normalMap(texture(options['normalMap'], surfaceUV).xyz)
        : normalView);

  assignMaterialNodes(material, {
    mrtNode: mrt({
      output: vec4(base, clamp(metallic, float(0), float(1))),
      g1: vec4(octEncode(viewNormal), clamp(roughness, float(0.02), float(1)), packedMeta),
      g2: vec4(emissive, materialAO),
      g3: vec4(totalObjectVelocity, float(0), float(0)),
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

  const isSelfLuminous = (emissiveFactor[0] + emissiveFactor[1] + emissiveFactor[2]) > 0.05
    || Boolean(options['emissiveMap']);
  const casterFlag = (options['noContactShadow'] === true || isSelfLuminous) ? 0 : 1;
  if (cutoff > 0 && mapNode) {
    const maskAlpha = texture(options['map'], surfaceUV).a.mul(fa);
    assignMaterialNodes(material, { colorNode: vec4(base, maskAlpha) });
    material.alphaTest = cutoff;

    shadowMat = new MeshBasicNodeMaterial();
    shadowMat.side = options['side'] !== undefined ? (options['side'] as Side) : DoubleSide;
    assignMaterialNodes(shadowMat, {
      colorNode: vec4(clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1)),
      opacityNode: texture(options['map'], surfaceUV).a.mul(fa),
    });
    shadowMat.alphaTest = cutoff;

    depthMat = new MeshBasicNodeMaterial();
    depthMat.side = material.side;
    assignMaterialNodes(depthMat, {
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(depthScaleUniform), 0, 1),
        positionView.z.mul(-1),
        casterFlag,
        1,
      ),
      opacityNode: texture(options['map'], surfaceUV).a.mul(fa),
    });
    depthMat.alphaTest = cutoff;
  } else if (options['side'] !== undefined) {
    depthMat = new MeshBasicNodeMaterial();
    depthMat.side = options['side'] as Side;
    assignMaterialNodes(depthMat, {
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(depthScaleUniform), 0, 1),
        positionView.z.mul(-1),
        casterFlag,
        1,
      ),
    });
  }

  material.depthWrite = true;
  if (shadowMat) material.userData['shadowMaterial'] = shadowMat;
  if (depthMat) material.userData['depthMaterial'] = depthMat;
  material.userData['motionUniform'] = motion;
  material.userData['enjinProxyCoupled'] = proxyCoupled;
  material.userData['enjinProxyCoupledDefault'] =
    options['emissiveProxyCoupled'] === true ? 1 : 0;
  material.userData['enjinEmissiveScale'] = emissiveScale;

  return { main: material, shadow: shadowMat, depth: depthMat, motionUniform: motion };
}

/** True when a surface belongs to layer-2 refractive glass or water (`P14f_TransmissionWater`). */
export function isRefractiveOrWaterDesc(desc: PbrSurfaceDesc): boolean {
  return desc.isWater === true || (desc.transmission ?? 0) > 0.01;
}

/**
 * Deferred 4-MRT material adapter implementing `PipelineMaterialAdapter<PbrSurfaceDesc>`.
 */
export function createDeferredMaterialAdapter(
  session: RenderSession,
): PipelineMaterialAdapter<PbrSurfaceDesc> {
  const depthScaleUniform = session.frameUniforms.depthScale;
  return {
    id: 'deferred_4mrt_adapter',
    adaptSurface(desc: PbrSurfaceDesc): AdaptedMeshMaterials {
      if (isRefractiveOrWaterDesc(desc)) {
        const main = createRefractiveWaterMaterial(desc, session);
        return {
          main,
          dispose() {
            main.dispose();
          },
        };
      }

      if (desc.transparent) {
        const built = createAvboitTransparentMaterials(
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
            transmissionTint: desc.transmissionTint,
          },
          session,
        );
        return {
          main: built.main,
          dispose() {
            built.splat.dispose();
            built.baseline.dispose();
            built.main.dispose();
          },
        };
      }

      const extFlags = hasExtendedSurfaceFeatures(desc);
      const materialId = session.materials.registerSurface(desc);

      const built = buildGBufferMaterialSet(
        {
          map: desc.map,
          normalMap: desc.normalMap,
          metallicRoughnessMap: desc.metallicRoughnessMap,
          emissiveMap: desc.emissiveMap,
          aoMap: desc.aoMap,
          aoMapIntensity: desc.aoMapIntensity,
          heightMap: desc.heightMap,
          pomScale: desc.pomScale,
          baseColor: new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]),
          baseColorFactor: desc.baseColorFactor,
          roughness: desc.roughness,
          metallic: desc.metallic,
          emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
          alphaTest: desc.alphaTest,
          implicitAlphaMask: desc.implicitAlphaMask,
          side: desc.side,
          noShadowCast: desc.noShadowCast,
          noContactShadow: desc.noContactShadow === true,
          flags: desc.flags,
          emissiveProxyCoupled: desc.emissiveProxyCoupled === true,
          materialId,
          skinSubsurface: extFlags.isSkin,
          hairStrand: extFlags.isHair,
          extendedBrdf: extFlags.isExtendedBrdf,
        },
        depthScaleUniform,
        session,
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
  const pomEnabled = uniform(1);
  session.registerUniforms({ pomEnabled });

  return {
    id: 'gbuffer_velocity',
    passes: GBUFFER_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      pomEnabled.value = ctx.config.materials.pom ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();

      executors.set('P02_GBuffer', (ctx) => {
        session.clearSignalOverride('GBufferDepth');
        session.platform.camera.layers.set(0);

        // §7.1: Stage previous-frame bone / morph-weight / instance-matrix GPU buffers.
        const historyCut = ctx.history.resetReason !== null && ctx.history.resetReason !== 'lighting_revision';
        session.dynamicMotion.prepareFrame(historyCut);

        // §7.2: Bind GPU-culled indirect draw args strictly during main-camera GBuffer/Depth
        // (detached immediately after so P01_Shadow continues rendering off-screen casters).
        session.gpuCulling.syncConfig(ctx.config.culling);
        session.gpuCulling.attachIndirectForGBuffer();

        session.platform.renderer.setRenderTarget(session.gbuffer);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        session.gpuCulling.renderCrowd('gbuffer');

        // Render 1x fp16 linear sceneDepth using pre-classified flat opaque queue (0 scene.traverse!).
        const opaque = session.platform.queues.opaque;
        for (const item of opaque) {
          const d = item.desc;
          const selfLum = (d.emissive[0] + d.emissive[1] + d.emissive[2]) > 0.05 || Boolean(d.emissiveMap);
          const noContact = d.noContactShadow === true || selfLum;
          const fallbackDepth = noContact ? session.noCasterDepthMaterial : session.defaultDepthMaterial;
          item.mesh.material = (item.adapted.depth ?? fallbackDepth) as Material;
        }
        session.platform.renderer.setRenderTarget(session.sceneDepth);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);
        session.gpuCulling.renderCrowd('depth');
        session.platform.renderer.setRenderTarget(null);
        for (const item of opaque) {
          item.mesh.material = item.adapted.main as Material;
        }

        session.gpuCulling.detachIndirectAfterGBuffer();
        // §7.1: Snapshot current poses/weights/matrices as next frame's previous state.
        session.dynamicMotion.commitFrame();
      });

      executors.set(
        'P03_Velocity',
        session.writeSignalPass('VelocityBuffer', () => {
          const { position } = session.viewPosition();
          const clip = dotMatrixRows(session.frameUniforms.prevRows, position);
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const prevNdc = clip.xyz.div(safeW);
          const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
          // §8.1: Compare unjittered current UV against unjittered prevUV so Halton
          // projection jitter introduces ZERO artificial velocity on static geometry.
          const unjitteredCurrUV = uv().sub(session.frameUniforms.jitter);
          const cameraMotion = unjitteredCurrUV.sub(prevUV);
          // §6.1 / §7.1: G3 (`rg16float`) holds true unclamped signed floating-point UV
          // delta velocity (`uv(VP_{t-1}*P_curr) - uv(VP_{t-1}*P_prev)`), which adds
          // cleanly with `cameraMotion = unjitteredCurrUV - uv(VP_{t-1}*P_curr)` without double-counting.
          const objectMotion = session.gbufferSample(3).rg;
          const meta = session.gbufferMeta();
          const decalReactive = clamp(session.sampleSignal(DECAL_REACTIVE_SIGNAL).r, 0, 1);
          const reactiveMask = clamp(max(meta.isReactiveDecal, decalReactive), 0, 1);
          const valid = step(0, clip.w).mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
            .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
          return vec4(
            cameraMotion.mul(valid).add(objectMotion).mul(geometryMask),
            reactiveMask.mul(geometryMask),
            1,
          );
        }),
      );

      return executors;
    },
  };
}
