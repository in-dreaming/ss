import {
  Color,
  DepthFormat,
  DepthTexture,
  DoubleSide,
  HalfFloatType,
  LinearFilter,
  MeshBasicNodeMaterial,
  NearestFilter,
  RGBAFormat,
  RenderTarget,
  UnsignedIntType,
  type Material,
  type Side,
} from 'three/webgpu';
import { ssgi, type SSGINodeHandle } from 'three/addons/tsl/display/SSGINode.js';
import { ssr, type SSRNodeHandle } from 'three/addons/tsl/display/SSRNode.js';
import { traa, type TRAANodeHandle } from 'three/addons/tsl/display/TRAANode.js';
import {
  Fn,
  abs,
  assignMaterialNodes,
  clamp,
  color,
  dotMatrixRows,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  modelViewProjection,
  mrt,
  normalMap,
  normalView,
  normalize,
  passTexture,
  positionView,
  reflect,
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
import { accumulateDirectLights } from '../lighting/directLightLoop.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL, buildTsmClipKeepNode } from '../lighting/shadowAtlas.js';
import type {
  AdaptedMeshMaterials,
  FrameContext,
  LocalSignal,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import type { DirectLightingFeature } from './directLightingFeature.js';
import { isRefractiveOrWaterDesc } from './gbufferFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import type { ShadowFeature } from './shadowFeature.js';
import { createBoundTransparentMaterial } from './transparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

/**
 * §9.1 Arm A (`independent`) Three.js Official Independent Baseline Signals.
 *
 * Doc §4.2 Motion Contract:
 *   Unified pipeline stores `VelocityBuffer` in UV space (`currUV - prevUV`).
 *   Three.js `TRAANode` expects NDC motion and internally converts via
 *   `offsetUV = velocityNDC.xy * vec2(0.5, -0.5)`.
 *   Therefore `I03_VelocityNdcAdapter` writes `ind:VelocityNDC = v_uv * vec2(2, -2)`
 *   so `TRAANode` recovers the exact UV velocity without double conversion.
 */
export const VELOCITY_UV_TO_NDC_SCALE: readonly [number, number] = [2, -2];
export const VELOCITY_NDC_TO_UV_SCALE: readonly [number, number] = [0.5, -0.5];

/** Pure CPU oracle matching `I03_VelocityNdcAdapter` (Doc §4.2). */
export function uvToNdcVelocity(uvVel: readonly [number, number]): [number, number] {
  return [
    uvVel[0] * VELOCITY_UV_TO_NDC_SCALE[0],
    uvVel[1] * VELOCITY_UV_TO_NDC_SCALE[1],
  ];
}

/** Pure CPU oracle matching Three.js `TRAANode` line 522 (`mul(vec2(0.5, -0.5))`). */
export function ndcToUvVelocity(ndcVel: readonly [number, number]): [number, number] {
  return [
    ndcVel[0] * VELOCITY_NDC_TO_UV_SCALE[0],
    ndcVel[1] * VELOCITY_NDC_TO_UV_SCALE[1],
  ];
}

export const IND_BEAUTY_SIGNAL: LocalSignal = 'ind:BeautyHDR';
export const IND_VELOCITY_NDC_SIGNAL: LocalSignal = 'ind:VelocityNDC';
export const IND_TRAA_INPUT_SIGNAL: LocalSignal = 'ind:TRAAInputHDR';

export const INDEPENDENT_LOCAL_SIGNALS: readonly LocalSignal[] = [
  IND_BEAUTY_SIGNAL,
  IND_VELOCITY_NDC_SIGNAL,
  IND_TRAA_INPUT_SIGNAL,
];

export const INDEPENDENT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'I01_DepthPrepass',
    'I01 DepthPrepass · 1x fp16 linear view depth for shared clusters/fog/transparency',
    'prepass',
    'M1',
    [],
    ['GBufferDepth'],
    'gbuffer',
  ),
  makePassSpec(
    'I02_BasePass',
    'I02 BasePass · independent direct PBR + uncompressed view normal + hardware DepthTexture',
    'forward',
    'M1',
    ['GBufferDepth'],
    [IND_BEAUTY_SIGNAL],
    'direct',
    {
      optionalReads: [
        'ShadowDepth',
        LOCAL_SHADOW_ATLAS_SIGNAL,
        LIGHT_CULL_SIGNAL,
        AREA_LIGHT_PREFILTER_SIGNAL,
      ],
    },
  ),
  makePassSpec(
    'I03_VelocityNdcAdapter',
    'I03 VelocityNdcAdapter · UV VelocityBuffer + dedicated NDC adapter (v_uv * (2,-2)) for TRAANode',
    'velocity',
    'M1',
    ['GBufferDepth'],
    ['VelocityBuffer', IND_VELOCITY_NDC_SIGNAL],
    'velocity',
  ),
  makePassSpec(
    'I04_ThreeSSGI',
    'I04 ThreeSSGI · official Three.js SSGINode (separate AO + GI outputs, doc §3.4)',
    'transport',
    'M2',
    [IND_BEAUTY_SIGNAL],
    ['AOFilteredDepth', 'IndirectDiffuseIrradiance'],
    'transport',
  ),
  makePassSpec(
    'I05_ThreeSSR',
    'I05 ThreeSSR · official Three.js SSRNode independent screen-space reflection',
    'reflection',
    'M2',
    [IND_BEAUTY_SIGNAL],
    ['IndirectSpecularRadiance'],
    'reflection',
  ),
  makePassSpec(
    'I06_IndependentCompose',
    'I06 IndependentCompose · energy-separated Beauty + SSGI(AO/GI) + SSR into ClearOpaqueHDR',
    'compose',
    'M2',
    [IND_BEAUTY_SIGNAL, 'AOFilteredDepth', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance'],
    ['ClearOpaqueHDR'],
    'compose',
  ),
  makePassSpec(
    'I07_FoggedPassthrough',
    'I07 FoggedPassthrough · copy OpaqueFogHDR into FoggedHDR & TRAA input RT',
    'fsss',
    'M3',
    ['OpaqueFogHDR'],
    ['FoggedHDR', IND_TRAA_INPUT_SIGNAL],
    'fog',
  ),
  makePassSpec(
    'I08_ThreeTRAA',
    'I08 ThreeTRAA · official Three.js TRAANode (fed by ind:VelocityNDC) + transparent composite',
    'temporal',
    'M1',
    ['FoggedHDR', IND_TRAA_INPUT_SIGNAL, 'VelocityBuffer', IND_VELOCITY_NDC_SIGNAL],
    ['FinalHDR'],
    'temporal',
    { optionalReads: ['TransparentAccum'], usesHistory: true },
  ),
];

/**
 * Independent Arm A material adapter (`three_independent_baseline`):
 * Uses the EXACT SAME direct lighting (`accumulateDirectLights`), shadow visibility,
 * IBL channels and scene assets as `deferred_screen_space`, writing a 4-MRT
 * base geometry buffer + hardware DepthTexture tailored for `I02_BasePass`'s
 * single shared fullscreen direct-lighting pass + Three.js `SSGINode` & `SSRNode`:
 *   - attachment 0 (`output`): Base color albedo (`.rgb`) + roughness (`.a`)
 *   - attachment 1 (`normal`): Uncompressed view-space normal `[-1, 1]` (`.xyz`, `.a = 1`)
 *   - attachment 2 (`albedoRough`): Linear HDR emissive (`.rgb`) + metallic (`.a`)
 *   - attachment 3 (`metalEmissive`): Self-emissive mask (`.r`), reserved (`.gba`)
 */
export function createIndependentMaterialAdapter(
  session: RenderSession,
): PipelineMaterialAdapter<PbrSurfaceDesc> {
  const f = session.frameUniforms;

  return {
    id: 'three_independent_adapter',
    adaptSurface(desc: PbrSurfaceDesc): AdaptedMeshMaterials {
      if (desc.transparent || isRefractiveOrWaterDesc(desc)) {
        const isWater = desc.isWater === true;
        const attCol = desc.attenuationColor ?? desc.baseColor;
        const base = isWater
          ? new Color(0.18, 0.48, 0.56)
          : isRefractiveOrWaterDesc(desc)
            ? new Color(
                desc.baseColor[0] * (0.45 + 0.55 * attCol[0]),
                desc.baseColor[1] * (0.45 + 0.55 * attCol[1]),
                desc.baseColor[2] * (0.45 + 0.55 * attCol[2]),
              )
            : new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]);
        const opacity = isWater
          ? 0.52
          : isRefractiveOrWaterDesc(desc)
            ? Math.max(0.24, Math.min(0.68, 1 - (desc.transmission ?? 0.85) * 0.65))
            : desc.opacity;
        const transMat = createBoundTransparentMaterial(
          {
            map: desc.map,
            normalMap: desc.normalMap,
            emissiveMap: desc.emissiveMap,
            baseColor: base,
            baseColorFactor: desc.baseColorFactor,
            emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
            opacity,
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

      const mapNode = desc.map ? texture(desc.map, uv()) : null;
      let albedo = mapNode
        ? mapNode.rgb
        : color(new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]));
      if (desc.baseColorFactor) albedo = albedo.mul(vec3(fr, fg, fb));

      const mr = desc.metallicRoughnessMap ? texture(desc.metallicRoughnessMap, uv()) : null;
      const roughness = clamp(mr ? mr.g : uniform(desc.roughness), 0.04, 1);
      const metallic = clamp(mr ? mr.b : uniform(desc.metallic), 0, 1);

      const emissiveBase = vec3(desc.emissive[0], desc.emissive[1], desc.emissive[2]);
      const emission = desc.emissiveMap
        ? texture(desc.emissiveMap, uv()).rgb.mul(emissiveBase)
        : emissiveBase;

      const nView = desc.normalMap
        ? normalize(normalMap(texture(desc.normalMap, uv()).xyz))
        : normalize(normalView);

      // Ultra-lightweight 4-MRT geometry write (compiles in <5ms for all meshes;
      // direct lighting runs once in a single shared fullscreen shader inside I02_BasePass).
      const mrtNode = mrt({
        output: vec4(albedo, roughness),
        normal: vec4(nView, 1),
        albedoRough: vec4(emission, metallic),
        metalEmissive: vec4(step(float(0.05), emission.x.add(emission.y).add(emission.z)), 0, 0, 1),
      });

      if (cutoff > 0 && mapNode) {
        assignMaterialNodes(material, {
          opacityNode: mapNode.a.mul(fa),
          mrtNode,
        });
        material.alphaTest = cutoff;
      } else {
        assignMaterialNodes(material, {
          mrtNode,
        });
      }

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

export interface ThreeIndependentFeatureUniforms {
  readonly ssgiEnabled: TslUniform<number>;
  readonly aoEnabled: TslUniform<number>;
  readonly ssrEnabled: TslUniform<number>;
  readonly traaEnabled: TslUniform<number>;
}

/**
 * §9.1 Arm A (`three_independent_baseline`):
 * Independent baseline built directly on Three.js official `SSGINode`, `SSRNode`
 * and `TRAANode` (with explicit UV→NDC velocity adapter `I03_VelocityNdcAdapter`),
 * sharing exact scene geometry, lights, shadow maps, fog, transparency and present
 * contracts with `deferred_screen_space` for fair A/B/C/D benchmarking.
 */
export function createThreeIndependentFeature(
  session: RenderSession,
  shadowFeature: ShadowFeature,
  directFeature: DirectLightingFeature,
): RenderFeature & { readonly uniforms: ThreeIndependentFeatureUniforms } {
  const clearBlack = new Color(0, 0, 0);
  const w = Math.max(2, session.platform.width);
  const h = Math.max(2, session.platform.height);

  // 4-MRT geometry base render target with a REAL hardware DepthTexture (required by
  // SSGINode, SSRNode and TRAANode.copyTextureToTexture).
  const baseDepthTexture = new DepthTexture(w, h);
  baseDepthTexture.format = DepthFormat;
  baseDepthTexture.type = UnsignedIntType;

  const baseTarget = new RenderTarget(w, h, {
    count: 4,
    depthBuffer: true,
    depthTexture: baseDepthTexture,
    format: RGBAFormat,
    type: HalfFloatType,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
  });
  // Three.js r187 matches `material.mrtNode` keys strictly against `textures[i].name`.
  baseTarget.textures[0]!.name = 'output';       // albedo.rgb + roughness.a
  baseTarget.textures[1]!.name = 'normal';       // uncompressed view normal [-1,1]
  baseTarget.textures[2]!.name = 'albedoRough';  // emission.rgb + metallic.a
  baseTarget.textures[3]!.name = 'metalEmissive';// isEmissive.r
  // Normal attachment should not smear across silhouette boundaries.
  baseTarget.textures[1]!.minFilter = NearestFilter;
  baseTarget.textures[1]!.magFilter = NearestFilter;

  const beautyTarget = session.ensureLocalSignalTarget(IND_BEAUTY_SIGNAL, 'render', {
    hdr: true,
  });

  const velocityNdcTarget = session.ensureLocalSignalTarget(IND_VELOCITY_NDC_SIGNAL, 'render', {
    hdr: true,
    nearest: true,
  });
  const traaInputTarget = session.ensureLocalSignalTarget(IND_TRAA_INPUT_SIGNAL, 'render', {
    hdr: true,
  });

  const uniforms: ThreeIndependentFeatureUniforms = {
    ssgiEnabled: uniform(1),
    aoEnabled: uniform(1),
    ssrEnabled: uniform(1),
    traaEnabled: uniform(1),
  };

  session.registerUniforms({
    indSsgiEnabled: uniforms.ssgiEnabled,
    indAoEnabled: uniforms.aoEnabled,
    indSsrEnabled: uniforms.ssrEnabled,
    indTraaEnabled: uniforms.traaEnabled,
  });

  // Official Three.js TSL display nodes (Arm A independent estimators).
  const beautyTexNode = texture(beautyTarget.textures[0]!);
  const depthTexNode = texture(baseTarget.depthTexture!);
  const normalTexNode = texture(baseTarget.textures[1]!);
  const albedoRoughTexNode = texture(baseTarget.textures[0]!);
  const emissiveMetalTexNode = texture(baseTarget.textures[2]!);
  const velocityNdcTexNode = texture(velocityNdcTarget.textures[0]!);

  const ssgiNode: SSGINodeHandle = ssgi(
    beautyTexNode,
    depthTexNode,
    normalTexNode,
    session.platform.camera,
  );
  ssgiNode.sliceCount.value = 2;
  ssgiNode.stepCount.value = 12;
  ssgiNode.radius.value = 8.0;
  ssgiNode.aoIntensity.value = 1.0;
  ssgiNode.giIntensity.value = 10.0;
  ssgiNode.useTemporalFiltering = true;

  const ssrNode: SSRNodeHandle = ssr(
    beautyTexNode,
    depthTexNode,
    normalTexNode,
    {
      stochastic: false,
      metalnessNode: emissiveMetalTexNode.a,
      roughnessNode: albedoRoughTexNode.a,
      diffuseNode: albedoRoughTexNode.rgb,
      reflectNonMetals: false,
      binaryRefine: false,
      camera: session.platform.camera,
    },
  );
  ssrNode.maxDistance.value = 12;
  ssrNode.thickness.value = 0.25;
  ssrNode.quality.value = 0.75;
  ssrNode.intensity.value = 1.0;

  // Wrap traaInputTarget in a PassTextureNode so TRAANode.updateBefore() finds
  // `this.beautyNode.passNode.renderTarget` without an extra copy pass.
  const traaPassProxy = { renderTarget: traaInputTarget };
  const traaBeautyNode = passTexture(traaPassProxy, traaInputTarget.textures[0]!);
  const traaNode: TRAANodeHandle = traa(
    traaBeautyNode,
    depthTexNode,
    velocityNdcTexNode,
    session.platform.camera,
  );
  traaNode.useSubpixelCorrection = true;

  session.onResize((nextW, nextH) => {
    baseTarget.setSize(nextW, nextH);
    // Keep texture bindings pointing to the resized depth & MRT textures.
    depthTexNode.value = baseTarget.depthTexture;
  });

  // Doc §13.3 Cold-history contract: force TRAANode to restart its temporal
  // history cleanly from the current beauty buffer whenever history resets.
  session.onResetHistory(() => {
    traaNode.setSize(1, 1);
  });

  session.onDispose(() => {
    ssgiNode.dispose();
    ssrNode.dispose();
    traaNode.dispose();
    baseDepthTexture.dispose();
    baseTarget.dispose();
  });

  return {
    id: 'three_independent_baseline',
    passes: INDEPENDENT_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      const giOn = ctx.config.transport.backend !== 'none';
      const aoOn = ctx.config.lighting.aoBackend !== 'none';
      const ssrOn = ctx.config.reflection.enabled;
      const traaOn = ctx.config.post.taa;

      uniforms.ssgiEnabled.value = giOn ? 1 : 0;
      uniforms.aoEnabled.value = aoOn ? 1 : 0;
      uniforms.ssrEnabled.value = ssrOn ? 1 : 0;
      uniforms.traaEnabled.value = traaOn ? 1 : 0;

      // Freeze temporal noise in SSGINode when deterministic capture is active
      // (signalled by jitter === 0 && frameFrozen via session.deterministicCapture).
      ssgiNode.useTemporalFiltering = !session.deterministicCapture && ctx.config.transport.historyMaxFrames > 0;
      ssgiNode.giIntensity.value = giOn ? 10.0 : 0;
      ssgiNode.aoIntensity.value = aoOn ? 1.0 : 0;
      ssrNode.intensity.value = ssrOn ? 1.0 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;

      executors.set('I01_DepthPrepass', () => {
        session.clearSignalOverride('GBufferDepth');
        const opaque = session.platform.queues.opaque;
        for (const item of opaque) {
          const d = item.desc;
          const selfLum = (d.emissive[0] + d.emissive[1] + d.emissive[2]) > 0.05 || Boolean(d.emissiveMap);
          const noContact = d.noContactShadow === true || selfLum;
          const fallbackDepth = noContact ? session.noCasterDepthMaterial : session.defaultDepthMaterial;
          item.mesh.material = (item.adapted.depth ?? fallbackDepth) as Material;
        }
        try {
          session.platform.camera.layers.set(0);
          session.platform.renderer.setRenderTarget(session.sceneDepth);
          session.platform.renderer.setClearColor(clearBlack, 0);
          session.platform.renderer.clear();
          session.platform.renderer.render(session.platform.scene, session.platform.camera);
          session.platform.renderer.setRenderTarget(null);
        } finally {
          for (const item of opaque) {
            item.mesh.material = item.adapted.main as Material;
          }
        }
      });

      const env = session.envState;
      const lu = directFeature.uniforms;

      // Single shared fullscreen direct-lighting shader (built ONCE, zero per-mesh
      // recompilation when switching Arm A <-> Arm C during ABBA benchmarks).
      const directBeautyMat = makeFullscreenMaterial(() =>
        Fn(() => {
          const { geom, position, z } = session.viewPosition();
          const ar = texture(baseTarget.textures[0]!, uv());
          const nView = normalize(texture(baseTarget.textures[1]!, uv()).xyz);
          const em = texture(baseTarget.textures[2]!, uv());
          const albedo = ar.rgb;
          const roughness = clamp(ar.a, 0.04, 1);
          const emission = em.rgb;
          const metallic = clamp(em.a, 0, 1);
          const vDir = normalize(position.xyz.mul(-1));

          const shadowVis = shadowFeature.buildShadowVisibility(
            lu.lightDirectionView,
            position,
            nView,
          );
          const direct = accumulateDirectLights(session, {
            P: position.xyz,
            N: nView,
            V: vDir,
            albedo,
            roughness,
            metallic,
            screenUV: uv(),
            viewZ: z,
            surfaceMask: geom,
            sunVisibility: shadowVis,
            ltcEnabled: lu.ltcEnabled,
            iesEnabled: lu.iesEnabled,
            shapesEnabled: lu.shapesEnabled,
            analyticDiskEnabled: lu.analyticDiskEnabled,
            cosineQuadEnabled: lu.cosineQuadEnabled,
            ao: float(1),
          });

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

          const beauty = max(
            direct.diffuse.add(direct.specular).add(envDiffuse).add(envSpec).add(emission),
            vec3(0),
          );
          return vec4(beauty.mul(geom), geom);
        })(),
      );

      executors.set('I02_BasePass', () => {
        session.clearSignalOverride(IND_BEAUTY_SIGNAL);
        session.platform.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(baseTarget);
        session.platform.renderer.setClearColor(clearBlack, 0);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.platform.camera);

        session.platform.quad.material = directBeautyMat;
        session.platform.renderer.setRenderTarget(beautyTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      });

      const velUvMat = makeFullscreenMaterial(() => {
        const { geom, position } = session.viewPosition();
        const clip = dotMatrixRows(f.prevRows, position);
        const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
        const prevNdc = clip.xyz.div(safeW);
        const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
        const unjitteredCurrUV = uv().sub(f.jitter);
        const cameraMotion = unjitteredCurrUV.sub(prevUV);
        const valid = step(0, clip.w)
          .mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
          .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
        return vec4(cameraMotion.mul(valid).mul(geom), 0, 1);
      });

      // Doc §4.2 dedicated NDC Velocity Adapter: converts unified UV motion into
      // Three.js TRAANode's native NDC convention `v_ndc = v_uv * vec2(2, -2)`.
      const velNdcMat = makeFullscreenMaterial(() => {
        const velUv = session.sampleSignal('VelocityBuffer').rg;
        const velNdc = velUv.mul(vec2(VELOCITY_UV_TO_NDC_SCALE[0], VELOCITY_UV_TO_NDC_SCALE[1]));
        return vec4(velNdc, 0, 1);
      });

      executors.set('I03_VelocityNdcAdapter', () => {
        session.clearSignalOverride('VelocityBuffer');
        session.platform.quad.material = velUvMat;
        session.platform.renderer.setRenderTarget(session.pool.current('VelocityBuffer'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('VelocityBuffer');

        session.clearSignalOverride(IND_VELOCITY_NDC_SIGNAL);
        session.platform.quad.material = velNdcMat;
        session.platform.renderer.setRenderTarget(velocityNdcTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      });

      // Doc §3.4: extract SSGINode AO and GI separately into distinct semantic signals
      // so energy responsibility stays auditable and comparable against Arm C.
      const ssgiAoMat = makeFullscreenMaterial(() => {
        const sd = texture(session.sceneDepth.textures[0]!, uv());
        const aoSample = clamp(ssgiNode.getAONode().r, 0, 1);
        const aoOut = mix(float(1), aoSample, uniforms.aoEnabled.mul(clamp(sd.a.mul(100000), 0, 1)));
        return vec4(sd.r, sd.g, sd.b, aoOut);
      });

      const ssgiGiMat = makeFullscreenMaterial(() => {
        const geom = session.geometryMask();
        const giSample = max(ssgiNode.getGINode().rgb, vec3(0));
        return vec4(giSample.mul(uniforms.ssgiEnabled).mul(geom), geom);
      });

      executors.set('I04_ThreeSSGI', () => {
        session.clearSignalOverride('AOFilteredDepth');
        session.platform.quad.material = ssgiAoMat;
        session.platform.renderer.setRenderTarget(session.pool.current('AOFilteredDepth'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('AOFilteredDepth');

        session.clearSignalOverride('IndirectDiffuseIrradiance');
        session.platform.quad.material = ssgiGiMat;
        session.platform.renderer.setRenderTarget(session.pool.current('IndirectDiffuseIrradiance'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('IndirectDiffuseIrradiance');
        session.platform.renderer.setRenderTarget(null);
      });

      const ssrMat = makeFullscreenMaterial(() => {
        const geom = session.geometryMask();
        const refl = max(ssrNode.rgb, vec3(0));
        const conf = clamp(ssrNode.a, 0, 1).mul(uniforms.ssrEnabled).mul(geom);
        return vec4(refl.mul(uniforms.ssrEnabled).mul(geom), conf);
      });

      executors.set('I05_ThreeSSR', () => {
        session.clearSignalOverride('IndirectSpecularRadiance');
        session.platform.quad.material = ssrMat;
        session.platform.renderer.setRenderTarget(session.pool.current('IndirectSpecularRadiance'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('IndirectSpecularRadiance');
        session.platform.renderer.setRenderTarget(null);
      });

      // Energy-separated compose (Doc §3.4):
      //   - Direct beauty gets AO modulation only on non-emissive ambient/direct energy
      //   - Indirect diffuse GI multiplies by receiver albedo * (1 - metallic) / PI
      //   - Independent SSR specular adds on glossy/metallic surfaces without double IBL
      const composeMat = makeFullscreenMaterial(() => {
        const geom = session.geometryMask();
        const beauty = texture(beautyTarget.textures[0]!, uv()).rgb;
        const ar = texture(baseTarget.textures[0]!, uv());
        const em = texture(baseTarget.textures[2]!, uv());
        const me = texture(baseTarget.textures[3]!, uv());
        const albedo = ar.rgb;
        const roughness = ar.a;
        const metallic = em.a;
        const isEmissive = me.r;

        const ao = clamp(session.sampleSignal('AOFilteredDepth').a, 0.15, 1);
        const gi = max(session.sampleSignal('IndirectDiffuseIrradiance').rgb, vec3(0));
        const ssrSample = session.sampleSignal('IndirectSpecularRadiance');

        const aoFactor = mix(mix(float(1), ao, float(0.45)), float(1), isEmissive);
        const indirectDiffuse = gi.mul(albedo).mul(float(1).sub(metallic)).mul(1 / Math.PI);
        const specWeight = mix(float(0.08), float(1.0), metallic)
          .mul(clamp(float(1).sub(roughness.mul(0.85)), 0.05, 1));
        const indirectSpec = ssrSample.rgb.mul(specWeight);

        const total = beauty.mul(aoFactor).add(indirectDiffuse).add(indirectSpec);
        return vec4(max(total, vec3(0)).mul(geom), geom);
      });

      executors.set('I06_IndependentCompose', () => {
        session.clearSignalOverride('ClearOpaqueHDR');
        session.platform.quad.material = composeMat;
        session.platform.renderer.setRenderTarget(session.pool.current('ClearOpaqueHDR'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('ClearOpaqueHDR');
        session.platform.renderer.setRenderTarget(null);
      });

      const fogCopyMat = makeFullscreenMaterial(() =>
        vec4(max(session.sampleSignal('OpaqueFogHDR').rgb, vec3(0)), 1),
      );

      executors.set('I07_FoggedPassthrough', () => {
        session.aliasSignal('FoggedHDR', 'OpaqueFogHDR');
        session.clearSignalOverride(IND_TRAA_INPUT_SIGNAL);
        session.platform.quad.material = fogCopyMat;
        session.platform.renderer.setRenderTarget(traaInputTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      });

      const traaResolveMat = makeFullscreenMaterial(() => {
        const rawFogged = texture(traaInputTarget.textures[0]!, uv()).rgb;
        const traaColor = max(traaNode.rgb, vec3(0));
        const resolved = mix(rawFogged, traaColor, uniforms.traaEnabled);

        const accum = session.sampleSignal('TransparentAccum');
        const bgTrans = float(1).sub(clamp(accum.a, 0, 1));
        const composited = accum.rgb.add(resolved.mul(bgTrans));
        return max(vec4(composited.mul(f.exposure), 1), vec4(0));
      });

      executors.set('I08_ThreeTRAA', () => {
        session.clearSignalOverride('FinalHDR');
        session.platform.quad.material = traaResolveMat;
        session.platform.renderer.setRenderTarget(session.pool.current('FinalHDR'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('FinalHDR');
        session.platform.renderer.setRenderTarget(null);
      });

      session.onDispose(() => {
        directBeautyMat.dispose();
        velUvMat.dispose();
        velNdcMat.dispose();
        ssgiAoMat.dispose();
        ssgiGiMat.dispose();
        ssrMat.dispose();
        composeMat.dispose();
        fogCopyMat.dispose();
        traaResolveMat.dispose();
      });

      return executors;
    },
  };
}
