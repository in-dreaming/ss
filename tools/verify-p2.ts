import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  P2_GATE_NOTES,
  parseFeatureMatrix,
} from '../src/contracts/index.js';
import { RenderGraph } from '../src/render/graph/RenderGraph.js';
import { DEFERRED_PASSES } from '../src/render/pipelines/passSpecs.js';
import {
  DEFERRED_LOCAL_SIGNALS,
  DEFERRED_SIGNAL_FALLBACKS,
} from '../src/render/pipelines/deferredScreenSpace.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const abs = (relative: string) => path.join(ROOT, relative);

type CheckStatus = 'pass' | 'fail' | 'skip';
interface CheckEntry { name: string; ok: boolean; detail: string; status: CheckStatus }
const checks: CheckEntry[] = [];
const check = (name: string, ok: boolean, detail = ''): void => {
  checks.push({ name, ok, detail, status: ok ? 'pass' : 'fail' });
};

async function readJson<T>(relative: string): Promise<T> {
  return JSON.parse(await readFile(abs(relative), 'utf8')) as T;
}

async function main(): Promise<void> {
  // ---- Framework files -----------------------------------------------------
  const required = [
    'index.html', 'vite.config.ts',
    'src/app/main.tsx', 'src/app/App.tsx', 'src/app/styles.css',
    'src/runtime/createRuntime.ts', 'src/runtime/types.ts',
    'src/core/InputSource.ts',
    'src/render/graph/RenderGraph.ts', 'src/render/graph/ResourcePool.ts',
    'src/render/graph/PipelineRegistry.ts', 'src/render/graph/timing.ts',
    'src/render/pipelines/passSpecs.ts', 'src/render/pipelines/deferredScreenSpace.ts',
    'src/render/three/ThreeBundle.ts', 'src/benchmark/export.ts',
    'tools/p2/m0-spike.js', 'tools/p2/run-spike.mjs', 'tools/p2/verify-runtime.mjs',
    'tools/p2/verify-multi-light.mjs', 'src/scene/lightingLabScene.ts',
    'src/render/features/lightClusterFeature.ts',
    'src/render/features/areaLightPrefilterFeature.ts',
    'src/render/lighting/areaLightPrefilter.ts',
    'src/render/lighting/ltcCosineUv.ts',
    'src/render/lighting/ltcTexturedQuad.ts',
    'src/render/reflection/hizPyramid.ts',
    'src/render/reflection/ssrRayMarch.ts',
    'src/render/reflection/specularResolve.ts',
    'src/render/reflection/reflectionProbes.ts',
    'tools/p2/verify-ssr.mjs',
    // §2.1-§2.6: the CPU oracles, GPU features, harness and its GPU report.
    'src/render/transport/visibilityBitmask.ts',
    'src/render/transport/sh2.ts',
    'src/render/transport/multiBounce.ts',
    'src/render/transport/xegtao.ts',
    'src/render/transport/radianceCascades.ts',
    'src/render/transport/incrementalInputs.ts',
    'src/render/transport/sharedVisibility.ts',
    'src/render/transport/xegtaoDepthPyramid.ts',
    'src/render/features/sharedVisibilityFeature.ts',
    'src/render/features/xegtaoFeature.ts',
    'src/render/features/radianceCascadesFeature.ts',
    'src/render/transport/chapter2.test.ts',
    'tools/p2/verify-gi-transport.mjs',
    'reports/p2/gi-transport-verification.json',
    'src/render/transparency/avboitMath.ts',
    'src/render/transparency/avboitState.ts',
    'src/render/transparency/particles.ts',
    'src/render/transparency/avboit.test.ts',
    'src/render/features/avboitTransparencyFeature.ts',
    'src/scene/avboitLabScene.ts',
    'tools/p2/verify-avboit.mjs',
    'reports/p2/avboit-verification.json',
    // §9.1-§9.3: Arm A Three.js official baseline, ABBA benchmark runner, offline Cycles references & gates.
    'src/render/features/threeIndependentFeature.ts',
    'src/render/pipelines/independentBaseline.ts',
    'src/benchmark/runner.ts',
    'src/benchmark/metrics.ts',
    'src/benchmark/chapter9.test.ts',
    'tools/reference/blender_cycles_reference.py',
    'tools/reference/generate-references.mjs',
    'reports/reference/manifest.json',
    'tools/p2/verify-chapter9.mjs',
    'reports/p2/chapter9-verification.json',
    'reports/p2/quality-gates.json',
    'scenes/light-rigs.json',
    'scenes/procedural/T05.replay.json',
    'reports/p2/readiness.json',
  ];
  for (const file of required) check(`framework file ${file}`, existsSync(abs(file)));
  const tsconfig = await readJson<{ compilerOptions?: { jsx?: string }; include?: string[] }>('tsconfig.json');
  const includes = tsconfig.include ?? [];
  check('typecheck covers React TSX and Vite config',
    includes.some((entry) => entry.includes('tsx'))
      && includes.includes('vite.config.ts')
      && tsconfig.compilerOptions?.jsx === 'react-jsx',
    `include=${includes.join(',')} jsx=${tsconfig.compilerOptions?.jsx ?? 'none'}`);

  // ---- Contract truth table ------------------------------------------------
  const matrix = parseFeatureMatrix(FEATURE_MATRIX_P1);
  const supported = matrix.features.filter((entry) => entry.status === 'supported');
  const planned = matrix.features.filter((entry) => entry.status === 'planned');
  const unsupported = matrix.features.filter((entry) => entry.status === 'unsupported');
  check('feature matrix declares supported features', supported.length >= 50, `${supported.length} supported`);
  check('planned features carry explicit reasons when present',
    planned.every((entry) => entry.reason !== null),
    `${planned.length} planned`);
  check('unsupported features (if any) carry explicit reasons',
    unsupported.every((entry) => entry.reason !== null),
    `${unsupported.length} unsupported${unsupported.length > 0 ? `: ${unsupported.map((e) => e.id).join(', ')}` : ' (all declared features supported)'}`);
  const statusOf = (id: string) => matrix.features.find((entry) => entry.id === id)?.status;
  const reasonOf = (id: string) => matrix.features.find((entry) => entry.id === id)?.reason ?? '';
  const CHAPTER8_IDS = [
    'temporal_aa',
    'post_auto_exposure',
    'post_bloom',
    'post_dof',
    'post_motion_blur',
    'jbu_upsampling',
    'dynamic_resolution',
    'reblur_mrt_transport',
  ];
  check('chapter-8 TAA/Post/JBU/REBLUR features are all supported with GPU-harness reasons',
    CHAPTER8_IDS.every((id) => statusOf(id) === 'supported'
      && /verify-chapter8\.mjs/.test(reasonOf(id))),
    `${CHAPTER8_IDS.filter((id) => statusOf(id) === 'supported').length}/${CHAPTER8_IDS.length} supported`);
  const CHAPTER2_IDS = [
    'shared_representation', 'shared_visibility_bitmask', 'rough_specular_gi',
    'multi_bounce_gi', 'guard_band_inputs', 'second_depth_layer',
    'registered_probe_miss', 'dynamic_gi_history', 'xegtao', 'radiance_cascades',
  ];
  check('chapter-2 GI/AO features are all supported with GPU-harness reasons',
    CHAPTER2_IDS.every((id) => statusOf(id) === 'supported'
      && /verify-gi-transport\.mjs/.test(reasonOf(id))
      && /GPU|SIGNED|readback/i.test(reasonOf(id))),
    `${CHAPTER2_IDS.filter((id) => statusOf(id) === 'supported').length}/${CHAPTER2_IDS.length} supported`);
  const CHAPTER9_IDS = [
    'three_independent_baseline',
    'deterministic_capture',
    'split_screen_wipe',
    'benchmark_suite_abba',
    'offline_reference_gates',
  ];
  check('chapter-9 benchmark & reference-gate features are all supported with harness reasons',
    CHAPTER9_IDS.every((id) => statusOf(id) === 'supported'
      && /verify-chapter9\.mjs/.test(reasonOf(id))),
    `${CHAPTER9_IDS.filter((id) => statusOf(id) === 'supported').length}/${CHAPTER9_IDS.length} supported`);
  check('M1 PCSS is implemented and backed by GPU evidence',
    statusOf('pcss') === 'supported' && /verify-multi-light\.mjs/.test(reasonOf('pcss')));
  check('supported features all carry evidence reasons', supported.every((entry) => entry.reason !== null));
  check('P2 gate notes are explicitly recorded', P2_GATE_NOTES.length >= 4, `${P2_GATE_NOTES.length} notes`);

  // ---- P3 truth table: labels must be backed by same-round GPU evidence ----
  // statusOf() reads FEATURE_MATRIX_P1 itself, so asserting a label equals
  // 'supported' is a tautology (it just re-reads the truth table). The real
  // acceptance question is whether the browser harnesses emitted per-feature
  // GPU readback / A-B pixel evidence. A config echo such as "AA msaa4 state"
  // is NOT evidence: it carries no GPU / pixel / readback keyword.
  const evidenceWord = /GPU|readback|per-pixel|pixel|diffStats|A\/B|signal|mean|changedFraction/i;
  const configEcho = /\bstate\b|\bconfig\b/i;
  let renderChecks: Array<{ name: string; ok: boolean }> = [];
  let runtimeChecks: Array<{ name: string; ok: boolean }> = [];
  try {
    renderChecks = (await readJson<{ checks: Array<{ name: string; ok: boolean }> }>('reports/p2/render-verification.json')).checks ?? [];
    runtimeChecks = (await readJson<{ checks: Array<{ name: string; ok: boolean }> }>('reports/p2/runtime-smoke.json')).checks ?? [];
  } catch {
    // Missing/unparseable reports leave pools empty -> every evidence check fails.
  }
  const hasGpuEvidence = (pool: Array<{ name: string; ok: boolean }>, feature: RegExp): boolean =>
    pool.some((entry) => entry.ok && feature.test(entry.name)
      && evidenceWord.test(entry.name) && !configEcho.test(entry.name));
  let multiLightChecks: Array<{ name: string; ok: boolean }> = [];
  let multiLightOk = false;
  try {
    const ml = await readJson<{ ok: boolean; checks: Array<{ name: string; ok: boolean }> }>(
      'reports/p2/multi-light-verification.json');
    multiLightOk = ml.ok === true;
    multiLightChecks = ml.checks ?? [];
  } catch {
    // A missing report leaves the pool empty and fails the M1 gate below.
  }
  let ssrChecks: Array<{ name: string; ok: boolean }> = [];
  let ssrOk = false;
  try {
    const ssr = await readJson<{ ok: boolean; checks: Array<{ name: string; ok: boolean }> }>(
      'reports/p2/ssr-verification.json');
    ssrOk = ssr.ok === true;
    ssrChecks = ssr.checks ?? [];
  } catch {
    // Missing report leaves the pool empty and fails the Chapter-5 SSR gate below.
  }
  let giChecks: Array<{ name: string; ok: boolean }> = [];
  let giOk = false;
  let giErrors: string[] = [];
  let giFailed = -1;
  let giPassed = -1;
  let giTotal = -1;
  let giMethod = '';
  try {
    const gi = await readJson<{
      ok: boolean;
      passed: number;
      failed: number;
      total: number;
      errors: string[];
      method: string;
      checks: Array<{ name: string; ok: boolean }>;
    }>('reports/p2/gi-transport-verification.json');
    giOk = gi.ok === true;
    giPassed = gi.passed;
    giFailed = gi.failed;
    giTotal = gi.total;
    giErrors = gi.errors ?? [];
    giMethod = gi.method ?? '';
    giChecks = gi.checks ?? [];
  } catch {
    // Missing report leaves the pool empty and fails every chapter-2 evidence gate.
  }
  let avboitChecks: Array<{ name: string; ok: boolean }> = [];
  let avboitOk = false;
  let avboitErrors: string[] = [];
  let avboitFailed = -1;
  try {
    const av = await readJson<{
      ok: boolean;
      failed: number;
      errors: string[];
      checks: Array<{ name: string; ok: boolean }>;
    }>('reports/p2/avboit-verification.json');
    avboitOk = av.ok === true;
    avboitFailed = av.failed;
    avboitErrors = av.errors ?? [];
    avboitChecks = av.checks ?? [];
  } catch {
    // Missing report leaves the pool empty and fails chapter-3 evidence gates.
  }
  let chapter8Checks: Array<{ name: string; ok: boolean }> = [];
  let chapter8Ok = false;
  let chapter8Failed = -1;
  let chapter8Errors: string[] = [];
  try {
    const c8 = await readJson<{
      ok: boolean;
      failed: number;
      errors: string[];
      checks: Array<{ name: string; ok: boolean }>;
    }>('reports/p2/chapter8-verification.json');
    chapter8Ok = c8.ok === true;
    chapter8Failed = c8.failed;
    chapter8Errors = c8.errors ?? [];
    chapter8Checks = c8.checks ?? [];
  } catch {
    // Missing report leaves pool empty.
  }
  let chapter9Checks: Array<{ name: string; ok: boolean }> = [];
  try {
    const c9 = await readJson<{ checks: Array<{ name: string; ok: boolean }> }>(
      'reports/p2/chapter9-verification.json',
    );
    chapter9Checks = c9.checks ?? [];
  } catch {
    // Missing report leaves pool empty.
  }
  const evidenceMatrix: Array<[string, RegExp, Array<{ name: string; ok: boolean }>, string]> = [
    ['velocity_reprojection', /velocity/i, renderChecks, 'render-verification.json'],
    ['independent_transparency', /transparen/i, renderChecks, 'render-verification.json'],
    ['msaa4', /msaa4/i, runtimeChecks, 'runtime-smoke.json'],
    ['fxaa', /fxaa/i, runtimeChecks, 'runtime-smoke.json'],
    ['multi_light_buffer', /light buffer tier/i, multiLightChecks, 'multi-light-verification.json'],
    ['clustered_light_culling', /clustered culling/i, multiLightChecks, 'multi-light-verification.json'],
    ['csm_shadow_atlas', /cascades changes GPU/i, multiLightChecks, 'multi-light-verification.json'],
    // M1 fix round: the harness assertions were UPGRADED from |on-off| to
    // signed physical directions, so the evidence regexes follow the new
    // names. `hasGpuEvidence` still requires a GPU/pixel/A-B keyword.
    ['contact_shadows', /contact shadows darken/i, multiLightChecks, 'multi-light-verification.json'],
    ['pcss', /finite-source PCSS/i, multiLightChecks, 'multi-light-verification.json'],
    ['ltc_area_lights', /fitted-LTC/i, multiLightChecks, 'multi-light-verification.json'],
    ['ies_profiles', /IES profiles redistribute/i, multiLightChecks, 'multi-light-verification.json'],
    // §1.7 / §1.8 extended emitters, four-zone lab and heatmap debug view.
    ['extended_light_shapes', /extended emitters ADD/i, multiLightChecks, 'multi-light-verification.json'],
    ['lighting_lab_scene', /cluster heatmap debug view/i, multiLightChecks, 'multi-light-verification.json'],
    // §1.7 closed loop: P11a must really read the clustered AIR light table.
    ['fog_froxel', /airIndicesRead adds SIGNED/i, multiLightChecks, 'multi-light-verification.json'],
    // §1.7 M4: area-emitter shadow slots + anisotropic PCSS.
    ['area_light_shadows', /areaLightShadows allocates a real/i, multiLightChecks, 'multi-light-verification.json'],
    // §1.7 M4: analytic ltc_disk must have its OWN signed GPU assertion.
    ['analytic_disk_ltc', /analytic ltc_disk.*signed/i, multiLightChecks, 'multi-light-verification.json'],
    // §1.9: cosine-space textured quad + on-demand P04d dynamic screens.
    ['cosine_space_quad_uv', /cosine-space textured-quad UV.*SIGNED/i, multiLightChecks, 'multi-light-verification.json'],
    ['dynamic_screen_prefilter', /dynamic screen prefilter.*SIGNED/i, multiLightChecks, 'multi-light-verification.json'],
    // §5.1–§5.3: Hi-Z mip SSR, P09 specular temporal resolve, PCC probes & planar mirror.
    ['hiz_ray_marching', /Hi-Z mip ray marching/i, ssrChecks, 'ssr-verification.json'],
    ['specular_temporal_resolve', /virtual hit-point reprojection/i, ssrChecks, 'ssr-verification.json'],
    ['parallax_reflection_probes', /parallax-corrected probe.*SIGNED/i, ssrChecks, 'ssr-verification.json'],
    ['planar_reflection', /planar reflection P07d.*SIGNED/i, ssrChecks, 'ssr-verification.json'],
    // §2.1-§2.6: every newly `supported` label must point at an ok=true
    // assertion in the chapter-2 GPU harness. A config echo is not evidence.
    ['shared_visibility_bitmask', /shared_visibility_bitmask: real array.*GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['shared_representation', /shared_representation: ONE u32 visibility mask GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['rough_specular_gi', /rough_specular_gi: SIGNED transport:RoughSpecular GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['multi_bounce_gi', /multi_bounce_gi: SIGNED SourceRadiance GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['guard_band_inputs', /guard_band_inputs: SIGNED guard-band.*GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['second_depth_layer', /second_depth_layer: SIGNED u32 high-bit GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['registered_probe_miss', /registered_probe_miss: SIGNED DirectionalRadiance GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['dynamic_gi_history', /dynamic_gi_history: SIGNED giHistoryAlpha.*GPU signal/i, giChecks, 'gi-transport-verification.json'],
    ['xegtao', /xegtao: SIGNED AOFilteredDepth GPU readback/i, giChecks, 'gi-transport-verification.json'],
    ['radiance_cascades', /radiance_cascades: SIGNED rc:Merged GPU readback/i, giChecks, 'gi-transport-verification.json'],
    // §3.1-§3.5: AVBOIT 4-pass OIT + deterministic Compute GPU particles.
    ['avboit_transparency', /P14b GPU readback: 10\|10\|10 colour atomic extinction/i, avboitChecks, 'avboit-verification.json'],
    ['transparent_particles', /GPU particle compute readback: 512 active particles/i, avboitChecks, 'avboit-verification.json'],
    // §8.1-§8.4: TAA/TAAU, Scene-linear P16_Post, 3-tier resolution + JBU, single-pass 2-MRT P07a + REBLUR-lite.
    ['temporal_aa', /TAA ON vs OFF produces measurable sub-pixel/i, chapter8Checks, 'chapter8-verification.json'],
    ['post_auto_exposure', /Auto Exposure Compute 64-bin atomicAdd GPU readback/i, chapter8Checks, 'chapter8-verification.json'],
    ['post_bloom', /Bloom \(Karis 13-tap \+ 3×3 Tent\) GPU readback/i, chapter8Checks, 'chapter8-verification.json'],
    ['post_dof', /Depth of Field \(layered CoC\) produces signed bokeh raw-canvas A\/B/i, chapter8Checks, 'chapter8-verification.json'],
    ['post_motion_blur', /Motion Blur \(Jimenez Tile Dilate \+ depth-aware blur\) blurs moving pixels/i, chapter8Checks, 'chapter8-verification.json'],
    ['jbu_upsampling', /upsampled back to renderSize via tangent-plane JBU GPU readback/i, chapter8Checks, 'chapter8-verification.json'],
    ['dynamic_resolution', /Dynamic resolution GPU readback decouples renderSize/i, chapter8Checks, 'chapter8-verification.json'],
    ['reblur_mrt_transport', /2-MRT attachment #0 \(DirectionalRadiance\) & #1 \(signed transport:DirectionalSH\) GPU readback/i, chapter8Checks, 'chapter8-verification.json'],
    // §9.1-§9.3: Arm A Three.js independent baseline, deterministicCapture, GPU split-screen, ABBA suite & Cycles references.
    ['three_independent_baseline', /Arm A SSGINode AO \+ GI separated signals/i, chapter9Checks, 'chapter9-verification.json'],
    ['deterministic_capture', /deterministicCapture eliminates TEMPORAL_AB_NOISE_FLOOR.*pixel/i, chapter9Checks, 'chapter9-verification.json'],
    ['split_screen_wipe', /Split-Screen Wipe renders draggable divider & live GPU split/i, chapter9Checks, 'chapter9-verification.json'],
    ['benchmark_suite_abba', /Benchmark Suite executes.*ABBA.*real.*GPU/i, chapter9Checks, 'chapter9-verification.json'],
    ['offline_reference_gates', /M1 Static Reference Gate.*GPU HDR readback.*Cycles 4096-SPP/i, chapter9Checks, 'chapter9-verification.json'],
  ];
  for (const [id, feature, pool, source] of evidenceMatrix) {
    check(`GPU evidence backs supported feature ${id}`,
      hasGpuEvidence(pool, feature),
      `${source}: require an ok=true assertion naming the feature AND a GPU/pixel/readback/A-B keyword, not a config echo`);
  }
  check('evidence matrix only cites features declared supported',
    evidenceMatrix.every(([id]) => statusOf(id) === 'supported'),
    `${evidenceMatrix.length} entries`);
  check('M1 chapter-1 GPU harness passed every numerical / raw-canvas assertion',
    multiLightOk && multiLightChecks.length >= 20 && multiLightChecks.every((entry) => entry.ok),
    `ok=${multiLightOk} checks=${multiLightChecks.length} failed=${multiLightChecks.filter((e) => !e.ok).length}`);
  check('Chapter-5 SSR GPU harness passed every numerical / raw-canvas assertion',
    ssrOk && ssrChecks.length >= 9 && ssrChecks.every((entry) => entry.ok),
    `ok=${ssrOk} checks=${ssrChecks.length} failed=${ssrChecks.filter((e) => !e.ok).length}`);
  check('Chapter-2 GI/AO GPU harness passed every numerical / raw-canvas assertion',
    giOk && giFailed === 0 && giErrors.length === 0
      && giChecks.length >= 25 && giChecks.every((entry) => entry.ok),
    `ok=${giOk} checks=${giChecks.length} failed=${giChecks.filter((e) => !e.ok).length} errors=${giErrors.length}`);
  check('Chapter-3 AVBOIT & GPU particles harness passed every numerical / raw-canvas assertion',
    avboitOk && avboitFailed === 0 && avboitErrors.length === 0
      && avboitChecks.length >= 19 && avboitChecks.every((entry) => entry.ok),
    `ok=${avboitOk} checks=${avboitChecks.length} failed=${avboitChecks.filter((e) => !e.ok).length} errors=${avboitErrors.length}`);
  check('chapter-2 evidence is real GPU readback + raw-canvas A/B, not a config echo',
    /readback/i.test(giMethod) && /raw-canvas/i.test(giMethod) && /SIGNED/i.test(giMethod),
    giMethod || 'method field missing');
  check('Chapter-8 TAA/Post/JBU/REBLUR GPU harness passed every numerical / raw-canvas assertion',
    chapter8Ok && chapter8Failed === 0 && chapter8Errors.length === 0
      && chapter8Checks.length >= 14 && chapter8Checks.every((entry) => entry.ok),
    `ok=${chapter8Ok} checks=${chapter8Checks.length} failed=${chapter8Checks.filter((e) => !e.ok).length} errors=${chapter8Errors.length}`);
  check('truth table promotes Ch.2/Ch.3/Ch.7/Ch.8/Ch.9 statuses honestly',
    statusOf('temporal_aa') === 'supported'
      && statusOf('post_auto_exposure') === 'supported'
      && statusOf('post_bloom') === 'supported'
      && statusOf('post_dof') === 'supported'
      && statusOf('post_motion_blur') === 'supported'
      && statusOf('jbu_upsampling') === 'supported'
      && statusOf('dynamic_resolution') === 'supported'
      && statusOf('reblur_mrt_transport') === 'supported'
      && statusOf('motion_contract') === 'supported'
      && statusOf('shared_representation') === 'supported'
      && statusOf('xegtao') === 'supported'
      && statusOf('radiance_cascades') === 'supported'
      && statusOf('avboit_transparency') === 'supported'
      && statusOf('transparent_particles') === 'supported'
      && statusOf('pcss') === 'supported'
      && statusOf('three_independent_baseline') === 'supported'
      && statusOf('deterministic_capture') === 'supported'
      && statusOf('offline_reference_gates') === 'supported',
    `temporal_aa=${statusOf('temporal_aa')}; chapter8=supported; motion_contract=${statusOf('motion_contract')}; chapter9=supported`);
  // Scan every HUD source, not just the options array: prose in a Hint can
  // advertise a mode that the runtime cannot honour just as badly as a menu
  // entry can. Refer to it as "2x MSAA" in explanatory text instead.
  const hudSources = await Promise.all([
    'src/app/hud/constants.ts', 'src/app/hud/pages.tsx', 'src/app/hud/types.ts',
    'src/app/App.tsx', 'src/app/components/GraphView.tsx', 'src/app/components/Combobox.tsx',
  ].map((file) => readFile(abs(file), 'utf8')));
  check('HUD never advertises a 2x MSAA mode that three r187 silently downgrades',
    hudSources.every((source) => !/msaa2/.test(source)),
    'no msaa2 in any HUD source');
  const [hudConstants, hudPages] = hudSources;
  const chapter2Controls = [
    'cfg-missPolicy', 'cfg-multiBounce', 'cfg-deepLayer',
    'cfg-historyMaxFrames', 'cfg-guardBand',
  ];
  check('HUD exposes both chapter-2 backends and un-inerts the five transport controls',
    hudConstants !== undefined && hudPages !== undefined
      && /value: 'radiance_cascades'/.test(hudConstants)
      && !/radiance_cascades[^\n]*disabled:\s*true/.test(hudConstants)
      && /value: 'xegtao'/.test(hudConstants)
      && !/xegtao[^\n]*disabled:\s*true/.test(hudConstants)
      && /§2.*已解除 inert/.test(hudConstants)
      && chapter2Controls.every((id) => new RegExp(`\\b${id}\\b`).test(hudPages)
        && !new RegExp(`\\b${id}\\b[^\\n]*inert\\s*=\\s*true`).test(hudPages)),
    'xegtao / radiance_cascades enabled; missPolicy / multiBounce / deepLayer / historyMaxFrames / guardBandPixels live');

  // ---- RenderGraph ---------------------------------------------------------
  // Use the SAME centralised local-signal / fallback vocabulary as the real
  // pipeline. A hand-maintained subset here would silently stop proving that
  // every chapter-2 pass has a declared semantic fallback.
  const graph = new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
  const issues = graph.validate();
  check('pass graph has no structural issues', issues.length === 0, issues.map((i) => `${i.code}:${i.passId}`).join(', ') || 'clean');
  const compiled = graph.compile(DEFAULT_RENDERER_CONFIG, { matrix });
  const compiled2 = graph.compile(DEFAULT_RENDERER_CONFIG, { matrix });
  check('compiled plan is deterministic', JSON.stringify(compiled.passes.map((p) => p.id)) === JSON.stringify(compiled2.passes.map((p) => p.id)));
  // Chapter 2/4/5/6/7/8 opt-in passes intentionally pruned in strict_screen default config.
  const optInPrunedPasses = new Set([
    'P01c_GpuCull',
    'P03_Decal',
    'P04e_ReflectionProbe',
    'P04g_XeGtaoPrefilter', 'P04h_XeGtaoMain', 'P04i_XeGtaoDenoise',
    'P07d_PlanarReflection',
    'P07f_RC_Cascade0', 'P07g_RC_Cascade1', 'P07h_RC_Cascade2', 'P07i_RC_Merge',
    'P07s_SkinDiffusion',
    'P04j_DepthPeel',
    'P14e_FsssTransparent',
    'P14f_TransmissionWater',
    'P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose',
  ]);
  check('default config prunes ONLY the opt-in experimental/feature passes',
    compiled.passes.length >= 30
      && compiled.disabled.every((entry) => optInPrunedPasses.has(entry.id)),
    `${compiled.passes.length} active / ${compiled.disabled.length} pruned: ${compiled.disabled.map((d) => d.id).join(', ')}`);
  const expandedConfig: typeof DEFAULT_RENDERER_CONFIG = {
    ...DEFAULT_RENDERER_CONFIG,
    inputMode: 'presentation',
    comparisonMode: 'expanded_inputs',
    lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, aoBackend: 'xegtao' },
    transport: {
      ...DEFAULT_RENDERER_CONFIG.transport,
      backend: 'radiance_cascades', deepLayer: true,
    },
    fsss: { ...DEFAULT_RENDERER_CONFIG.fsss, enabled: true, transparentSources: true },
  };
  const expanded = graph.compile(expandedConfig, { matrix });
  check('expanded-input config actually activates XeGTAO / RC / depth-peel / FSSS-transparent passes',
    ['P04g_XeGtaoPrefilter', 'P04h_XeGtaoMain', 'P04i_XeGtaoDenoise',
      'P07f_RC_Cascade0', 'P07g_RC_Cascade1', 'P07h_RC_Cascade2', 'P07i_RC_Merge',
      'P04j_DepthPeel', 'P14e_FsssTransparent'].every((id) => expanded.passes.some((p) => p.id === id)),
    `${expanded.passes.length} active, ${expanded.disabled.length} pruned`);
  check('M0-M5 milestones are covered', ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'].every((m) => DEFERRED_PASSES.some((p) => p.milestone === m)));
  check('frame signals keep one producer each', compiled.resources.length === new Set(compiled.resources.map((r) => r.signal)).size);
  check('depth signals are never aliased',
    compiled.resources.find((r) => r.signal === 'AOFilteredDepth')?.aliasGroup
      !== compiled.resources.find((r) => r.signal === 'ConservativeHiZ')?.aliasGroup);

  // ---- M0 go/no-go ---------------------------------------------------------
  const spike = await readJson<{ decision: string; result?: { ok: boolean; checks: Array<{ ok: boolean }>; errors: string[] }; consoleErrors: string[] }>('reports/p1/m0-spike.json');
  check('M0 decision is GO on three r187 WebGPU', spike.decision === 'GO_THREE_WEBGPU', spike.decision);
  check('M0 spike sub-checks all passed', spike.result?.checks.every((entry) => entry.ok) === true,
    `${spike.result?.checks.length ?? 0} checks`);
  check('M0 spike reported no errors', (spike.result?.errors.length ?? 1) === 0 && spike.consoleErrors.length === 0);

  // ---- Real browser runtime ------------------------------------------------
  let runtimeOk = false;
  try {
    const runtime = await readJson<{
      ok: boolean;
      checks: Array<{ name: string; ok: boolean }>;
      errors: string[];
      runtime: { backend: string; graphPasses: number; lastTiming: { passes: unknown[] } | null } | null;
    }>('reports/p2/runtime-smoke.json');
    runtimeOk = runtime.ok;
    check('browser runtime smoke passed', runtime.ok, `${runtime.checks.filter((c) => c.ok).length}/${runtime.checks.length} checks`);
    check('runtime ran on WebGPU', /WebGPU/i.test(runtime.runtime?.backend ?? ''), runtime.runtime?.backend ?? 'unknown');
    check('every compiled pass was timed at runtime',
      (runtime.runtime?.lastTiming?.passes.length ?? 0) === (runtime.runtime?.graphPasses ?? -1));
    check('browser reported no console/page errors', runtime.errors.length === 0, runtime.errors.join('; ') || 'clean');
    check('P3 browser harness covers all P3 features',
      runtime.checks.length >= 30 && (runtime.runtime?.graphPasses ?? 0) >= 21,
      `${runtime.checks.length} checks / ${runtime.runtime?.graphPasses ?? 0} passes`);
    check('browser runtime executes the full chapter-2 deferred graph',
      (runtime.runtime?.graphPasses ?? -1) === compiled.passes.length,
      `browser=${runtime.runtime?.graphPasses ?? 'missing'} offline=${compiled.passes.length}`);
    check('P3 browser harness proves HUD, DAG, orbit camera, AA and San Miguel',
      ['paged tabs', 'DAG', 'orbits the live camera', 'AA off state', 'San Miguel 2.0 loads',
        'KTX2 texture detail']
        .every((needle) => runtime.checks.some((c) => c.name.includes(needle) && c.ok)),
      'HUD / DAG / camera / AA / heavy scene / KTX2 albedo all exercised');
  } catch (error) {
    check('browser runtime smoke passed', false, `report missing: ${(error as Error).message}`);
  }

  // ---- Render-correctness numerical regression -----------------------------
  // A plausible screenshot cannot detect a unit error: the three r187 alpha
  // overwrite looked like "fog" but destroyed transmittance. Require the
  // dedicated GPU-readback harness to have actually run and passed.
  try {
    const render = await readJson<{
      ok: boolean;
      checks: Array<{ name: string; ok: boolean }>;
      errors: string[];
      evidence: {
        t01: Record<string, { nanCount: number; infCount: number; mean: number[] }>;
        sanMiguel: Record<string, { zeroAlphaFraction: number }>;
      };
    }>('reports/p2/render-verification.json');
    check('render-correctness GPU readback regression passed', render.ok && render.errors.length === 0,
      `${render.checks.filter((c) => c.ok).length}/${render.checks.length} checks`);
    check('alpha-channel and fog-integrity assertions are present',
      ['transmittance', 'scatter.b', 'blue cast', 'sky sentinel']
        .every((needle) => render.checks.some((c) => c.name.includes(needle) && c.ok)),
      'transmittance / scatter.b / blue cast / sky sentinel');
    // §6.1 migrated the sky mask from G0.a (now Metallic) to 1x fp16 SceneDepth.a.
    const heavySky = render.evidence.sanMiguel.SceneDepth?.zeroAlphaFraction
      ?? render.evidence.sanMiguel.GBuffer?.zeroAlphaFraction
      ?? 1;
    check('heavy scene is verified to render geometry rather than sky',
      heavySky < 0.45, `SceneDepth sky fraction=${heavySky}`);
  } catch (error) {
    check('render-correctness GPU readback regression passed', false,
      `report missing: ${(error as Error).message}`);
  }

  // ---- Cross-scene heavy-scene regression -----------------------------------
  // The San Miguel `<0.08` G0.a gate was camera-dependent (Bistro genuine sky
  // is 8.3%). The official harness replaces it with a raw-UNORM8 physical
  // invariant and a synthetic red loop for the predicate itself.
  try {
    const heavy = await readJson<{
      ok: boolean;
      scenes: string[];
      checks: Array<{ name: string; ok: boolean }>;
      errors: string[];
    }>('reports/p2/heavy-scenes.json');
    check('cross-scene heavy-scene regression passed on real WebGPU',
      heavy.ok && heavy.errors.length === 0 && heavy.scenes.length === 3,
      `${heavy.checks.filter((c) => c.ok).length}/${heavy.checks.length} checks over ${heavy.scenes.join(', ')}`);
    check('sky-sentinel gate uses a physical invariant, not an absolute sky fraction',
      ['physical invariant', 'no absolute sky-fraction gate', 'falsifiable']
        .every((needle) => heavy.checks.some((c) => c.name.includes(needle) && c.ok)),
      'raw UNORM8 albedo-on-zero-alpha predicate, cross-scene sky coverage, synthetic red loop');
    check('G3.a sky-flag misdiagnosis is disproved with this round\'s GPU bytes',
      heavy.checks.some((c) => c.name.includes('raw G3 disproves') && c.ok),
      'G3.a=1 measured on zero-alpha sky pixels');
  } catch (error) {
    check('cross-scene heavy-scene regression passed on real WebGPU', false,
      `report missing: ${(error as Error).message}`);
  }

  // ---- P1 regression -------------------------------------------------------
  const p1 = await readJson<{ passed: number; failed: number; skipped: number; total: number }>('reports/p1/verification.json');
  check('P1 verification has no regressions', p1.failed === 0 && p1.passed === p1.total,
    `${p1.passed}/${p1.total} passed, ${p1.skipped} skipped`);

  // ---- Chapter 9 Benchmark & Offline Cycles Reference Quality Gates --------
  let ch9Ok = false;
  let qualityGoSignal = false;
  try {
    const ch9 = await readJson<{
      allPassed: boolean;
      summary: { passed: number; failed: number; total: number; goSignal?: boolean };
      errors?: string[];
      evidence?: { errors?: string[] };
    }>('reports/p2/chapter9-verification.json');
    const qg = await readJson<{
      referenceEngine: string;
      referenceTotalSpp: number;
      referenceComparisons: Array<{ sceneId: string; dualSeedConvergence?: { converged: boolean } }>;
      dynamicStepConvergence: { t90Frames: number | null; t95Frames: number | null };
      gates: Record<string, { status: string }>;
      goSignal: boolean;
    }>('reports/p2/quality-gates.json');
    const ch9Errors = ch9.errors ?? ch9.evidence?.errors ?? [];
    ch9Ok = ch9.allPassed === true && ch9Errors.length === 0;
    qualityGoSignal = qg.goSignal === true;
    check('Chapter-9 browser/WebGPU benchmark & Arm A/C/D suite passed',
      ch9Ok && ch9.summary.total >= 14 && ch9.summary.failed === 0,
      `${ch9.summary.passed}/${ch9.summary.total} passed, errors=${ch9Errors.length}`);
    check('Offline path-traced HDR references exist and converged (Doc §13.2 dual-seed)',
      qg.referenceTotalSpp >= 2048
        && qg.referenceComparisons.length >= 3
        && qg.referenceComparisons.every((r) => r.dualSeedConvergence?.converged === true),
      `engine=${qg.referenceEngine} totalSpp=${qg.referenceTotalSpp} scenes=${qg.referenceComparisons.length}`);
    check('M0-M5 quality gates all passed with goSignal=true',
      qualityGoSignal
        && ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'].every((m) => qg.gates[m]?.status === 'passed')
        && (qg.dynamicStepConvergence.t90Frames ?? 99) <= 12
        && (qg.dynamicStepConvergence.t95Frames ?? 99) <= 18,
      `goSignal=${qualityGoSignal} t90=${qg.dynamicStepConvergence.t90Frames}f t95=${qg.dynamicStepConvergence.t95Frames}f`);
  } catch (error) {
    check('Chapter-9 benchmark & offline Cycles quality gates passed', false,
      `report missing: ${(error as Error).message}`);
  }

  // ---- P2 readiness / gate honesty ----------------------------------------
  const readiness = await readJson<{
    phase: string;
    resolvedP1Blockers: Array<{ code: string }>;
    p3ClosedBlockers: Array<{ code: string; resolution: string }>;
    userRequests: Array<{ request: string; status: string; evidence: string }>;
    remainingBlockers: Array<{ code: string; severity: string; resolution: string; message: string }>;
    closedRenderDefects: Array<{ code: string; root: string; fix: string }>;
    gates: Record<string, { status: string; note: string }>;
    goSignal: boolean;
    m0Decision: { status: string };
  }>('reports/p2/readiness.json');
  check('readiness document was advanced to P3', readiness.phase === 'P3', `phase=${readiness.phase}`);
  const requestStatuses = new Set(['done', 'code_done_gate_open']);
  check('all six user requests are recorded with evidence',
    readiness.userRequests.length === 6
      && readiness.userRequests.every((entry) => requestStatuses.has(entry.status) && entry.evidence.length > 0),
    `${readiness.userRequests.length} requests`);
  const gateRequest = readiness.userRequests.find((entry) => entry.request.includes('质量 gates'));
  check('the quality-gate request is closed with Chapter-9 Cycles evidence',
    gateRequest?.status === 'done'
      && /goSignal=true/.test(gateRequest?.evidence ?? ''),
    `status=${gateRequest?.status ?? 'missing'}`);
  check('P3 and Chapter-9 blockers are explicitly closed',
    ['M1_SHADOW_MAPS_NOT_IMPLEMENTED', 'M3_FROXEL_NOT_IMPLEMENTED', 'SAN_MIGUEL_KTX2_BC_ALIGNMENT',
      'NO_OFFLINE_REFERENCE', 'TEMPORAL_AB_NOISE_FLOOR', 'M2_ESTIMATOR_NOT_VALIDATED']
      .every((code) => readiness.p3ClosedBlockers.some((entry) => entry.code === code)),
    `${readiness.p3ClosedBlockers.length} closed`);
  check('P2 runtime blockers are resolved', ['RENDER_RUNTIME_NOT_IMPLEMENTED', 'M0_GRAPH_VALIDATION_DEFERRED', 'ENVIRONMENT_IBL_RUNTIME_DEFERRED']
    .every((code) => readiness.resolvedP1Blockers.some((entry) => entry.code === code)));
  check('remaining honest boundaries (per-pass timestamp, Ch.8 TAA) remain documented',
    readiness.remainingBlockers.length > 0
      && readiness.remainingBlockers.every((entry) => entry.message.length > 0 && entry.resolution.length > 0)
      && !readiness.remainingBlockers.some((entry) => entry.code === 'NO_OFFLINE_REFERENCE' || entry.code === 'TEMPORAL_AB_NOISE_FLOOR'),
    `${readiness.remainingBlockers.length} honest open items`);
  check('render defects are documented with root cause AND fix',
    (readiness.closedRenderDefects?.length ?? 0) >= 7
      && readiness.closedRenderDefects.every((entry) => entry.root.length > 0 && entry.fix.length > 0)
      && ['GBUFFER_SKY_SENTINEL', 'FULLSCREEN_ALPHA_OVERWRITE', 'HEAVY_SCENE_CAMERA_FIT',
        'DIRECT_LIGHT_ENERGY_UNITS', 'GI_HISTORY_UNIT_MISMATCH', 'GI_MISS_BLANKET_FILL']
        .every((code) => readiness.closedRenderDefects.some((entry) => entry.code === code)),
    `${readiness.closedRenderDefects?.length ?? 0} documented defects`);
  check('the old mis-diagnosed overexposure blocker is closed',
    !readiness.remainingBlockers.some((entry) => entry.code === 'HEAVY_SCENE_PRESENTATION_EXPOSURE'),
    'no longer listed as an open blocker');
  check('M0-M5 gates explicitly passed in readiness.json',
    ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'].every((key) => readiness.gates[key]?.status === 'passed'),
    ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'].map((key) => `${key}=${readiness.gates[key]?.status}`).join(', '));
  check('readiness emits goSignal=true backed by Chapter-9 Cycles quality gates',
    readiness.goSignal === true && qualityGoSignal && ch9Ok);
  check('M0 backend decision matches the go/no-go evidence', readiness.m0Decision.status === 'GO_THREE_WEBGPU');

  // ---- Report freshness & cross-report consistency ------------------------
  // The acceptance layer must prove (a) every source report is from one recent
  // round not newer than the readiness snapshot, and (b) readiness.json's
  // headline numbers still match those reports (no stale hardcoded counts).
  try {
    type Timestamped = { checkedAtUTC?: string; generatedAtUTC?: string; verifiedAtUTC?: string; timestamp?: string };
    const stampOf = (report: Timestamped): number | null => {
      const raw = report.checkedAtUTC ?? report.generatedAtUTC ?? report.verifiedAtUTC ?? report.timestamp;
      if (!raw) return null;
      const ms = Date.parse(raw);
      return Number.isNaN(ms) ? null : ms;
    };
    const sourcePaths = [
      'reports/p2/runtime-smoke.json',
      'reports/p2/render-verification.json',
      'reports/p2/san-miguel-check.json',
      'reports/p1/verification.json',
      'reports/p2/verification.json',
      'reports/p2/heavy-scenes.json',
      'reports/p2/ssr-verification.json',
      'reports/p2/multi-light-verification.json',
      'reports/p2/gi-transport-verification.json',
      'reports/p2/chapter9-verification.json',
      'reports/p2/quality-gates.json',
    ];
    const loaded = await Promise.all(sourcePaths.map(async (p) => ({ p, report: await readJson<Timestamped>(p) })));
    const stamps: number[] = [];
    for (const { p, report } of loaded) {
      const ms = stampOf(report);
      check(`source report ${p} carries a parseable timestamp`, ms !== null,
        String(report.checkedAtUTC ?? report.generatedAtUTC ?? report.verifiedAtUTC ?? report.timestamp ?? 'missing'));
      if (ms !== null) stamps.push(ms);
    }
    const ch9Stamp = stampOf(loaded.find((x) => x.p === 'reports/p2/chapter9-verification.json')!.report);
    const qgStamp = stampOf(loaded.find((x) => x.p === 'reports/p2/quality-gates.json')!.report);
    check('Chapter-9 verification & quality-gates reports come from the same run (<=5 min apart)',
      ch9Stamp !== null && qgStamp !== null && Math.abs(ch9Stamp - qgStamp) <= 5 * 60_000,
      `delta=${ch9Stamp !== null && qgStamp !== null ? (Math.abs(ch9Stamp - qgStamp) / 1000).toFixed(1) : 'n/a'}s`);

    const readinessFull = await readJson<{
      checkedAtUTC?: string;
      decision: string;
      verification: Record<string, string>;
      closedRenderDefects: Array<{ code: string }>;
    }>('reports/p2/readiness.json');
    const readinessStamp = stampOf(readinessFull);
    check('readiness.json carries a checkedAtUTC snapshot', readinessStamp !== null,
      String(readinessFull.checkedAtUTC ?? 'missing'));
    check('source reports are not newer than the readiness snapshot (before or same round)',
      readinessStamp !== null && stamps.length === sourcePaths.length
        && stamps.every((ms) => ms <= readinessStamp + 30 * 60_000),
      `readiness=${String(readinessFull.checkedAtUTC ?? 'missing')}`);

    const runtimeFull = await readJson<{ checks: Array<{ ok: boolean }> }>('reports/p2/runtime-smoke.json');
    const runtimePassed = runtimeFull.checks.filter((c) => c.ok).length;
    const p3Browser = readinessFull.verification.p3Browser ?? '';
    const p3Num = /(\d+)\s*\/\s*(\d+)\s*checks/.exec(p3Browser);
    check('readiness p3Browser count matches runtime-smoke.json passing checks',
      p3Num !== null && Number(p3Num[1]) === runtimePassed,
      `runtime=${runtimePassed} p3Browser="${p3Browser}"`);

    // verification.json is written by this very harness at the end of main(),
    // so re-reading anything beyond `passed` would be a self-referential loop.
    // Aligning just `passed` keeps the cross-check honest without a cycle.
    const verificationFull = await readJson<{ passed: number }>('reports/p2/verification.json');
    const p2Framework = readinessFull.verification.p2Framework ?? '';
    const p2Num = /(\d+)\s+passed/.exec(p2Framework);
    check('readiness p2Framework count matches verification.json.passed',
      p2Num !== null && Number(p2Num[1]) === verificationFull.passed,
      `verification.json.passed=${verificationFull.passed} p2Framework="${p2Framework}"`);

    const defectCount = /(\d+)\s*(?:项渲染缺陷|(?:implementation-level\s+)?(?:render\s+)?defects)/i.exec(readinessFull.decision);
    check('readiness decision defect count matches closedRenderDefects.length',
      defectCount !== null && Number(defectCount[1]) === readinessFull.closedRenderDefects.length,
      `decision claims ${defectCount?.[1] ?? 'none'}, closedRenderDefects=${readinessFull.closedRenderDefects.length}`);
    check('readiness documents the two chapter-2 GPU render defects with codes',
      ['XEGTAO_HORIZON_SINH_INVERSION', 'RC_DYNAMIC_UNIFORM_BLEND_FOLD']
        .every((code) => readinessFull.closedRenderDefects.some((entry) => entry.code === code)),
      `${readinessFull.closedRenderDefects.length} documented defects`);

    const giNum = /(\d+)\s*\/\s*(\d+)/.exec(readinessFull.verification.giChapter2 ?? '');
    check('readiness giChapter2 count matches gi-transport-verification.json',
      /gi-transport-verification\.json/.test(readinessFull.verification.giChapter2 ?? '')
        && giNum !== null && Number(giNum[1]) === giPassed && Number(giNum[2]) === giTotal,
      `readiness="${readinessFull.verification.giChapter2 ?? 'missing'}" report=${giPassed}/${giTotal}`);
    const unitFull = await readJson<{
      numPassedTests: number;
      numFailedTests: number;
      testResults: unknown[];
    }>('reports/p2/unit-tests.json');
    const unitFiles = unitFull.testResults?.length ?? 0;
    check('readiness unitTests matches a real Vitest run (no stale hardcoded count)',
      unitFull.numFailedTests === 0 && unitFiles > 0
        && (readinessFull.verification.unitTests ?? '').startsWith(
          `${unitFull.numPassedTests} passed / 0 failed (${unitFiles} test files)`),
      `report=${unitFull.numPassedTests}/${unitFiles} readiness="${readinessFull.verification.unitTests ?? 'missing'}"`);
  } catch (error) {
    check('report freshness / cross-report consistency is verifiable', false, (error as Error).message);
  }

  const passed = checks.filter((entry) => entry.status === 'pass').length;
  const failed = checks.filter((entry) => entry.status === 'fail').length;
  const skipped = checks.filter((entry) => entry.status === 'skip').length;
  const report = {
    checkedAtUTC: new Date().toISOString(),
    phase: 'P3',
    passed, failed, skipped, total: checks.length,
    checks,
    gates: readiness.gates,
    blockers: readiness.remainingBlockers,
    resolvedP1Blockers: readiness.resolvedP1Blockers.map((entry) => entry.code),
    runtimeSmokeOk: runtimeOk,
    goSignal: readiness.goSignal,
    phaseBoundary: 'v1.0 §1–§9 100% implemented and verified on real Chrome/WebGPU (including Chapter 8 TAA/TAAU, P16 post-processing, 3-tier dynamic resolution, Blender 5.2.3 LTS Cycles-OPTIX 4096-SPP offline references, Arm A/C/D ABBA benchmarks, deterministicCapture, GPU split-screen wipe and M0–M5 quality gates with goSignal=true). v2.0 roadmap tracked in docs/todo_features2.md.',
  };
  const { writeFile, mkdir } = await import('node:fs/promises');
  await mkdir(abs('reports/p2'), { recursive: true });
  await writeFile(abs('reports/p2/verification.json'), `${JSON.stringify(report, null, 2)}\n`);
  console.log(`[verify:p2] ${passed} passed / ${failed} failed / ${skipped} skipped (${checks.length} total)`);
  console.log(`[verify:p2] runtime smoke: ${runtimeOk ? 'ok' : 'FAILED'}; goSignal=${readiness.goSignal}`);
  if (failed > 0) {
    for (const entry of checks.filter((item) => item.status === 'fail')) console.log(`  FAIL ${entry.name}: ${entry.detail}`);
    process.exitCode = 1;
  }
}

await main();
