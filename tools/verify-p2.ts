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
import type { LocalSignal } from '../src/render/graph/types.js';
import { REFLECTION_LOCAL_SIGNALS } from '../src/render/features/reflectionComposeFeature.js';
import { DEFERRED_PASSES } from '../src/render/pipelines/passSpecs.js';
import { LIGHT_CULL_SIGNAL } from '../src/render/features/lightClusterFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../src/render/lighting/shadowAtlas.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from '../src/render/features/areaLightPrefilterFeature.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const abs = (relative: string) => path.join(ROOT, relative);

type CheckStatus = 'pass' | 'fail' | 'skip';
interface CheckEntry { name: string; ok: boolean; detail: string; status: CheckStatus }
const checks: CheckEntry[] = [];
const check = (name: string, ok: boolean, detail = ''): void => {
  checks.push({ name, ok, detail, status: ok ? 'pass' : 'fail' });
};
const skip = (name: string, reason: string): void => {
  checks.push({ name, ok: true, detail: reason, status: 'skip' });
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
  check('feature matrix declares supported features', supported.length >= 10, `${supported.length} supported`);
  // P3 implemented several P2 "planned" slots, so their count legitimately shrank.
  // The invariant is that unfinished work stays VISIBLE, not that a fixed number
  // of entries stays planned forever.
  const plannedIds = new Set(planned.map((entry) => entry.id));
  check('feature matrix keeps planned features visible',
    planned.length >= 3
      && planned.every((entry) => entry.reason !== null)
      && ['motion_contract', 'shared_representation', 'transparent_particles']
        .every((id) => plannedIds.has(id)),
    `${planned.length} planned: ${[...plannedIds].join(', ')}`);
  check('unsupported features remain explicit with reasons',
    unsupported.length >= 5 && unsupported.every((entry) => entry.reason !== null), `${unsupported.length} unsupported`);
  check('XeGTAO stays unsupported; M1 PCSS is implemented and backed by GPU evidence',
    matrix.features.find((e) => e.id === 'xegtao')?.status === 'unsupported'
      && matrix.features.find((e) => e.id === 'pcss')?.status === 'supported'
      && /verify-multi-light\.mjs/.test(matrix.features.find((e) => e.id === 'pcss')?.reason ?? ''));
  check('supported features all carry evidence reasons', supported.every((entry) => entry.reason !== null));
  check('P2 gate gaps are explicitly recorded', P2_GATE_NOTES.length >= 4, `${P2_GATE_NOTES.length} notes`);

  // ---- P3 truth table: labels must be backed by same-round GPU evidence ----
  // statusOf() reads FEATURE_MATRIX_P1 itself, so asserting a label equals
  // 'supported' is a tautology (it just re-reads the truth table). The real
  // acceptance question is whether the browser harnesses emitted per-feature
  // GPU readback / A-B pixel evidence. A config echo such as "AA msaa4 state"
  // is NOT evidence: it carries no GPU / pixel / readback keyword.
  const statusOf = (id: string) => matrix.features.find((entry) => entry.id === id)?.status;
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
  ];
  for (const [id, feature, pool, source] of evidenceMatrix) {
    check(`GPU evidence backs supported feature ${id}`,
      hasGpuEvidence(pool, feature),
      `${source}: require an ok=true assertion naming the feature AND a GPU/pixel/readback/A-B keyword, not a config echo`);
  }
  check('M1 chapter-1 GPU harness passed every numerical / raw-canvas assertion',
    multiLightOk && multiLightChecks.length >= 20 && multiLightChecks.every((entry) => entry.ok),
    `ok=${multiLightOk} checks=${multiLightChecks.length} failed=${multiLightChecks.filter((e) => !e.ok).length}`);
  check('Chapter-5 SSR GPU harness passed every numerical / raw-canvas assertion',
    ssrOk && ssrChecks.length >= 9 && ssrChecks.every((entry) => entry.ok),
    `ok=${ssrOk} checks=${ssrChecks.length} failed=${ssrChecks.filter((e) => !e.ok).length}`);
  check('P3 truth table keeps TAA unsupported and planned/unsupported slots honest',
    statusOf('temporal_aa') === 'unsupported'
      && ['motion_contract', 'shared_representation', 'transparent_particles'].every((id) => statusOf(id) === 'planned')
      && statusOf('xegtao') === 'unsupported' && statusOf('pcss') === 'supported',
    `temporal_aa=${statusOf('temporal_aa')}; planned/unsupported slots unchanged; pcss=supported`);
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

  // ---- RenderGraph ---------------------------------------------------------
  const graph = new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [
      LIGHT_CULL_SIGNAL,
      LOCAL_SHADOW_ATLAS_SIGNAL,
      AREA_LIGHT_PREFILTER_SIGNAL,
      ...REFLECTION_LOCAL_SIGNALS,
    ],
    signalFallbacks: {
      [LIGHT_CULL_SIGNAL]: 'zero',
      [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
      [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
      ...Object.fromEntries(REFLECTION_LOCAL_SIGNALS.map((s: LocalSignal) => [s, 'zero' as const])),
    },
  });
  const issues = graph.validate();
  check('pass graph has no structural issues', issues.length === 0, issues.map((i) => `${i.code}:${i.passId}`).join(', ') || 'clean');
  const compiled = graph.compile(DEFAULT_RENDERER_CONFIG, { matrix });
  const compiled2 = graph.compile(DEFAULT_RENDERER_CONFIG, { matrix });
  check('compiled plan is deterministic', JSON.stringify(compiled.passes.map((p) => p.id)) === JSON.stringify(compiled2.passes.map((p) => p.id)));
  check('all passes active under default config', compiled.disabled.length === 0, `${compiled.passes.length} passes`);
  check('M0-M3 milestones are covered', ['M0', 'M1', 'M2', 'M3'].every((m) => DEFERRED_PASSES.some((p) => p.milestone === m)));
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
    const heavySky = render.evidence.sanMiguel.GBuffer?.zeroAlphaFraction ?? 1;
    check('heavy scene is verified to render geometry rather than sky',
      heavySky < 0.45, `GBuffer sky fraction=${heavySky}`);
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
  check('all six P3 user requests are recorded with evidence',
    readiness.userRequests.length === 6
      && readiness.userRequests.every((entry) => requestStatuses.has(entry.status) && entry.evidence.length > 0),
    `${readiness.userRequests.length} requests`);
  const gateRequest = readiness.userRequests.find((entry) => entry.request.includes('质量 gates'));
  check('the P3 quality-gate request stays open (code done, §15.3 gate not passed)',
    gateRequest?.status === 'code_done_gate_open'
      && /质量 gate/.test(gateRequest?.evidence ?? '')
      && /open/i.test(gateRequest?.evidence ?? ''),
    `status=${gateRequest?.status ?? 'missing'}, evidence notes the §15.3 gate is still open`);
  check('P3 code-side blockers are explicitly closed',
    ['M1_SHADOW_MAPS_NOT_IMPLEMENTED', 'M3_FROXEL_NOT_IMPLEMENTED', 'SAN_MIGUEL_KTX2_BC_ALIGNMENT']
      .every((code) => readiness.p3ClosedBlockers.some((entry) => entry.code === code)),
    `${readiness.p3ClosedBlockers.length} closed`);
  check('P2 runtime blockers are resolved', ['RENDER_RUNTIME_NOT_IMPLEMENTED', 'M0_GRAPH_VALIDATION_DEFERRED', 'ENVIRONMENT_IBL_RUNTIME_DEFERRED']
    .every((code) => readiness.resolvedP1Blockers.some((entry) => entry.code === code)));
  check('remaining blockers all have a reason and resolution class',
    readiness.remainingBlockers.length > 0
      && readiness.remainingBlockers.every((entry) => entry.message.length > 0 && entry.resolution.length > 0));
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
  check('M0 gate explicitly passed', readiness.gates.M0?.status === 'passed');
  check('M1/M2/M3 gates are NOT falsely declared passed',
    ['M1', 'M2', 'M3'].every((key) => readiness.gates[key]?.status !== 'passed'),
    ['M1', 'M2', 'M3'].map((key) => `${key}=${readiness.gates[key]?.status}`).join(', '));
  check('P2 does not emit a render-pipeline go signal', readiness.goSignal === false);
  check('M0 backend decision matches the go/no-go evidence', readiness.m0Decision.status === 'GO_THREE_WEBGPU');

  // ---- Report freshness & cross-report consistency ------------------------
  // The acceptance layer must prove (a) every source report is from one recent
  // round not newer than the readiness snapshot, and (b) readiness.json's
  // headline numbers still match those reports (no stale hardcoded counts).
  try {
    type Timestamped = { checkedAtUTC?: string; verifiedAtUTC?: string };
    const stampOf = (report: Timestamped): number | null => {
      const raw = report.checkedAtUTC ?? report.verifiedAtUTC;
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
    ];
    const loaded = await Promise.all(sourcePaths.map(async (p) => ({ p, report: await readJson<Timestamped>(p) })));
    const stamps: number[] = [];
    for (const { p, report } of loaded) {
      const ms = stampOf(report);
      check(`source report ${p} carries a parseable checkedAtUTC`, ms !== null,
        String(report.checkedAtUTC ?? report.verifiedAtUTC ?? 'missing'));
      if (ms !== null) stamps.push(ms);
    }
    const spread = stamps.length ? (Math.max(...stamps) - Math.min(...stamps)) : Infinity;
    check('source reports are all from one <=30 min round',
      stamps.length === sourcePaths.length && spread <= 30 * 60_000,
      `stamps=${stamps.length}/${sourcePaths.length} spread=${(spread / 60_000).toFixed(2)} min`);

    const readinessFull = await readJson<{
      checkedAtUTC?: string;
      decision: string;
      verification: Record<string, string>;
      closedRenderDefects: unknown[];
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

    const defectCount = /(\d+)\s+(?:implementation-level\s+)?(?:render\s+)?defects/i.exec(readinessFull.decision);
    check('readiness decision defect count matches closedRenderDefects.length',
      defectCount !== null && Number(defectCount[1]) === readinessFull.closedRenderDefects.length,
      `decision claims ${defectCount?.[1] ?? 'none'}, closedRenderDefects=${readinessFull.closedRenderDefects.length}`);
  } catch (error) {
    check('report freshness / cross-report consistency is verifiable', false, (error as Error).message);
  }

  // Offline path-traced references are an external-tool blocker from P1. They
  // are recorded as an expected skip, never a silent omission.
  skip('T01-T15 quality comparisons', 'offline path-traced reference HDRs are unavailable (NO_OFFLINE_REFERENCE, external_tool)');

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
    goSignal: false,
    phaseBoundary: 'P3 implements the corresponding M1/M3 GPU passes and closes the code-side blockers; §15.3 milestone quality gates and T01-T15 reference comparisons are NOT passed. Delivered code: a 21-pass DAG, paged overlay HUD, live orbit camera, MSAA/FXAA and a fixed San Miguel 2.0. No performance or quality claims are made.',
  };
  const { writeFile, mkdir } = await import('node:fs/promises');
  await mkdir(abs('reports/p2'), { recursive: true });
  await writeFile(abs('reports/p2/verification.json'), `${JSON.stringify(report, null, 2)}\n`);
  console.log(`[verify:p2] ${passed} passed / ${failed} failed / ${skipped} skipped (${checks.length} total)`);
  console.log(`[verify:p2] runtime smoke: ${runtimeOk ? 'ok' : 'FAILED'}; goSignal=false (gates M1-M3 partial)`);
  if (failed > 0) {
    for (const entry of checks.filter((item) => item.status === 'fail')) console.log(`  FAIL ${entry.name}: ${entry.detail}`);
    process.exitCode = 1;
  }
}

await main();
