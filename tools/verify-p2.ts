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
  check('feature matrix keeps planned features visible', planned.length >= 4, `${planned.length} planned`);
  check('unsupported features remain explicit with reasons',
    unsupported.length >= 5 && unsupported.every((entry) => entry.reason !== null), `${unsupported.length} unsupported`);
  check('XeGTAO / PCSS stay unsupported (registered-only)',
    ['xegtao', 'pcss'].every((id) => matrix.features.find((entry) => entry.id === id)?.status === 'unsupported'));
  check('supported features all carry evidence reasons', supported.every((entry) => entry.reason !== null));
  check('P2 gate gaps are explicitly recorded', P2_GATE_NOTES.length >= 4, `${P2_GATE_NOTES.length} notes`);

  // ---- RenderGraph ---------------------------------------------------------
  const graph = new RenderGraph('deferred_screen_space', DEFERRED_PASSES);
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
  } catch (error) {
    check('browser runtime smoke passed', false, `report missing: ${(error as Error).message}`);
  }

  // ---- P1 regression -------------------------------------------------------
  const p1 = await readJson<{ passed: number; failed: number; skipped: number; total: number }>('reports/p1/verification.json');
  check('P1 verification has no regressions', p1.failed === 0 && p1.passed === p1.total,
    `${p1.passed}/${p1.total} passed, ${p1.skipped} skipped`);

  // ---- P2 readiness / gate honesty ----------------------------------------
  const readiness = await readJson<{
    resolvedP1Blockers: Array<{ code: string }>;
    remainingBlockers: Array<{ code: string; severity: string; resolution: string; message: string }>;
    gates: Record<string, { status: string; note: string }>;
    goSignal: boolean;
    m0Decision: { status: string };
  }>('reports/p2/readiness.json');
  check('P2 runtime blockers are resolved', ['RENDER_RUNTIME_NOT_IMPLEMENTED', 'M0_GRAPH_VALIDATION_DEFERRED', 'ENVIRONMENT_IBL_RUNTIME_DEFERRED']
    .every((code) => readiness.resolvedP1Blockers.some((entry) => entry.code === code)));
  check('remaining blockers all have a reason and resolution class',
    readiness.remainingBlockers.length > 0
      && readiness.remainingBlockers.every((entry) => entry.message.length > 0 && entry.resolution.length > 0));
  check('M0 gate explicitly passed', readiness.gates.M0?.status === 'passed');
  check('M1/M2/M3 gates are NOT falsely declared passed',
    ['M1', 'M2', 'M3'].every((key) => readiness.gates[key]?.status !== 'passed'),
    ['M1', 'M2', 'M3'].map((key) => `${key}=${readiness.gates[key]?.status}`).join(', '));
  check('P2 does not emit a render-pipeline go signal', readiness.goSignal === false);
  check('M0 backend decision matches the go/no-go evidence', readiness.m0Decision.status === 'GO_THREE_WEBGPU');

  // Offline path-traced references are an external-tool blocker from P1. They
  // are recorded as an expected skip, never a silent omission.
  skip('T01-T15 quality comparisons', 'offline path-traced reference HDRs are unavailable (NO_OFFLINE_REFERENCE, external_tool)');

  const passed = checks.filter((entry) => entry.status === 'pass').length;
  const failed = checks.filter((entry) => entry.status === 'fail').length;
  const skipped = checks.filter((entry) => entry.status === 'skip').length;
  const report = {
    checkedAtUTC: new Date().toISOString(),
    phase: 'P2',
    passed, failed, skipped, total: checks.length,
    checks,
    gates: readiness.gates,
    blockers: readiness.remainingBlockers,
    resolvedP1Blockers: readiness.resolvedP1Blockers.map((entry) => entry.code),
    runtimeSmokeOk: runtimeOk,
    goSignal: false,
    phaseBoundary: 'P2 delivers a working runtime + M0-M3 pass graph. Doc 15.3 milestone quality gates are NOT passed; no performance or quality claims are made.',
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
