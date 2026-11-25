import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, readJson, writeJson } from '../cook/util.mjs';
import { openRuntime } from './feature-probe.mjs';
import {
  FEATURE_MATRIX_P1,
  V2_PERFORMANCE_TARGETS,
  isForbiddenSceneColorSignal,
  isScientificNeutralPost,
  validateFeatureMatrixV2Guardrails,
} from '../../src/contracts/index.ts';

/**
 * v2.0 §0 Continuity Baseline & Architecture Redlines Verifier (`docs/todo_features2.md` §0).
 *
 * Captures the canonical v1.0 -> v2.0 baseline snapshot (`reports/v2/baseline-v2.json`)
 * and verifies all four v2.0 architectural redlines on real Chrome/WebGPU:
 *   - §0.1 v1.0 baseline audit (goSignal, M0–M5 gates, 4-arm Cold ABBA metrics, T01 reference)
 *   - §0.2.1 Multi-pipeline RenderGraph validation (no SceneColor, explicit fallbacks, 3 pipelines clean)
 *   - §0.2.2 Three-domain post separation, single Domain B output transform, one-click
 *            scientific neutral pruning, and bit-exact GPU T14 SourceRadiance isolation
 *   - §0.2.3 strict_screen runtime rejection of expanded inputs / fallbacks
 *   - §0.2.4 Negative-list architecture audit (no WOIT/MBOIT, static SDF AO/GI, neural denoisers)
 *
 * Usage: `pnpm verify:v2-baseline`
 */
const OUT_DIR = path.join(ROOT, 'reports', 'v2');
const OUT_FILE = 'reports/v2/baseline-v2.json';

const checks = [];
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

async function waitFrames(page, n = 6) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    if (api.status().paused) {
      for (let i = 0; i < count; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      return;
    }
    const start = api.status().frameIndex;
    while (api.status().frameIndex < start + count) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

// ---------------------------------------------------------------------------
// 1. §0.1 Audit v1.0 reports & negative-list contract (offline)
// ---------------------------------------------------------------------------
const [readiness, qualityGates, chapter9] = await Promise.all([
  readJson('reports/p2/readiness.json'),
  readJson('reports/p2/quality-gates.json'),
  readJson('reports/p2/chapter9-verification.json'),
]);

const v1GoSignal = Boolean(readiness.goSignal && qualityGates.goSignal && chapter9.summary?.goSignal);
const gateEntries = Object.values(qualityGates.gates ?? {});
const allM0M5Passed = gateEntries.length >= 6 && gateEntries.every((g) => g?.status === 'passed');

check(
  '0.1 v1.0 baseline reports confirm Ch.1-9 closed and M0-M5 goSignal=true',
  v1GoSignal && allM0M5Passed,
  `readiness.goSignal=${readiness.goSignal} qualityGates.goSignal=${qualityGates.goSignal} ch9=${chapter9.summary?.passed}/${chapter9.summary?.total}`,
);

const coldAbba = chapter9.evidence?.benchmarkSuite?.coldAbba;
const coldArms = coldAbba?.arms ?? [];
const armCvsArmA = coldAbba?.armCvsArmA ?? { gpuP95DeltaPct: null, cpuP95DeltaPct: 0 };

check(
  '0.1 v1.0 4-arm Cold ABBA baseline extracted cleanly (Arm A/B/C/D)',
  coldArms.length === 4 && typeof armCvsArmA.cpuP95DeltaPct === 'number',
  `CvsA_GPU_P95=${armCvsArmA.gpuP95DeltaPct}% (target <= ${V2_PERFORMANCE_TARGETS.armCVsArmAGpuP95DeltaPctTarget}%) CvsA_CPU_P95=${armCvsArmA.cpuP95DeltaPct >= 0 ? '+' : ''}${armCvsArmA.cpuP95DeltaPct}% (target <= ${V2_PERFORMANCE_TARGETS.armCVsArmACpuP95DeltaPctTarget}%)`,
);

const negViolations = validateFeatureMatrixV2Guardrails(FEATURE_MATRIX_P1);
check(
  '0.2.4 Negative-list architecture audit (no WOIT/MBOIT, static SDF AO/GI, neural full-screen denoisers)',
  negViolations.length === 0,
  `checked=${FEATURE_MATRIX_P1.features.length} features, violations=${negViolations.length}`,
);

// ---------------------------------------------------------------------------
// 2. Real Chrome/WebGPU multi-pipeline, three-domain, scientific neutral & T14 verification
// ---------------------------------------------------------------------------
await mkdir(OUT_DIR, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

const pipelinesChecked = ['deferred_screen_space', 'forward_pbr_baseline', 'three_independent_baseline'];
const pipelineAudit = {};
let t14MaxAbsDiff = Number.POSITIVE_INFINITY;
let t14MeanAbsDiff = Number.POSITIVE_INFINITY;
let scientificNeutralPrunesAllPost = false;

try {
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setScene('t01_color_bounce_box');
  });
  await waitFrames(page, 6);

  // §0.2.1: Validate every registered pipeline in live WebGPU runtime
  const GRAPH_ERROR_CODES = [
    'FORBIDDEN_GLOBAL_SCENE_COLOR',
    'UNDECLARED_CONDITIONAL_FALLBACK',
    'DOMAIN_STAGE_MISMATCH',
    'DOMAIN_ORDER_VIOLATION',
    'OUTPUT_TRANSFORM_COUNT_VIOLATION',
    'T14_POST_FEEDBACK_VIOLATION',
    'FORBIDDEN_ARCHITECTURE',
    'STAGE_ORDER_VIOLATION',
    'MULTI_WRITER',
    'MISSING_PRODUCER',
    'DEPTH_ALIAS',
  ];

  for (const pid of pipelinesChecked) {
    const beforeLogCount = await page.evaluate(() => window.__P2_RUNTIME.status().log.length);
    await page.evaluate((id) => {
      window.__P2_RUNTIME.setPipeline(id);
    }, pid);
    await waitFrames(page, 4);

    const info = await page.evaluate((prevLogLen) => {
      const api = window.__P2_RUNTIME;
      const st = api.status();
      const g = st.graph;
      const newLogs = st.log.slice(prevLogLen);
      const allSignals = [
        ...(g?.resources ?? []).map((r) => r.signal),
        ...(g?.passes ?? []).flatMap((p) => [...p.reads, ...(p.optionalReads ?? []), ...(p.historyReads ?? []), ...p.writes]),
      ];
      return {
        pipelineId: st.pipelineId,
        passCount: g?.passes.length ?? 0,
        outputTransformPassIds: g?.outputTransformPassIds ?? [],
        allSignals: [...new Set(allSignals)],
        newLogs,
      };
    }, beforeLogCount);

    const graphErrors = info.newLogs.filter((line) => GRAPH_ERROR_CODES.some((code) => line.includes(code)));
    const sceneColorSignals = info.allSignals.filter((sig) => isForbiddenSceneColorSignal(sig));
    const ok = info.pipelineId === pid
      && info.passCount > 0
      && info.outputTransformPassIds.length === V2_PERFORMANCE_TARGETS.requiredOutputTransformCount
      && info.outputTransformPassIds[0] === 'P17_Present'
      && sceneColorSignals.length === 0
      && graphErrors.length === 0;

    pipelineAudit[pid] = {
      passCount: info.passCount,
      outputTransformPassIds: info.outputTransformPassIds,
      sceneColorSignals,
      graphErrors,
    };

    check(
      `0.2.1 Pipeline ${pid} passes RenderGraph v2 redlines (single Domain B, no SceneColor, 0 graph issues)`,
      ok,
      `passes=${info.passCount} outputTransforms=[${info.outputTransformPassIds.join(',')}] graphErrors=${graphErrors.length}`,
    );
  }

  // Switch back to deferred_screen_space for §0.2.2 & §0.2.3 live GPU tests
  const fixedCam = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    api.setPaused(true);
    api.setDeterministicCapture(true, { seedFrame: 120 });
    return api.status().camera;
  });
  await waitFrames(page, 2);

  // Helper: reset history cleanly at the exact same camera & step N frames
  const resetAndStep = async (frames) => {
    await page.evaluate((cam) => {
      window.__P2_RUNTIME.setCamera(cam, { preserveHistory: false });
    }, fixedCam);
    await waitFrames(page, frames);
  };

  // Enable all 4 Domain A post passes (AutoExposure + MotionBlur + DOF + Bloom)
  // to verify Domain A -> Domain B graph ordering & non-radiance scheduling budget.
  const stylizedState = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      post: {
        ...cfg.post,
        autoExposure: true,
        bloom: true,
        depthOfField: true,
        motionBlur: true,
        outputTransformCount: 1,
      },
    });
    const g = api.status().graph;
    const postPasses = (g?.passes ?? []).filter((p) => p.stage === 'post');
    const presentPass = (g?.passes ?? []).find((p) => p.id === 'P17_Present');
    return {
      postPassIds: postPasses.map((p) => p.id),
      postPassDomains: postPasses.map((p) => p.colorDomain),
      maxPostOrder: Math.max(...postPasses.map((p) => p.order)),
      presentOrder: presentPass?.order ?? -1,
      outputTransformPassIds: g?.outputTransformPassIds ?? [],
    };
  });
  await resetAndStep(8);

  const domainOrderOk = stylizedState.postPassIds.length === 4
    && stylizedState.postPassDomains.every((d) => d === 'scene_linear')
    && stylizedState.maxPostOrder < stylizedState.presentOrder
    && stylizedState.outputTransformPassIds.length === 1
    && stylizedState.outputTransformPassIds[0] === 'P17_Present';

  check(
    '0.2.2 Domain A (P16a-d scene_linear) orders strictly before single Domain B (P17_Present output_transform)',
    domainOrderOk,
    `postPasses=[${stylizedState.postPassIds.join(',')}] maxPostOrder=${stylizedState.maxPostOrder} < presentOrder=${stylizedState.presentOrder}`,
  );

  // T14 Bit-Exact Radiance Isolation test: enable radiance-altering post passes
  // (AutoExposure + Bloom, with non-radiance DOF/MB importance hint off) vs
  // one-click Scientific Neutral OFF. SourceRadiance must be bit-exact 0 diff.
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      post: {
        ...cfg.post,
        autoExposure: true,
        bloom: true,
        depthOfField: false,
        motionBlur: false,
        outputTransformCount: 1,
      },
    });
  });
  await resetAndStep(8);
  const srcWithRadiancePost = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('SourceRadiance'));

  // One-click Scientific Neutral mode (§0.2.2)
  const neutralState = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    api.applyScientificNeutralPost();
    const cfg = api.getConfig();
    const g = api.status().graph;
    const postPasses = (g?.passes ?? []).filter((p) => p.stage === 'post');
    const postHdrFallback = (g?.fallbacks ?? []).find((f) => f.signal === 'post:PostHDR');
    return {
      cfg,
      activePostIds: postPasses.map((p) => p.id),
      postHdrFallback,
      outputTransformPassIds: g?.outputTransformPassIds ?? [],
    };
  });
  await resetAndStep(8);

  scientificNeutralPrunesAllPost = isScientificNeutralPost(neutralState.cfg)
    && neutralState.activePostIds.length === 0
    && neutralState.postHdrFallback?.policy?.passthrough === 'FinalHDR'
    && neutralState.outputTransformPassIds.length === 1;

  check(
    '0.2.2 One-click applyScientificNeutralPost() prunes all P16a-d passes at zero cost and aliases post:PostHDR -> FinalHDR',
    scientificNeutralPrunesAllPost,
    `activePost=${neutralState.activePostIds.length} fallback=${JSON.stringify(neutralState.postHdrFallback?.policy)}`,
  );

  // Capture GPU linear HDR SourceRadiance with all post OFF (exact same deterministic cold-reset sequence)
  const srcWithoutPost = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('SourceRadiance'));

  const len = Math.min(srcWithRadiancePost.floats.length, srcWithoutPost.floats.length);
  let maxDiff = 0;
  let sumDiff = 0;
  for (let i = 0; i < len; i += 1) {
    const d = Math.abs(srcWithRadiancePost.floats[i] - srcWithoutPost.floats[i]);
    if (d > maxDiff) maxDiff = d;
    sumDiff += d;
  }
  t14MaxAbsDiff = maxDiff;
  t14MeanAbsDiff = len > 0 ? sumDiff / len : Number.POSITIVE_INFINITY;

  check(
    '0.2.2 T14 live GPU readback isolation: SourceRadiance with AutoExposure+Bloom ON vs Scientific Neutral OFF has bit-exact 0 diff',
    len > 0 && srcWithRadiancePost.width === srcWithoutPost.width && srcWithRadiancePost.height === srcWithoutPost.height && t14MaxAbsDiff === V2_PERFORMANCE_TARGETS.t14SourceRadianceMaxAbsDiff,
    `size=${srcWithRadiancePost.width}x${srcWithRadiancePost.height} maxAbsDiff=${t14MaxAbsDiff} meanAbsDiff=${t14MeanAbsDiff}`,
  );

  // §0.2.3: Runtime strict_screen refuses expanded inputs and illegal outputTransformCount
  const rejectionChecks = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const base = api.getConfig();
    const trySet = (mutator) => {
      try {
        api.setConfig(mutator(structuredClone(base)));
        return { rejected: false, message: 'accepted' };
      } catch (err) {
        return { rejected: true, message: String(err?.message ?? err) };
      }
    };
    return {
      deepLayerInStrict: trySet((c) => {
        c.inputMode = 'strict_screen';
        c.transport.deepLayer = true;
        return c;
      }),
      mislabelledComparison: trySet((c) => {
        c.inputMode = 'strict_screen';
        c.comparisonMode = 'expanded_inputs';
        return c;
      }),
      doubleOutputTransform: trySet((c) => {
        c.post.outputTransformCount = 2;
        return c;
      }),
    };
  });

  const strictGuardOk = rejectionChecks.deepLayerInStrict.rejected
    && rejectionChecks.mislabelledComparison.rejected
    && rejectionChecks.doubleOutputTransform.rejected;

  check(
    '0.2.3 Runtime setConfig rejects strict_screen expanded inputs, mislabelled comparisonMode, and outputTransformCount != 1',
    strictGuardOk,
    `deepLayer=${rejectionChecks.deepLayerInStrict.rejected} mislabelled=${rejectionChecks.mislabelledComparison.rejected} ot2=${rejectionChecks.doubleOutputTransform.rejected}`,
  );

  check(
    '0.2 Zero WebGPU / console / page errors during v2.0 baseline & redline verification',
    errors.length === 0,
    `${errors.length} errors`,
  );
} finally {
  await browser.close();
}

// ---------------------------------------------------------------------------
// 3. Emit canonical reports/v2/baseline-v2.json
// ---------------------------------------------------------------------------
const t01Ref = (chapter9.evidence?.referenceComparisons ?? []).find((r) => r.sceneId === 't01_color_bounce_box');
const t01FogRef = (chapter9.evidence?.referenceComparisons ?? []).find((r) => r.sceneId === 't01_fog_volume');

const baselineSnapshot = {
  schemaVersion: 1,
  capturedAtUTC: new Date().toISOString(),
  v1GoSignal,
  v1ChaptersCompleted: 'Ch.1-9 (M0-M5 100% PASS)',
  v1BenchSource: 'reports/p2/chapter9-verification.json',
  arms: coldArms.map((entry) => ({
    armId: entry.arm,
    pipelineId: entry.pipelineId,
    passCount: entry.pipelineId === 'three_independent_baseline'
      ? (pipelineAudit.three_independent_baseline?.passCount ?? 18)
      : (pipelineAudit.deferred_screen_space?.passCount ?? 30),
    gpuP50Ms: entry.gpuMs?.p50 ?? null,
    gpuP95Ms: entry.gpuMs?.p95 ?? null,
    cpuP50Ms: entry.cpuMs?.p50 ?? 0,
    cpuP95Ms: entry.cpuMs?.p95 ?? 0,
  })),
  armCVsArmA: {
    gpuP95DeltaPct: armCvsArmA.gpuP95DeltaPct,
    cpuP95DeltaPct: armCvsArmA.cpuP95DeltaPct,
    meetsDoc13GpuTarget: typeof armCvsArmA.gpuP95DeltaPct === 'number'
      && armCvsArmA.gpuP95DeltaPct <= V2_PERFORMANCE_TARGETS.armCVsArmAGpuP95DeltaPctTarget,
    meetsV2CpuTarget: typeof armCvsArmA.cpuP95DeltaPct === 'number'
      && armCvsArmA.cpuP95DeltaPct <= V2_PERFORMANCE_TARGETS.armCVsArmACpuP95DeltaPctTarget,
  },
  t01ReferenceMetrics: {
    ...(t01Ref?.armC_deferred_strict ? {
      t01_color_bounce_box_armC_strict: {
        smape: t01Ref.armC_deferred_strict.smape,
        ssim: t01Ref.armC_deferred_strict.ssim,
      },
    } : {}),
    ...(t01Ref?.armD_expanded_probe ? {
      t01_color_bounce_box_armD_probe: {
        smape: t01Ref.armD_expanded_probe.smape,
        ssim: t01Ref.armD_expanded_probe.ssim,
      },
    } : {}),
    ...(t01FogRef?.armC_deferred_strict ? {
      t01_fog_volume_armC_strict: {
        smape: t01FogRef.armC_deferred_strict.smape,
        ssim: t01FogRef.armC_deferred_strict.ssim,
      },
    } : {}),
  },
  knownGaps: [
    {
      id: 'perf_arm_c_vs_a',
      severity: 'high',
      summary: `Arm C GPU P95 (${armCvsArmA.gpuP95DeltaPct}%) misses Doc §13.1 <=-15% target and CPU P95 (+${armCvsArmA.cpuP95DeltaPct}%) is slower than Arm A.`,
      targetChapter: 'Chapter 10 (§10.1-§10.2)',
    },
    {
      id: 'unused_bent_normal_and_single_ray_ssr',
      severity: 'high',
      summary: 'P04f/P04h bentNormal+coneSpread are not yet consumed by P10_OpaqueCompose for Reflection Occlusion; P08_Specular uses deterministic 1-ray SSR.',
      targetChapter: 'Chapter 10 (§10.3-§10.4) & Chapter 11 (§11.1)',
    },
    {
      id: 'minimal_post_stack',
      severity: 'medium',
      summary: 'postProcessFeature only covers 4 Domain-A passes (AutoExposure/MotionBlur/DOF/Bloom); missing full 3-domain Color Grading/LUT, AgX/Khronos PBR Neutral, Film/Lens optics, and Display-domain effects.',
      targetChapter: 'Chapter 13',
    },
    {
      id: 'reference_and_per_pass_gpu_timing',
      severity: 'medium',
      summary: 'Offline Cycles 4096-SPP covers only T01 variants; lacking Screen Oracle and native WebGPU per-pass GPU timestamps (currently null under Three r187 aggregate timing).',
      targetChapter: 'Chapter 10 (§10.5) & Chapter 14 (§14.4)',
    },
  ],
  guardrailsVerified: {
    staticGraphValidationClean: Object.values(pipelineAudit).every((p) => p.graphErrors.length === 0),
    pipelinesChecked,
    negativeListClean: negViolations.length === 0,
    scientificNeutralPrunesAllPost,
    t14GpuSourceRadianceDiff: t14MaxAbsDiff,
    webgpuValidationErrors: errors.length,
  },
  summary: {
    total: checks.length,
    passed: checks.filter((c) => c.ok).length,
    failed: checks.filter((c) => !c.ok).length,
    allPassed: checks.every((c) => c.ok),
  },
  checks,
  pipelineAudit,
  errors,
};

await writeJson(OUT_FILE, baselineSnapshot);
console.log(`\n[verify:v2-baseline] ${baselineSnapshot.summary.passed}/${baselineSnapshot.summary.total} checks passed -> ${OUT_FILE}`);
if (!baselineSnapshot.summary.allPassed) {
  process.exitCode = 1;
}
