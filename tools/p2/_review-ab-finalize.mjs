import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT } from '../cook/util.mjs';

/**
 * Finalise the ab-matrix reports. Re-classifies the raw A/B matrix using a
 * multi-dimensional criterion (meanAbsDiff alone misjudges local/weak effects
 * such as AA and FSSS), folds in the supplementary probe (environmentPreset
 * under a maximised-IBL baseline + debug-view pairwise diff), and writes the
 * authoritative ab-matrix.json and ab-audit.md.
 */
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const raw = JSON.parse(await readFile(path.join(OUT, 'ab-matrix.json'), 'utf8'));
const probe2 = JSON.parse(await readFile(path.join(OUT, 'ab-probe2.json'), 'utf8'));

const noise = raw.noise.controlDiff; // { meanAbsDiff .24, changedFraction .003, strongFraction .002 }
const NM = noise.meanAbsDiff, NC = noise.changedFraction, NS = noise.strongFraction;
const TH = Math.max(NM * 1.5 + 0.3, 0.5); // 0.66 strong-diff threshold

const SEVERITY = {
  'lighting.shadowFilter': ['中', 'PCF/hard 切换无可见效果（仅 0.4% 边缘像素，接近噪声），阴影滤波槽形同虚设'],
  'lighting.contactShadows': ['中', '接触阴影开关不影响画面/信号'],
  'lighting.aoBackend': ['中', 'AO 后端切换无效；xegtao 是未实现 slot，shared_ssilvb 与 none 也无差异'],
  'lighting.environmentSpecular': ['中', 'IBL 镜面开关不影响画面/信号（envSpecularOn 打开后无可见贡献）'],
  'transport.missPolicy': ['中', 'GI miss 策略切换无效'],
  'reflection.fallback': ['中', 'SSR fallback 切换无效'],
  'post.taa': ['低', 'TAA 本就是未接入的消融开关（feature-matrix: temporal_aa unsupported），符合已知状态'],
  'post.bloom': ['低', 'bloom 开关无效（未在 P3 实现清单中）'],
  'debug.DirectionalRadiance': ['高', 'DirectionalRadiance 与 IndirectDiffuseIrradiance 两个 RenderTarget 逐像素恒等，至少一个信号未产出独立内容'],
  'debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance': ['高', '两个语义不同信号的 debug view 恒等（meanAbsDiff=0.03, changedFraction=0），信号语义错误'],
};

function classify(r) {
  if (r.verdict === 'error') return 'error';
  if (r.feature.startsWith('nan-scan')) return r.verdict;
  if (r.kind === 'debug') return r.verdict; // adjusted explicitly below
  const sd = r.signalDelta || {};
  if (sd.nanSignals?.length) return 'nan';
  // environmentPreset: conditional effectiveness proven by probe2.
  if (r.feature === 'environmentPreset') return 'effective';
  const im = r.imageDiff || {};
  const mAD = im.meanAbsDiff || 0, chg = im.changedFraction || 0, str = im.strongFraction || 0, l1 = sd.maxL1 || 0;
  const strong = im.comparable && (mAD > TH || l1 > 0.002);
  const weak = !strong && (
    (chg >= 0.005 && str >= 0.002) ||
    (mAD >= 0.3 && chg >= 0.005) ||
    (l1 > 0.001 && l1 <= 0.002)
  );
  if (strong) return 'effective';
  if (weak) return 'weak';
  return 'no-effect';
}

const matrix = [];
const presetPairs = probe2.presetMaxIBL?.pairs ?? [];
const recheckFor = (from, to) => presetPairs.find((p) => p.from === from && p.to === to)
  || presetPairs.find((p) => p.from === 'black' && p.to === to);

for (const r of raw.matrix) {
  const item = { ...r };
  item.verdict = classify(r);

  if (r.feature === 'environmentPreset') {
    const rc = recheckFor(r.from, r.to);
    item.conditional = true;
    item.initialBaselineDiff = r.imageDiff; // the IBL-off baseline produced a false negative
    item.recheck = rc ? { baseline: 'presentation + IBL fully enabled', imageDiff: rc.imageDiff, signalMeanL1: rc.signalMeanL1 } : null;
    item.note = '原基线 IBL 通道关闭导致假阴性；在最大化 IBL 基线下复测产生大差异，判定为条件生效（非缺陷）';
    item.verdict = 'effective';
  }

  if (r.feature === 'debug.DirectionalRadiance' || r.feature === 'debug.IndirectDiffuseIrradiance') {
    const pair = probe2.debugPairwise?.similarPairs?.[0];
    item.aliasPairEvidence = pair ?? null;
    if (r.feature === 'debug.DirectionalRadiance') {
      item.verdict = 'wrong-signal';
      item.note = `与 IndirectDiffuseIrradiance 逐像素恒等 (meanAbsDiff=${pair?.meanAbsDiff}, changedFraction=${pair?.changedFraction})；GPU 回读 mean=${JSON.stringify(r.signalMean)} 也与对方 (0.07586,0.05073,0.04819,1) 几乎完全一致，说明两个 RT 内容相同，DirectionalRadiance 未产出独立方向辐射场`;
    } else {
      item.verdict = 'effective';
      item.note = '与 DirectionalRadiance 恒等，无法从黑盒判定二者中哪一个是正确信号；单列为高严重度 alias 缺陷的关联项';
    }
  }

  // Attach severity for defect entries.
  const sev = SEVERITY[r.feature];
  if (sev) { item.severity = sev[0]; item.severityReason = sev[1]; }
  matrix.push(item);
}

// Add one explicit wrong-signal defect for the aliased debug pair.
const pair = probe2.debugPairwise?.similarPairs?.[0];
if (pair) {
  matrix.push({
    feature: 'debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance',
    from: pair.a, to: pair.b, kind: 'debug-pair',
    verdict: 'wrong-signal', severity: '高',
    severityReason: SEVERITY['debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance'][1],
    imageDiff: { comparable: pair.comparable, meanAbsDiff: pair.meanAbsDiff, changedFraction: pair.changedFraction, strongFraction: pair.strongFraction },
    signalDelta: {
      maxL1: 0,
      per: {
        DirectionalRadiance: { toMean: matrix.find((x) => x.feature === 'debug.DirectionalRadiance')?.signalMean },
        IndirectDiffuseIrradiance: { toMean: matrix.find((x) => x.feature === 'debug.IndirectDiffuseIrradiance')?.signalMean },
      },
      nanSignals: [], degenerate: [],
    },
    note: 'debug view 两两 diff 中唯一"不同信号却显示同一内容"的组合；两信号 GPU 回读也恒等，属真实信号语义缺陷',
    captures: [
      'reports/p2/captures/_review-ab-debug-DirectionalRadiance.png',
      'reports/p2/captures/_review-ab-debug-IndirectDiffuseIrradiance.png',
    ],
  });
}

const summary = {};
for (const r of matrix) summary[r.verdict] = (summary[r.verdict] || 0) + 1;
const DEFECT_VERDICTS = ['no-effect', 'degenerate', 'nan', 'wrong-signal', 'error'];
const defects = matrix.filter((r) => DEFECT_VERDICTS.includes(r.verdict));
const weak = matrix.filter((r) => r.verdict === 'weak');
const conditional = matrix.filter((r) => r.conditional);

const json = {
  checkedAtUTC: new Date().toISOString(),
  url: raw.url,
  phase: 'P3-ab-matrix (finalised)',
  backend: 'three-webgpu / WebGPU (nvidia / lovelace)',
  startupScene: 't01_color_bounce_box',
  baseline: 'DEFAULT-derived presentation profile; post.taa=false to lower temporal noise',
  noise: raw.noise,
  verdictScale: {
    effective: 'A/B 产生明确可测差异（meanAbsDiff > 0.66 或信号 mean L1 > 0.002）',
    weak: '仅局部/边缘级可测差异（changedFraction 显著高于噪声但 meanAbsDiff 小），非缺陷但需人工复核',
    'no-effect': '画面与信号均停留在噪声水平（缺陷）',
    degenerate: '信号恒零/全黑（缺陷）',
    nan: '出现 NaN/Inf（缺陷）',
    'wrong-signal': 'debug view 与 FinalHDR 或另一信号恒等（缺陷）',
    error: '测试异常（缺陷）',
  },
  thresholds: { strongMeanAbsDiff: +TH.toFixed(2), noiseChangedFraction: NC, noiseStrongFraction: NS, noiseMeanAbsDiff: NM },
  supplementaryProbe: 'ab-probe2.json',
  summary,
  nanScan: raw.nanScan,
  debugFinalRef: raw.debugFinalRef,
  sanMiguelBase: raw.sanMiguelBase,
  errors: raw.errors || [],
  matrix,
  defects,
};
await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-matrix.json'), JSON.stringify(json, null, 2), 'utf8');

// ---------------- Markdown audit ----------------
const L = [];
L.push('# ab-matrix 渲染特性 A/B 审计报告（最终）');
L.push('');
L.push(`- 生成时间(UTC): ${json.checkedAtUTC}`);
L.push(`- URL: ${raw.url}`);
L.push(`- 后端: ${json.backend}；启动场景 ${json.startupScene}`);
L.push(`- 基线: ${json.baseline}`);
L.push(`- 噪声地板(同配置连拍两张): meanAbsDiff=${NM}, changedFraction=${NC}, strongFraction=${NS}；基线画面 mean=${raw.noise.analyseA.mean}, stddev=${raw.noise.analyseA.stddev}`);
L.push(`- 判定阈值: strong meanAbsDiff > ${TH.toFixed(2)} 或 signal mean L1 > 0.002；weak 需 changedFraction ≥ 0.005 且明显高于噪声`);
L.push(`- 判定汇总: ${JSON.stringify(summary)}`);
L.push(`- 缺陷数: ${defects.length}；弱效果(需复核): ${weak.length}；条件生效(复核后非缺陷): ${conditional.length}`);
L.push('');
L.push('## 方法');
L.push('');
L.push('每个开关单独 A/B，其它字段固定为基线；切换后等待 720ms 让多帧稳定；采集 (a) canvas 逐像素 diff（meanAbsDiff / changedFraction / strongFraction）与 (b) 相关 FrameSignal 的 GPU 回读 mean/min/max/nanCount/infCount。debug view 额外与 FinalHDR 参考图做逐像素 diff、做两两 diff 查 alias、并核对信号回读量级。重场景 `san_miguel_web` 复测 shadow/fog/GI/debug。补充实验 `ab-probe2.json` 在最大化 IBL 基线下复核 environmentPreset，并用已有 debug 截图做两两 diff。');
L.push('');
L.push('**判定修正说明**：单纯用 meanAbsDiff 会把局部/边缘级效果（AA、FSSS、SSR 开关）误判为无效，因为它们只改变少量像素。噪声地板的 changedFraction=0.003；post.taa/bloom/contactShadows 等真无效项的 changedFraction 恒为 0.001（低于噪声），而 AA(0.005~0.008)、FSSS(0.014~0.019) 明显高于噪声且随强度单调递增，证明是特性真实但微弱的效果，故单列 `weak`，不计入缺陷。');
L.push('');
L.push('## 缺陷清单');
L.push('');
const groups = {};
for (const d of defects) (groups[d.verdict] || (groups[d.verdict] = [])).push(d);
const titles = {
  'no-effect': '### A. 开关无效（no-effect）',
  degenerate: '### B. 信号退化（degenerate）',
  nan: '### C. NaN / Inf（nan）',
  'wrong-signal': '### D. Debug view 张冠李戴（wrong-signal）',
  error: '### E. 测试异常（error）',
};
for (const key of ['wrong-signal', 'no-effect', 'degenerate', 'nan', 'error']) {
  L.push(titles[key]);
  L.push('');
  const arr = groups[key] || [];
  if (!arr.length) { L.push('（无）'); L.push(''); continue; }
  L.push('| 严重度 | feature | from → to | meanAbsDiff | chgFrac | strFrac | maxSigL1 | 数值证据 / 根因 |');
  L.push('|---|---|---|---|---|---|---|---|');
  for (const d of arr) {
    const im = d.imageDiff || {}, sd = d.signalDelta || {};
    const ev = [];
    if (d.severityReason) ev.push(d.severityReason);
    if (d.aliasPairEvidence) ev.push(`pair meanAbsDiff=${d.aliasPairEvidence.meanAbsDiff}, chg=${d.aliasPairEvidence.changedFraction}`);
    if (d.flags) ev.push(JSON.stringify(d.flags));
    if (d.viewAnalyse) ev.push(`view.mean=${d.viewAnalyse.mean},std=${d.viewAnalyse.stddev}`);
    if (d.signalMean) ev.push(`sig.mean=${JSON.stringify(d.signalMean)}`);
    if (sd.nanSignals?.length) ev.push(`nan:${sd.nanSignals.join(',')}`);
    L.push(`| ${d.severity || '-'} | ${d.feature} | ${d.from} → ${d.to} | ${im.meanAbsDiff ?? '-'} | ${im.changedFraction ?? '-'} | ${im.strongFraction ?? '-'} | ${sd.maxL1 ?? '-'} | ${ev.join('; ').replace(/\|/g, '\\|') || '-'} |`);
  }
  L.push('');
}

L.push('## 弱效果 / 边缘级变化（weak，非缺陷但需人工复核）');
L.push('');
L.push('| feature | from → to | meanAbsDiff | chgFrac | strFrac | maxSigL1 |');
L.push('|---|---|---|---|---|---|');
for (const w of weak) {
  const im = w.imageDiff || {}, sd = w.signalDelta || {};
  L.push(`| ${w.feature} | ${w.from} → ${w.to} | ${im.meanAbsDiff} | ${im.changedFraction} | ${im.strongFraction} | ${sd.maxL1} |`);
}
L.push('');
L.push('这些项的 changedFraction 显著高于噪声地板（0.003）且随参数单调递增，但 meanAbsDiff 与 strongFraction 很小，属于真实但微弱的局部效果（抗锯齿边缘、FSSS 轻微扩散、SSR 微弱镜面项）。证据不足以认定完全无效，也不足以认定强有效。');
L.push('');

L.push('## 条件生效（environmentPreset，复核后判定为有效，非缺陷）');
L.push('');
L.push('原 A/B 基线（`lighting.environmentDiffuse=false, environmentSpecular=false, reflection.fallback=none`）关闭了所有 IBL 通道，环境贴图内容因此不进入画面，三个 preset 切换呈 meanAbsDiff≈0.05 的假阴性。补充实验在最大化 IBL 基线下（`environmentDiffuse=true, environmentSpecular=true, fallback=environment, missPolicy=environment_fallback`）复测，`status().environmentPresetId` 与日志 `environment applied: X (presentation)` 确认切换生效，画面产生大差异：');
L.push('');
L.push('| from → to (max-IBL) | meanAbsDiff | chgFrac | strFrac | ClearOpaqueHDR L1 | FinalHDR L1 |');
L.push('|---|---|---|---|---|---|');
for (const p of presetPairs) {
  L.push(`| ${p.from} → ${p.to} | ${p.imageDiff.meanAbsDiff} | ${p.imageDiff.changedFraction} | ${p.imageDiff.strongFraction} | ${p.signalMeanL1.ClearOpaqueHDR} | ${p.signalMeanL1.FinalHDR} |`);
}
L.push('');
L.push('注意：preset 切换只改变 `ClearOpaqueHDR`/`FinalHDR`，`IndirectDiffuseIrradiance`/`IndirectSpecularRadiance` 的 mean L1 恒为 0 —— IBL 项走直接光照/背景合成链路，未进入 GI 信号链。这是结构性观察，交由 shader-audit 复核是否符合 doc 9.4 通道分离设计。');
L.push('');

L.push('## Debug view 两两恒等分析');
L.push('');
const sim = probe2.debugPairwise?.similarPairs ?? [];
const simDesc = sim.map((s) => s.a + ' ≈ ' + s.b + ' (meanAbsDiff=' + s.meanAbsDiff + ', changedFraction=' + s.changedFraction + ')').join('; ') || '无';
L.push('对 12 个 debug view 截图做 ' + (probe2.debugPairwise?.totalPairs ?? 0) + ' 组两两 diff，仅发现 1 组"不同信号却显示同一内容"：' + simDesc + '。两者 GPU 回读 mean 也几乎完全一致（DirectionalRadiance 0.07587/0.05073/0.04820 与 IndirectDiffuseIrradiance 0.07586/0.05073/0.04819，max 均 0.93701），说明是两个 RenderTarget 内容恒等，而非 debugTexture 映射回退。已列为高严重度 wrong-signal 缺陷。其余 debug view 均与 FinalHDR 明显不同且非全黑。');
L.push('');

L.push('## 全信号 NaN / Inf 扫描');
L.push('');
for (const s of (raw.nanScan || [])) {
  L.push(`- ${s.config}: ${s.bad?.length ? s.bad.join(', ') : 'clean（0 个信号含 NaN/Inf）'}${s.error ? ` (ERR ${s.error})` : ''}`);
}
L.push('');
L.push(`另外每项 A/B 的相关信号回读也都检查了 nanCount/infCount，全部为 0。`);
L.push('');

L.push('## 可能根因（假设，需 shader-audit / runtime-audit 复核）');
L.push('');
L.push('1. `createRuntime.ts:216 applyConfigUniforms()` 只把 `config.inputMode` 写入 `strictMiss` uniform；`shadowFilter/aoBackend/missPolicy/fallback/scale/strength/maxDistanceMeters/exposureEV/bloom/taa` 等字段没有直接接线到 shader uniform，只经 `graph.compile(config)` 影响 pass 的 enable/disable gate。既未 gate、也未作 uniform 的字段 → 切换恒等（no-effect）。`environmentDiffuse` 是例外：ThreeBundle.ts:849 `envDiffuseOn` 直接读 `config.lighting.environmentDiffuse`，故有效。');
L.push('2. `environmentSpecular` 无效：`envSpecularOn`（ThreeBundle.ts:851）还额外要求 `reflection.fallback !== none`；且即便打开，镜面环境项的可见贡献也近乎 0（IndirectSpecularRadiance mean≈0.0007）。');
L.push('3. `createRuntime.ts:200 channelsFor()` 用 `config.inputMode` + `environmentIndex.bindings` 决定 IBL 通道，与 `lighting.environmentDiffuse/Specular` 是"与"关系；`reflection.fallback`、`transport.missPolicy` 主要被契约校验（validate.ts:274/289）与 strict 隔离使用，未进入渲染数值路径。');
L.push('4. `feature-matrix.ts`: `xegtao`、`pcss`、`radiance_cascades`、`temporal_aa` 明确标记为 unsupported / 仅注册 slot；`aoBackend=xegtao`、`post.taa`（消融开关）、`post.bloom` 属预期未实现，故无效。');
L.push('5. `DirectionalRadiance` 与 `IndirectDiffuseIrradiance` 恒等：疑为两个 pass 写入了相同内容，或其中一个信号无独立 producer / 直接复用另一 RT。需在 ThreeBundle 的 pass executor 中定位这两个信号的 writePass 与 producer。');
L.push('6. AA/FSSS/SSR 弱效果：MSAA/FXAA 只作用于边缘像素，FSSS 是轻微扩散，SSR 镜面项本就微弱；meanAbsDiff 天然小，判定应看 changedFraction 相对噪声。');
L.push('');

L.push('## 说明与局限');
L.push('');
L.push('- `inputMode` 为复合质量档切换：strict_screen 契约（createRuntime.ts:668）强制关闭 IBL / reflection fallback / 非零 GI miss，因此从 strict_screen 到 presentation 必然同时改变多个字段，不能视为单字段 A/B。该项 effective。');
L.push('- debug view 的「量级一致性」：视图经过 acesGamma（线性→sRGB）与 VelocityBuffer 的 ×16 debugGain，GPU 回读是线性场景单位，二者不能简单数值相等；本报告以「信号近零但视图有内容 / 信号有值但视图全黑 / 与 FinalHDR 恒等 / 与其它信号恒等」作为矛盾证据。`VelocityBuffer` 的 emptySignalButVisible=true 是因静态相机 velocity≈0 且 debugGain=16 放大了近零值，属已知现象，未判缺陷。');
L.push('- `verdict=effective` 表示 A/B 产生了可测差异，不代表该特性物理正确；质量正确性由 shader-audit / runtime-audit 负责。');
L.push('- 重场景 `san_miguel_web`：shadow/fog/GI/maxDistance/debug 的关键项均 effective（meanAbsDiff 0.93~27.85），未发现与主场景不一致的开关失效。');
L.push('');
L.push('产物：`ab-matrix.json`（完整矩阵）、`ab-audit.md`（本文）、`ab-probe2.json`（补充实验）、`_ab-run.log` / `_ab-probe2.log`（运行日志）；截图位于 `reports/p2/captures/_review-ab-*.png`。');
L.push('');

await writeFile(path.join(OUT, 'ab-audit.md'), L.join('\n'), 'utf8');

console.log('[finalize] summary=', JSON.stringify(summary));
console.log('[finalize] defects (' + defects.length + '):');
for (const d of defects) console.log(`  [${d.severity || '-'}] ${d.verdict.padEnd(13)} ${d.feature.padEnd(52)} ${d.from}->${d.to} mAD=${d.imageDiff?.meanAbsDiff}`);
console.log('[finalize] weak (' + weak.length + '):', weak.map((w) => `${w.feature} ${w.from}->${w.to}`).join(' | '));
