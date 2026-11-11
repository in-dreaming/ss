import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT } from '../cook/util.mjs';

/**
 * Final ab-matrix consolidation after the runtime-audit / shader-audit
 * reconciliation. Applies every independently verified correction to
 * ab-matrix.json and REWRITES ab-audit.md as a single consistent report.
 * Data: ab-probe2.json, ab-probe3.json, ab-reconcile.json,
 *       ab-capture-sweep.json, ab-vb-debug.json.
 */
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const j = JSON.parse(await readFile(path.join(OUT, 'ab-matrix.json'), 'utf8'));
const p2 = JSON.parse(await readFile(path.join(OUT, 'ab-probe2.json'), 'utf8'));
const p3 = JSON.parse(await readFile(path.join(OUT, 'ab-probe3.json'), 'utf8'));
const rec = JSON.parse(await readFile(path.join(OUT, 'ab-reconcile.json'), 'utf8'));
const sweep = JSON.parse(await readFile(path.join(OUT, 'ab-capture-sweep.json'), 'utf8'));
const vb = JSON.parse(await readFile(path.join(OUT, 'ab-vb-debug.json'), 'utf8'));

const find = (feature, from, to) => j.matrix.find((r) => r.feature === feature && (from === undefined || r.from === from) && (to === undefined || r.to === to));
const correctionLog = [];
const fix = (r, patch, why) => {
  if (!r) { correctionLog.push({ result: 'NOT FOUND', why }); return; }
  const before = r.verdict;
  Object.assign(r, patch);
  correctionLog.push({ feature: r.feature, from: r.from, to: r.to, before, after: r.verdict, why });
};

// ---- A. Verdict corrections (all independently verified) ------------------
fix(find('lighting.shadowFilter', 'hard', 'pcf'), {
  verdict: 'weak', severity: undefined,
  note: 'captureImage hard↔pcf = meanAbsDiff 0.1225 / changedFraction 0.00526：真实但微弱的 PCF 边缘效果；element screenshot 的 0.13 被 HUD 噪声淹没。三态实际只有 2 种行为：{pcf} 与 {hard,pcss}。',
}, 'E2 + captureImage sweep：hard↔pcf 是真实弱差异');

fix(find('lighting.environmentSpecular', 'false', 'true'), {
  verdict: 'effective', conditional: true, severity: undefined,
  note: '耦合门控（ThreeBundle.ts:851-853 envSpecularOn = !strict && channels.specularRadiance && environmentSpecular && reflection.fallback!=="none"）。单独翻本字段 A↔B = 0（假阴性）；与 fallback=environment 同开时 A↔D = meanAbsDiff 2.289 / changedFraction 0.086（E3 实测）。字段非死配置，是条件生效。',
}, 'E3：单翻假阴性，两者同开才有效');

fix(find('reflection.fallback', 'none', 'environment'), {
  verdict: 'effective', conditional: true, severity: undefined,
  note: '耦合门控：单独翻 fallback A↔C = 0（假阴性）；与 environmentSpecular=true 同开 A↔D = 2.289。另 E3 确认 "environment"≡"probe" 输出逐位相同，且该字段实际作用于 P10 IBL 镜面而非 SSR 回退（runtime-audit R-03），已另列 enum-collision 缺陷。',
}, 'E3：耦合门控，单翻假阴性');

fix(find('dead-config.lighting.shadowFilter', 'pcf', 'pcss'), {
  verdict: 'weak', classification: 'effective-or-weak (pcss≡hard 的 PCF 边缘差异)', severity: undefined,
  note: 'captureImage pcf↔pcss = 0.1225 / 0.00526，与 hard↔pcf 完全相同——因为 pcss 静默退化为 hard。非"pcss 生效"，而是"关掉 PCF 回到 hard"。',
}, 'captureImage sweep：pcf→pcss 是 weak，非 no-effect');

fix(find('debug.DirectionalRadiance'), {
  verdict: 'degenerate', severity: '中',
  note: '与 IndirectDiffuseIrradiance 稳态逐像素相等（GPU mean 0.07587 vs 0.07586，max 均 0.93701）不是 RT 复用/串台。E4 瞬态阶跃证实：setPaused+stepFrame 下 transport.scale 0.5→1.0 第 0 帧两信号 L1=0.09701 明显分歧，随后按 ≈0.6/帧（historyWeight）收敛回 0。属两个独立 RT 的 P07b 时域收敛到不动点，机理见 shader-audit A2（时域链路无多帧增益）。原 wrong-signal 定级撤销。',
}, 'E4 瞬态复现 shader-audit：独立 RT + 时域收敛，非 wrong-signal');

fix(find('debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance'), {
  verdict: 'degenerate', severity: '中',
  note: '两个语义不同信号的 debug view 稳态恒等（element 两两 diff meanAbsDiff=0.03/chg=0），GPU 回读亦恒等；E4 证明根因是 P07b 时域收敛到不动点而非 RT 复用。属"时域退化"，原 wrong-signal 定级撤销。',
}, 'E4：定级改为时域退化');

fix(find('debug-consistency.VelocityBuffer'), {
  verdict: 'effective', severity: undefined,
  note: '撤销：ab-vb-debug.json 用 captureImage() 复核，静止时 VelocityBuffer debug view 是纯黑（mean=0/stddev=0/nonBlackFraction=0），与 GPU 回读 [0,0,0,1] 完全一致；element screenshot 的 9.41（复核 14.51）是 HUD 浮层叠加像素。相机运动时 debug view 显示真实 velocity（6 帧非零）。debug 通道正常，无 wrong-signal 缺陷。',
}, 'ab-vb-debug：element screenshot HUD 假阳性，撤销 wrong-signal');

fix(find('debug.VelocityBuffer'), {
  note: '静止时 GPU 回读 [0,0,0,1] 是正确的静态零；captureImage 复核 debug view 亦为纯黑，运动时显示真实 velocity。element screenshot 的 emptySignalButVisible=true 是 HUD 叠加假象，不成立。',
}, 'ab-vb-debug：澄清 HUD 假象');

fix(find('specialRT.VelocityBuffer'), {
  note: '静态相机下 RT 恒 [0,0,0,1] 是正确行为；probe3 相机运动 camMoved=5.0364 时 max[0] 出现 0.0018~0.0168 非零运动向量，证明 P03 velocity pass 真实写入（team-lead 的 no-op 怀疑不成立）。captureImage 复核 debug view 静止纯黑、运动有内容，一致。',
}, 'probe3 + ab-vb-debug：pass 有效，debug 通道正常');

// ---- B. New defect entries -------------------------------------------------
j.matrix.push({
  feature: 'lighting.shadowFilter.pcss', from: 'hard', to: 'pcss', kind: 'enum-degenerate',
  verdict: 'no-effect', severity: '低', classification: 'honest (unsupported slot, silent hard-tap fallback)',
  imageDiff: rec.E2_shadowFilter?.hard_vs_pcss || { comparable: true, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 },
  signalDelta: { maxL1: 0, per: {}, nanSignals: [], degenerate: [] },
  note: 'captureImage hard↔pcss = 0/0/0（逐位相同）：config 提供第三个枚举 pcss 但静默退化为 hard tap，未实现 PCSS（feature-matrix: pcss = unsupported，direct_shadow_pcf reason 明写 no PCSS）。诚实无效，但 UX 上枚举值静默退化值得单列。',
  captures: ['reports/p2/captures/_review-ab-reconcile-sf-hard.png', 'reports/p2/captures/_review-ab-reconcile-sf-pcss.png'],
});

j.matrix.push({
  feature: 'reflection.fallback.enum-collision', from: 'environment', to: 'probe', kind: 'enum-degenerate',
  verdict: 'degenerate', severity: '中',
  imageDiff: rec.E3_coupling?.D_vs_E_envVsProbe || { comparable: true, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 },
  signalDelta: { maxL1: 0, per: {}, nanSignals: [], degenerate: ['fallback'] },
  note: 'E3 实测 fallback="environment" 与 "probe" 输出逐位相同（captureImage 0/0/0）；两者 ClearOpaqueHDR.mean 完全一致 [0.16591,0.10777,0.09995,1]。两个不同枚举值静默恒等；且该字段实际作用于 P10 IBL 镜面而非 SSR 回退（runtime-audit R-03）。',
  captures: ['reports/p2/captures/_review-ab-reconcile-cpl-D_on_env.png', 'reports/p2/captures/_review-ab-reconcile-cpl-E_on_probe.png'],
});

// ---- C. Meta / summary / defects ------------------------------------------
j.phase = 'P3-ab-matrix (final, reconciled)';
j.checkedAtUTC = new Date().toISOString();
j.supplementaryProbe3 = 'ab-reconcile.json, ab-capture-sweep.json, ab-vb-debug.json';
j.noise = j.noise || {};
j.noise.captureImageControlDiff = rec.E1_noise?.captureImage;
j.noise.elementScreenshotControlDiff = rec.E1_noise?.elementScreenshot;
j.noise.note = 'element screenshot 含 HUD 浮层叠加（同配置连拍 meanAbsDiff=0.411/changedFraction=0.00571，且遮挡画面使 mean 65.47 vs captureImage 96.62）；captureImage() 为纯画布、同配置逐位 0 差异。A/B 的 from/to 均含相同 HUD，相对 diff 结论不受影响；captureImage sweep 26 项中 25 项与 element 分档一致，16 个 no-effect 项逐位 0、6 个 weak 项真实弱差异。';
j.inputModeCheck = rec.inputMode;
j.correctionLog = correctionLog;

const summary = {};
for (const r of j.matrix) summary[r.verdict] = (summary[r.verdict] || 0) + 1;
j.summary = summary;
const DEFECT_VERDICTS = ['no-effect', 'degenerate', 'nan', 'wrong-signal', 'error'];
j.defects = j.matrix.filter((r) => DEFECT_VERDICTS.includes(r.verdict));
await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-matrix.json'), JSON.stringify(j, null, 2), 'utf8');

// ---- D. Rewrite ab-audit.md (single consistent report) --------------------
const L = [];
const push = (s) => L.push(s);
push('# ab-matrix 渲染特性 A/B 审计报告（最终 · 对账修订版）');
push('');
push(`- 生成时间(UTC): ${j.checkedAtUTC}`);
push(`- URL: ${j.url}；后端 ${j.backend}；启动场景 ${j.startupScene}`);
push(`- 基线: ${j.baseline}`);
push(`- 数据来源: 主矩阵 + ${j.supplementaryProbe} + ${j.supplementaryProbe2} + ${j.supplementaryProbe3}`);
push(`- 判定汇总: ${JSON.stringify(summary)}；缺陷 ${j.defects.length} 项`);
push('');
push('## 0. 结论摘要');
push('');
push('本报告经过两轮队友对账与独立复核（ab-reconcile / ab-capture-sweep / ab-vb-debug），撤销了 3 处假阳性、修正了 4 处假阴性、新增 2 项枚举退化缺陷。最终缺陷清单如下（完整 49+ 项矩阵见 ab-matrix.json）：');
push('');
push('| verdict | 严重度 | feature | 关键数值 |');
push('|---|---|---|---|');
const sevOrder = { 高: 0, 中: 1, 低: 2, undefined: 3 };
for (const d of [...j.defects].sort((a, b) => (sevOrder[a.severity] ?? 3) - (sevOrder[b.severity] ?? 3))) {
  const im = d.imageDiff || {}, sd = d.signalDelta || {};
  push(`| ${d.verdict} | ${d.severity || '-'} | ${d.feature} ${d.from}→${d.to} | mAD=${im.meanAbsDiff ?? '-'} chg=${im.changedFraction ?? '-'} sigL1=${sd.maxL1 ?? '-'} |`);
}
push('');
push('## 1. 方法与环境');
push('');
push('每个开关单独 A/B，其它字段固定为 presentation 基线；切换后等待 720ms 让多帧稳定；采集 (a) canvas 逐像素 diff（meanAbsDiff / changedFraction / strongFraction）与 (b) 相关 FrameSignal 的 GPU 回读 mean/min/max/nanCount/infCount。debug view 额外与 FinalHDR 参考图做逐像素 diff、两两 diff 查恒等、核对信号回读量级。重场景 `san_miguel_web` 复测 shadow/fog/GI/debug。');
push('');
push('**噪声源修正（对账要点）**：`page.locator("#viewport canvas").screenshot()` 是页面裁剪，HUD 浮层（含 configHash/frameIndex 文本）叠加在 canvas 包围盒内 —— 同配置连拍即产生 meanAbsDiff=0.411 / changedFraction=0.00571 的噪声，且遮挡画面使画面 mean 从 96.62（纯画布）降到 65.47。`window.__P2_RUNTIME.captureImage()`（renderer.domElement.toDataURL，纯画布像素）同配置连拍**逐位 0 差异**。');
push('');
push('由于 A/B 的 from/to 两张都含相同 HUD，相对 diff 结论不受影响；用 captureImage 重跑 26 项（ab-capture-sweep.json）后 **25 项与 element 分档一致**：16 个 no-effect 项全部逐位 0 差异、6 个 weak 项仍是真实弱差异（0.161~0.656，单调递增）、3 个 effective 对照 24.69/38.82/169.43。唯一系统性影响是"全黑信号的 debug view 绝对值"被 HUD 误读（见第 6 节）。');
push('');
push('**判定分档**：`effective`（meanAbsDiff>0.66 或信号 mean L1>0.002）、`weak`（局部/边缘级真实弱差异，非缺陷）、`no-effect`（画面与信号均在噪声水平，缺陷）、`degenerate`（信号恒等/枚举退化/时域退化，缺陷）、`nan`（缺陷）、`wrong-signal`（debug view 恒等/串台，缺陷）。');
push('');
push(`**输入模式确认**：主 A/B 全程 status().inputMode='live'（从未调用 setInputMode），故不存在 runtime-audit 指出的 replay 模式覆盖 config 使 exposureEV/IBL 失效的混杂变量。config.inputMode 是 quality profile，与 InputSourceMode(live/replay/scripted) 是两回事。`);
push('');
push('## 2. 缺陷清单（最终）');
push('');
const groups = {};
for (const d of j.defects) (groups[d.verdict] || (groups[d.verdict] = [])).push(d);
const titles = { 'no-effect': '### A. 开关无效（no-effect）', degenerate: '### B. 退化 / 恒等（degenerate）', nan: '### C. NaN / Inf', 'wrong-signal': '### D. debug view 串台', error: '### E. 测试异常' };
for (const key of ['degenerate', 'no-effect', 'nan', 'wrong-signal', 'error']) {
  push(titles[key]); push('');
  const arr = groups[key] || [];
  if (!arr.length) { push('（无）'); push(''); continue; }
  push('| 严重度 | feature | from → to | mAD | chgFrac | strFrac | maxSigL1 | 数值证据 / 根因 |');
  push('|---|---|---|---|---|---|---|---|');
  for (const d of arr) {
    const im = d.imageDiff || {}, sd = d.signalDelta || {};
    const ev = [d.severityReason || d.note || '-'].join('; ').replace(/\|/g, '\\|').slice(0, 260);
    push(`| ${d.severity || '-'} | ${d.feature} | ${d.from} → ${d.to} | ${im.meanAbsDiff ?? '-'} | ${im.changedFraction ?? '-'} | ${im.strongFraction ?? '-'} | ${sd.maxL1 ?? '-'} | ${ev} |`);
  }
  push('');
}
push('## 3. 弱效果（weak，非缺陷但需人工复核）');
push('');
push('| feature | from → to | captureImage mAD | chgFrac |');
push('|---|---|---|---|');
for (const s of sweep.items.filter((i) => i.captureVerdict === 'weak')) {
  push(`| ${s.feature} | ${s.from} → ${s.to} | ${s.imageDiff.meanAbsDiff} | ${s.imageDiff.changedFraction} |`);
}
push('');
push('captureImage（噪声逐位 0）下这些项仍有非零且随参数单调递增的局部差异，证明是真实但微弱的边缘效果（AA 边缘、FSSS 轻微扩散、SSR 微弱镜面项、PCF 滤波边缘），不是 HUD 噪声伪造。');
push('');
push('## 4. 条件生效 / 耦合门控（复核后非死配置）');
push('');
push('### environmentPreset（probe2）');
push('');
push('原基线 IBL 通道关闭致假阴性（0.05）。最大化 IBL 基线下 status.environmentPresetId 与日志确认切换生效：');
push('');
push('| from → to (max-IBL) | mAD | chgFrac | ClearOpaqueHDR L1 | FinalHDR L1 |');
push('|---|---|---|---|---|');
for (const p of p2.presetMaxIBL?.pairs || []) push(`| ${p.from} → ${p.to} | ${p.imageDiff.meanAbsDiff} | ${p.imageDiff.changedFraction} | ${p.signalMeanL1.ClearOpaqueHDR} | ${p.signalMeanL1.FinalHDR} |`);
push('');
push('preset 只改变 ClearOpaqueHDR/FinalHDR，IndirectDiffuse/Specular mean L1 恒为 0 —— IBL 项走直接光照/背景合成链路，未进入 GI 信号链（与 shader-audit S6 一致）。');
push('');
push('### environmentSpecular × reflection.fallback（E3 耦合门控）');
push('');
push('`envSpecularOn = !strict && channels.specularRadiance && environmentSpecular && reflection.fallback!=="none"`（ThreeBundle.ts:851-853）。默认/BASE 下 envSpecular=false 且 fallback=none，单独翻任一字段必然 0 差异：');
push('');
push('| 组合 | mAD | chgFrac |');
push('|---|---|---|');
for (const k of ['A_vs_B_singleEnvSpec', 'A_vs_C_singleFallback', 'A_vs_D_bothOn', 'D_vs_E_envVsProbe']) {
  const d = rec.E3_coupling[k];
  push(`| ${k} | ${d.meanAbsDiff} | ${d.changedFraction} |`);
}
push('');
push('单翻各 0/0/0（假阴性）；两者同开 A↔D=2.289/chg 0.086，ClearOpaqueHDR.max[2] 1.944→3.437（Δ1.49）。真正缺陷另列：`reflection.fallback.enum-collision`（environment≡probe 逐位相同）与 runtime-audit R-03（fallback 落在 P10 IBL 镜面而非 SSR 回退）。');
push('');
push('### shadowFilter 三态（E2 + sweep）');
push('');
push('captureImage 下三态实际只有 **2 种行为**：{pcf} 与 {hard, pcss}。');
push('');
push('| 对比 | mAD | chgFrac | 含义 |');
push('|---|---|---|---|');
push(`| hard ↔ pcf | ${rec.E2_shadowFilter.hard_vs_pcf.meanAbsDiff} | ${rec.E2_shadowFilter.hard_vs_pcf.changedFraction} | 真实弱 PCF 边缘差异（weak） |`);
push(`| hard ↔ pcss | ${rec.E2_shadowFilter.hard_vs_pcss.meanAbsDiff} | ${rec.E2_shadowFilter.hard_vs_pcss.changedFraction} | 逐位相同 → pcss 静默退化为 hard |`);
push(`| pcf ↔ pcss | ${rec.E2_shadowFilter.pcf_vs_pcss.meanAbsDiff} | ${rec.E2_shadowFilter.pcf_vs_pcss.changedFraction} | = hard↔pcf（因 pcss=hard） |`);
push('');
push('故 `lighting.shadowFilter` hard→pcf 判 weak；新增 `lighting.shadowFilter.pcss` 缺陷（诚实 unsupported 但枚举静默退化）。');
push('');
push('## 5. 死配置字段分类（probe3 B1）');
push('');
push('16 个疑似死配置逐项 A/B 全部 no-effect（captureImage sweep 逐位 0）。按 team-lead 要求区分：');
push('');
const dc = (p3.deadConfig || []);
const honest = dc.filter((d) => d.classification === 'honest');
const sdead = dc.filter((d) => d.classification === 'supported-but-dead');
const undecl = dc.filter((d) => d.classification === 'undeclared-slot');
push(`- **诚实无效（合同标 unsupported/planned 或 reason 明说未实现，${honest.length} 项）**：${honest.map((d) => `${d.feature}(${d.from}→${d.to})`).join('、')}`);
push(`- **标 supported 却无效（缺陷，${sdead.length} 项）**：${sdead.map((d) => `${d.feature}(${d.from}→${d.to})`).join('、')}。注意：是细分参数字段未接线，特性主开关（fog.mode / fsss）本身有效。`);
push(`- **未声明静默槽位（config 有字段、feature-matrix 未提及也未实现，${undecl.length} 项）**：${undecl.map((d) => d.feature).join('、')}`);
push('');
push('## 6. 特殊 RT 与 VelocityBuffer（probe3 B2 + ab-vb-debug）');
push('');
push('| 信号 | GPU mean | GPU max | 是否写入 |');
push('|---|---|---|---|');
for (const s of ['VelocityBuffer', 'ShadowDepth', 'FroxelGrid', 'TransparentAccum']) {
  const r = p3.specialRT[s] || {};
  push(`| ${s} | ${JSON.stringify(r.mean)} | ${JSON.stringify(r.max)} | ${r.written ? '是' : '静态恒零 / 运动时写入'} |`);
}
push('');
push(`**VelocityBuffer 运动专项**：静止 mean/max=[0,0,0,1] 是正确行为；相机拖动 camMoved=${(p3.velocityMotion || {}).camMoved}、orbitEnabled=true 时运动样本 max[0]=0.0018~0.0168 非零（anyNonZeroDuringMotion=true），证明 P03 velocity pass 真实写入 → **team-lead 的「no-op / 全零」怀疑不成立**。`);
push('');
push('**debug view HUD 假象澄清（撤销一处假阳性）**：主矩阵用 element screenshot 测到 VelocityBuffer debug view mean=9.41 而 GPU 回读全零，曾判 wrong-signal。ab-vb-debug.json 用 captureImage() 复核：静止时该 debug view **纯黑**（mean=0/stddev=0/nonBlackFraction=0），element screenshot 的 9.41（复核 14.51）全部是 HUD 浮层叠加像素；相机运动时 debug view 显示真实 velocity（6 帧非零）。故 debug 通道正常，`debug-consistency.VelocityBuffer` 的 wrong-signal **撤销**。');
push('');
push('## 7. GI 两信号时域收敛（E4 + shader-audit 纠正）');
push('');
push('DirectionalRadiance 与 IndirectDiffuseIrradiance 稳态逐像素相等（GPU mean 0.07587 vs 0.07586，max 均 0.93701）**不是 RT 复用/串台**。E4 用 setPaused+stepFrame 做单帧阶跃（transport.scale 0.5→1.0）复现 shader-audit 的瞬态实验：');
push('');
push('```');
push('L1(DR, IDI) 序列: 0.00001, 0.00001, 0.00001 (稳态)');
push('  → 0.09701 → 0.05829 → 0.03506 → 0.02114 → 0.01276 → 0.00776 → 0.00475 → 0.00294 → 0 (收敛)');
push('  → 0 (backend=none, giStrength=0 一起归零)');
push('  收敛比率 ≈ 0.6/帧 = historyWeight = clamp(giStrength*0.35, 0, 0.6)');
push('```');
push('');
push('maxL1=0.09701，两 RT 在阶跃瞬态明显分歧 → 两个独立 RT、P07b 代码真实生效；稳态相等是"每帧 noisy 恒定 → 收敛到不动点"，属 shader-audit A2「时域链路无多帧增益」症状。故 `debug.DirectionalRadiance` 与 `debug-pair.*` 从 wrong-signal 改判 **degenerate（时域退化）**，严重度中。');
push('');
push('## 8. debug view 与 FinalHDR（独立重算）');
push('');
push('| debug signal | mAD vs FinalHDR | chgFrac | 与 FinalHDR 恒等？ |');
push('|---|---|---|---|');
for (const d of rec.debugVsFinalHDR || []) push(`| ${d.signal} | ${d.imageDiff.meanAbsDiff} | ${d.imageDiff.changedFraction} | ${d.identicalToFinalHDR ? '是（FinalHDR 自身，预期）' : '否'} |`);
push('');
push(`12 个中仅 FinalHDR 自身恒等（0.05），其余 11 个均不恒等。跨信号恒等仅 DirectionalRadiance ≈ IndirectDiffuseIrradiance（已改判时域退化）。全信号 NaN/Inf 扫描（4 组配置）与每项 A/B 回读均为 0。`);
push('');
push('## 9. 对账修正记录');
push('');
push('| feature | 原判定 | 修正后 | 依据 |');
push('|---|---|---|---|');
for (const c of correctionLog) {
  if (c.result === 'NOT FOUND') { push(`| (未找到) | - | - | ${c.why} |`); continue; }
  push(`| ${c.feature} ${c.from}→${c.to} | ${c.before} | ${c.after} | ${String(c.why).replace(/\|/g, '\\|')} |`);
}
push('');
push('## 10. 可能根因（假设，需 shader-audit / runtime-audit 复核）');
push('');
push('1. `createRuntime.ts:216 applyConfigUniforms()` 只把 `config.inputMode` 写入 `strictMiss` uniform；多数数值/枚举字段既不 gate pass 也不作 shader uniform → 切换恒等（no-effect）。`environmentDiffuse` 是例外（ThreeBundle.ts:849 直接读 config）。');
push('2. `environmentSpecular`/`reflection.fallback` 是耦合门控（ThreeBundle.ts:851-853），需两者同开；`channelsFor()` 用 inputMode+bindings 决定 IBL 通道，与 config 布尔是"与"关系。');
push('3. `feature-matrix.ts`: `xegtao`/`pcss`/`radiance_cascades`/`temporal_aa` 标 unsupported；`fog_froxel` reason 明写 "no temporal history"（故 fog.historyMaxFrames 无效属诚实）。`fsss_a`/`fog_froxel`/`ssilvb_ao_diffuse` 标 supported，但其细分参数字段未接线。');
push('4. `pcss` 静默退化为 hard tap；`reflection.fallback` 的 environment≡probe、且作用于 P10 IBL 镜面而非 SSR 回退（runtime-audit R-03）。');
push('5. GI 两信号稳态相等是 P07b 时域收敛到不动点（shader-audit A2），不是 RT 复用。');
push('6. AA/FSSS/SSR/PCF 的弱效果只改变少量边缘像素，判定应看 changedFraction 相对噪声；captureImage sweep 已确认其真实性。');
push('');
push('## 11. 说明与局限');
push('');
push('- `inputMode` 为复合质量档切换：strict_screen 契约（createRuntime.ts:668）强制关闭 IBL / reflection fallback / 非零 GI miss，故 strict→presentation 必然同时改变多个字段，不能视为单字段 A/B；该项 effective。');
push('- debug view 的「量级一致性」：视图经 acesGamma（线性→sRGB）与 VelocityBuffer 的 ×16 debugGain，GPU 回读是线性场景单位，二者不能简单数值相等；以「信号近零但视图有内容 / 信号有值但视图全黑 / 与 FinalHDR 恒等 / 与其它信号恒等」作为矛盾证据，并已用 captureImage 排除 HUD 假象。');
push('- `verdict=effective` 表示 A/B 产生可测差异，不代表物理正确；质量正确性由 shader-audit / runtime-audit 负责。');
push('- 重场景 `san_miguel_web`：shadow/fog/GI/maxDistance/debug 关键项均 effective（mAD 0.93~27.85），未发现与主场景不一致的开关失效。');
push('');
push('## 12. 产物');
push('');
push('- `ab-matrix.json`（完整矩阵，含 correctionLog）、`ab-audit.md`（本文）');
push('- `ab-probe2.json`（IBL preset 复核）、`ab-probe3.json`（死配置 + 特殊 RT）、`ab-reconcile.json`（E1-E5 对账）、`ab-capture-sweep.json`（26 项纯画布复测）、`ab-vb-debug.json`（VelocityBuffer debug 复核）');
push('- 运行日志 `_ab-*.log`；截图 `reports/p2/captures/_review-ab-*.png`');
push('');
await writeFile(path.join(OUT, 'ab-audit.md'), L.join('\n'), 'utf8');

console.log('[final] summary=', JSON.stringify(summary));
console.log('[final] defects (' + j.defects.length + '):');
for (const d of j.defects) console.log(`  [${d.severity || '-'}] ${d.verdict.padEnd(12)} ${d.feature.padEnd(50)} ${d.from}->${d.to}`);
console.log('[final] corrections (' + correctionLog.length + '):');
for (const c of correctionLog) console.log(`  ${c.feature || '?'}: ${c.before} -> ${c.after}`);
