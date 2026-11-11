# claims-audit：声称 / 实现 / 验收断言 独立审计

审计范围：`src/contracts/feature-matrix.ts`、`reports/p2/readiness.json`、`tools/verify-p2.ts`、`tools/p2/verify-runtime.mjs`、`tools/p2/verify-render.mjs`、`tools/p2/verify-sanmiguel.mjs`、`tools/verify-p1.ts`、`src/render/pipelines/passSpecs.ts`、`src/render/three/ThreeBundle.ts`（仅核对声称）、`docs/Enjin WebGPU 统一屏幕空间渲染方案.md` §15.3 / §5.1。

审计立场：与主对话初始隔离，只依据磁盘上的文件；后续收到 `shader-audit` 的浏览器 GPU 回读结论用于定级（见 §4）。**未修改 src/、tools/、package.json；未运行 `pnpm verify:*`；未 git commit。**

> **行号基准 / 版本说明**：本报告所有 `文件:行号` 均基于 2026-11-10 23:23 之前的工作树版本（审计时快照）。此后 `verification-hardening` 修改了 `tools/verify-p2.ts`、`tools/p2/verify-render.mjs`、`tools/p2/verify-runtime.mjs`、`src/contracts/feature-matrix.ts`、`reports/p2/readiness.json`、`package.json`（mtime 23:23–23:27），**部分行号已偏移**，例如 `verify-p2.ts` 的 `'M0-M3 milestones are covered'` 由 :106 移至 :132。请按断言名称而非行号定位。修复后的实际状态复核见 §6——**该节为滚动复核：第一次复核（约 23:30）时实现层未改，随后 `shader-fix` / `contract-wiring` 修改了 `ThreeBundle.ts` 与 `feature-matrix.ts`，早期「实现层 100% 未修」的结论已过期，请以 §6 最终版为准**。

结论一句话：**代码侧各特性大体都有真实 GPU pass（实现痕迹齐全），但 `supported` 这个标签绝大多数不是靠「验收真测 GPU 效果」支撑的，而是靠「pass 声明存在 / config 状态回显 / 图像方差 / 读另一份 JSON 的 ok 字段」支撑。`verify:p2` 是一个报告自述一致性检查器，不重新验证任何东西，因此 readiness.json 里一批过期 evidence 数字至今无人发现。更严重的是：`shader-audit` 的 GPU 回读证实 3 个被标 `supported` 的特性在实现层就是 no-op / 数值恒等 / 空壳（fsss_a、P07b short-history resolve、HiZ/AO 前置层），属于确凿的虚假声称，而验收层对它们零断言，从不曾发现。`runtime-audit` 另证实 AA 实现有效（不升级为虚假声称），但发现**基准输入模式 replay 下 VelocityBuffer 恒零、velocity reprojection 完全退化**（S1-7），且同样零验收覆盖。**

---

## 0. 术语与判定口径

- **真测 GPU 效果**：断言读取了 GPU 回读信号（readSignalStats / per-pixel A/B diff）且阈值能区分「有该效果」与「无该效果」。
- **弱断言**：只检查图像非空（mean/stddev）、只数 pass 数量、只检查 config/status 字符串、阈值低到噪声即可通过。
- **恒真 / 循环断言**：断言的真假只取决于被测系统自己的声明（真值表标了 supported → 断言检查它标了 supported），与 GPU 输出无关。
- **断言错误行为**：断言名声称验证 A，实际检查的是 B，或阈值方向在奖励 bug。
- **确凿虚假声称**：`status=supported` 且 reason 给出具体技术承诺，但 GPU 回读证明该效果 no-op / 恒等 / 空壳（依据 `shader-audit` 第四节 A1–A6）。

---

## 1. feature id → 声称 → 实现 → 验收断言 → 是否真测 对照表

声称均来自 `src/contracts/feature-matrix.ts` `FEATURE_MATRIX_P1`（L36-68），P2/P3 只是同一张表的别名（L71-73），P2_GATE_NOTES 在 L76-85。共 **17 个 `supported`** 项。实现痕迹均在 `passSpecs.ts` 与 `ThreeBundle.ts`，下表「实现」列给出可核对位置，不展开逐行 shader（由 shader-audit 负责）。

| feature id | 声称(行) | 代码实现(可核对) | 验收断言(脚本:行) | 断言类型 | 真测 GPU 效果? |
|---|---|---|---|---|---|
| `four_mrt_gbuffer` | :41 | passSpecs:45 `P02_GBuffer`; ThreeBundle:252 | verify-p1.ts:418-420 读 `capability-probe.json` 的 `mrt4ReadbackOk` 布尔 | 转述 P1 探针报告 | 否（P3 现场未重验） |
| `compute_mip_pingpong` | :42 | M0 spike | verify-p1.ts:422-424 读 `computeReadbackOk` / `mipStorageViewOk` 布尔 | 转述 P1 探针报告 | 否 |
| `gpu_timestamp_query` | :43 | M0 spike | verify-p1.ts:425 读 `timestampQueryValid` 布尔 | 转述 P1 探针报告 | 否 |
| `velocity_reprojection` | :45 | passSpecs:46 `P03_Velocity`; ThreeBundle:895-933（P15 重投影在 :1212-1216） | verify-runtime.mjs:163-165 只 `ids.has('P03_Velocity')`; :171-175 `VelocityBuffer` 只有 1 个 producer | **仅 pass 声明存在 / 图结构** | **否（零覆盖）**；实现真有效果，见 §4 |
| `opaque_pbr` | :46 | ThreeBundle:935-977 | 无针对性断言，仅通用 `canvas has real image content` stddev>8 (:180) | 通用图像方差 | 否 |
| `alpha_mask` | :47 | ThreeBundle:588-590, :615-617 `alphaTest/alphaTestNode` | 无专门断言；San Miguel albedo stddev (:354-356) 间接带过 | 通用图像方差 | 否 |
| `direct_shadow_pcf` | :48 | passSpecs:44/54-57; ThreeBundle:786-818 3x3 PCF | verify-runtime.mjs:227-234 shadow off/pcf A/B（相对最实）; :235 `stddev>5`; :237-239 PCF vs hard `changedFraction>0.0005` | A/B diff + **噪声级阈值** | 部分（shadow 有，PCF 几乎无） |
| `msaa4` | :49 | ThreeBundle:526-531 `setSampleCount` | verify-runtime.mjs:271-278 `AA msaa4 state`: `st.mode==='msaa4' && st.msaaSamples===4` | **只检查 config 回显** | **否** |
| `fxaa` | :50 | ThreeBundle:734-776 5-tap FXAA | verify-runtime.mjs:271-278 `AA fxaa state`: `st.fxaaEnabled===true` | **只检查 config 回显** | **否** |
| `environment_hdri_baseline` | :52 | ThreeBundle:850-854, env preset | verify-runtime.mjs:202-206 `environment preset switch renders` `mean>8 && stddev>5` | **切换后截图非空，未比较前后** | 否（近乎恒真） |
| `environment_channel_separation` | :53 | ThreeBundle:850-854 通道 uniform | verify-runtime.mjs:187-190 只查 `environmentChannels` 布尔; :192-194 `\|Δmean\|>0.4 \|\| \|Δstddev\|>0.4` | config + OR 极弱阈值 | 否 |
| `ssilvb_ao_diffuse` | :54 | ThreeBundle:1017-1024 `P07b mix(noisy,previous,0.6)` | verify-render.mjs:102-105 仅 GI mean<2 上界 | 宽松上界（且名实不符） | **否（实现数值恒等，S1-5）** |
| `screen_space_reflection` | :55 | passSpecs:71-75 `P08`; ThreeBundle:921-933 HiZ | 无针对性断言 | — | **否（HiZ 无 mip 链，S1-6）** |
| `fog_analytic` | :57 | ThreeBundle:1157-1196 | verify-render.mjs:87-89 `FogPrefix.a ∈ (0.5, 0.999)` | GPU 回读（下界宽松） | 部分 |
| `fog_froxel` | :58 | passSpecs:80-83; ThreeBundle:1110-1155 | verify-render.mjs:90-98 `FroxelGrid.a<0.95 / min<0.9`、`FroxelInject.a∈(0,0.2)`、`FroxelGrid.b max<1.5` | GPU 回读（相对最实） | 部分 |
| `fsss_a` | :59 | **passSpecs.ts 无 P13 pass**；ThreeBundle:1186-1196 融合代码 | **无任何断言** | — | **否（no-op，确凿虚假声称，S1-4）** |
| `independent_transparency` | :60 | passSpecs:86 `P14`; ThreeBundle:1199-1210, :1233-1234 | verify-runtime.mjs:163-165 `ids.has('P14_Transparency')`; :171-175 `TransparentAccum` 1 producer | **仅 pass 声明存在 / 图结构** | **否（零覆盖）**；实现真有效果，见 §4 |

补充事实：`tools/p2/verify-render.mjs:33-37` 的 `SIGNALS` 列表为 `GBuffer, FogPrefix, FroxelGrid, FroxelInject, DirectionalRadiance, IndirectDiffuseIrradiance, ClearOpaqueHDR, FoggedHDR, FinalHDR, History, GIHistory`——**不含 `VelocityBuffer`、`TransparentAccum`、`ShadowDepth`**。而 `ThreeBundle.ts:119,139` 的 `readSignalStats` / `SPECIAL_SIGNALS` 明确支持读取它们。即：**不是 harness 没能力读，是验收脚本没读**。

`planned` / `unsupported` 项（`motion_contract`、`shared_representation`、`transparent_particles`、`temporal_aa`、`xegtao`、`pcss` 等）与 gateNotes 表述基本一致，未见把 planned 冒充 supported 的情况；`verify-p2.ts:64-73` 对 planned/unsupported 的检查也只是数量与 reason 非空（弱，但方向正确）。

---

## 2. 确认的问题清单（按严重度）

### S1 — 严重：`supported` 由「验收根本没测 GPU 效果」支撑，或实现层就是空壳

**S1-1 `msaa4` / `fxaa` 标 supported，验收只检查 config 状态回显**
- 证据：`feature-matrix.ts:49-50`（声称 "WebGPURenderer applies 4 samples"、"contrast-guided 5-tap edge blur"）；`verify-runtime.mjs:271-278` 的 4 个 `AA <mode> state` 断言全部只比较 `status().antialiasing` 的 `mode/msaaSamples/fxaaEnabled` 字符串与数字，`aaResults` 截图被采集后**从未用于任何断言**。
- `readiness.json:70` 据此写 "off / msaa4 / fxaa / msaa4+fxaa all switch MSAA samples on the GBuffer MRT and the P17 FXAA uniform"，`status: done`。
- 判定：把「开关接上了」当成「抗锯齿效果被验证」。这是最典型的「只检查 config 状态而不检查 GPU 输出」。
- 建议：对 `off` vs `msaa4` / `fxaa` 做边缘像素 A/B（斜线/高对比区域的阶梯像素数），或回读 GBuffer 的 `sampleCount` 并断言输出像素确实变化；否则把这两项降为 `planned`（slot wired, effect unverified）或在 reason 里注明「仅验证状态回显」。

**S1-2 `verify:p2` 的核心「P3 gate」断言是自我指涉恒真**
- 证据：`tools/verify-p2.ts:79-86`。`'P3 quality-gate passes are marked supported'` 检查 `statusOf(id) === 'supported'`，`'P3 AA modes are truthful'` 检查 `statusOf('msaa4')==='supported' && ...`。`statusOf` 读的就是 `FEATURE_MATRIX_P1` 自己（:55, :78）。
- 判定：真值表说 supported → 断言检查它说了 supported → 恒真。整个「P3 质量 gate 验收」不接触任何代码、GPU 输出或报告数值。`verify-p2.ts:59` `supported.length >= 10`、:74 `reason !== null`、:106 `'M0-M3 milestones are covered'`（每个 milestone 至少一个 pass 即通过）同样只数数量 / 检查字符串非空——**FSSS 属于 M3，M3 有 P11a/P11/P12/P14，所以「covered」恒真，成了 S1-4 中 P13 缺失的掩护**。
- 建议：改为核对 `render-verification.json` / `runtime-smoke.json` 里逐特性的 GPU 回读证据存在且数值达标（且带新鲜度校验），而不是复读真值表标签 / pass 计数。

**S1-3 `velocity_reprojection` / `independent_transparency` 零 GPU 覆盖（`independent_transparency` 确认不升级；`velocity_reprojection` 的 replay 退化另见 S1-7）**
- 证据：`verify-runtime.mjs:163-165, 171-175` 只查 pass ID 与 producer 数；`verify-render.mjs:33-37` SIGNALS 不含 `VelocityBuffer` / `TransparentAccum`（对比 `ThreeBundle.ts:139` 它们是可读信号）。
- 判定：`feature-matrix.ts:45,60` 标 supported 且 reason 声称「reprojects with previous-frame matrices」「premultiplied-alpha blending / composites over opaque」，但没有任何断言读回这两个 buffer 验证非零 / 数值合理 / 随运动变化。
- **§4 更新**：`shader-audit` 已用 GPU 回读确认这两个 pass 的**实现是真有效果的**（P03 相机 reprojection：运动相机 47% 像素非零、max 0.127 UV；P14 `TransparentAccum` 非零）；`runtime-audit` 进一步给出 `TransparentAccum` live mean `[0.0152,0.0213,0.0273,0.0304]`、`zeroAlphaFraction 0.956`（约 4.4% 像素被半透明面板覆盖），scripted/replay 同样非零、NaN/Inf 全 0。因此 **`independent_transparency` 不升级为确凿虚假声称**，问题仅限验收层漏测；`runtime-audit` 也明确确认 `verify-render.mjs` SIGNALS 漏列这两条成立。P15 静止场景 temporal mix 为条件性 no-op（动态相机真生效），按 shader-audit 结论一律不判为完全 no-op。
- **`velocity_reprojection` 的例外**：`runtime-audit` 发现**基准输入模式 replay 下 VelocityBuffer 逐位恒 `[0,0,0,1]`**（相机确实在动、且已推进到 authored camera cut frame 300 之后仍恒零），即该模式下 reprojection 完全退化 → 单独升级为 **S1-7**。
- 建议：把 `VelocityBuffer`、`TransparentAccum` 加入 `verify-render.mjs` 的 SIGNALS，断言 camera 运动时 velocity 非零且 sky 为零、透明层 alpha∈(0,1) 且合成后确实改变 FinalHDR。

**S1-4 【确凿虚假声称】`fsss_a` 标 supported，但 P13 pass 根本不存在、融合代码是 no-op、config 全是死参数**
- 证据：
  - `feature-matrix.ts:59` `fsss_a` = `supported`，reason 声称 "P12 fused optical-depth-guided 5-tap multiscale spread; pure absorption (T=1) does not blur"；`readiness.json:149` M3 gate note 称 "fused FSSS-A ... implemented"。
  - `src/render/pipelines/passSpecs.ts:42-94` 的 `DEFERRED_PASSES` 共 21 个 pass，**没有 P13**；只在 `passSpecs.ts:84` 的 `P12_FogCompose` label 里写「fused P13 FSSS-A」。
  - `ThreeBundle.ts:1186-1196` 融合代码；`shader-audit` GPU 回读：**fsss=true / strength=0.9 时 FinalHDR.mean 完全不变（0.2056/0.1677/0.1804），FoggedHDR 仅变 1e-4**；`config.fsss` 的 `scale` / `mipLevels` / `spreadScreenFraction` 全是死参数。
  - 验收层：**所有脚本对 FSSS 零断言**；`verify-p2.ts:106` 只检查 M3 有 pass（见 S1-2），`verify-render.mjs` 的 SIGNALS 不含任何 FSSS 信号。
- 判定：这是最硬的一条虚假声称——「pass 不存在 + 效果 no-op + 零验收断言」。`readiness.json:59` 与 §15.3 M3 gate（「FSSS-A、纯吸收不模糊」）都把它当作已实现。
- 建议：`fsss_a` 降为 `planned` / `unsupported`，或补齐真实 P13 pass；去掉 `passSpecs.ts:84` label 里的「fused P13 FSSS-A」以免假装存在；补 FSSS A/B 断言（fsss on/off 应改变 FoggedHDR，且纯吸收 T=1 时按 §693 不模糊）。

**S1-5 【确凿虚假声称 + 断言错误行为】`ssilvb_ao_diffuse` 的 short-history resolve 数值恒等；`GI history is separate` 断言只查上界**
- 证据：
  - `feature-matrix.ts:54` 标 supported，reason 声称 "P07a deterministic 8-tap screen-space gather + P07b short-history resolve"；`passSpecs.ts:64-67` `P07b` 标 `usesHistory: true`。
  - `ThreeBundle.ts:1017-1024` `mix(noisy, previous, historyWeight)`；`shader-audit` 回读：**DirectionalRadiance == IndirectDiffuseIrradiance == GIHistory 三者 mean/min/max 全等（0.07587/0.05073/0.0482）**，`mix` 无增益，根因 `u.jitter` / `u.frame` 是死开关、每帧 GI 采样完全相同。
  - `verify-render.mjs:102-105` 断言名 `'GI resolve is bounded and GI history is separate from FinalHDR'`，实际只 `Math.max(...mean.slice(0,3)) < 2` 的**上界检查**，从不比较 GIHistory 与 IndirectDiffuseIrradiance 是否不同；`render-verification.json:44` 实测两者**完全相同**（"GI mean=0.07587,0.05073,0.0482,1 GIHistory mean=0.07587,0.05073,0.0482,1"）。
  - `readiness.json:186-189` `GI_HISTORY_UNIT_MISMATCH` 声称已修「dedicated giHistory RT ... gated by giHistoryValid」——unit mismatch 可能确已修，但短历史 resolve 无时域增益这一层未披露。（注：`readiness.json:188` 中「P15 改用真实 4-tap clamp」经 shader-audit 确认为真，不在此列，见 §3。）
- 判定：断言名声称「separate」，实际数据完全相同且断言根本不检查分离；实现层 short-history resolve 是恒等。属「断言错误行为 + 虚假声称」。
- 建议：断言改为比较相邻帧 GIHistory 与当前 resolve 的差异 / 检查 jitter 生效；若确实是恒等，把 `passSpecs.ts:66` 的 `usesHistory:true` 与 feature reason 中「short-history resolve」改为如实说明，或降为 `planned`。

**S1-6 【严重夸大】`screen_space_reflection` / `ssilvb_ao_diffuse` 依赖的 ConservativeHiZ / AOFilteredDepth 是空壳**
- 证据：
  - `feature-matrix.ts:55` 标 supported，reason 声称 "P08 fixed-step screen-space march against ConservativeHiZ"；`:54` 声称 "P07a deterministic 8-tap screen-space gather"。
  - `ThreeBundle.ts:915-918` `AOFilteredDepth` 只是 G0.a 点采样拷贝（mean 0.18214 ≈ GBuffer.a 0.18228）；`:921-933` `ConservativeHiZ` 与其 min/max 完全相同且**无 mip 链**；`:975-977` P06 把线性深度当 AO（`1-depth*0.15`）。`config` 的 `aoBackend='shared_ssilvb'` / `contactShadows=true` 无对应实现。
  - 验收层：对 AO / HiZ 零针对性断言；`verify-p2.ts:108-110` 只检查 `AOFilteredDepth` 与 `ConservativeHiZ` **aliasGroup 不同**（图结构），`verify-runtime.mjs:167-170` 同款——这与「HiZ 是否真有金字塔」无关。
- **精确边界（避免误报）**：`shader-audit` 确认 P07a_Transport 与 P08_Specular 的 **rgb 是真效果**（transportNone 使 GI 归零、ssrOff 归零，仅 SSR 的 alpha confidence 通道死）。故这两项**不是完全 no-op**，而是「前置层次空壳 + 算法简化到与 reason 的具体技术承诺不符」。M2 gate 层（gateNotes:79、`M2_ESTIMATOR_NOT_VALIDATED`、gates M2=partial）已诚实声明「first-order approximations」，但**真值表条目级 reason 的「ConservativeHiZ」「8-tap gather」是虚假技术声称**。
- 建议：reason 改为「quarter-res single-tap depth copy, no HiZ mip pyramid; first-order only」；补 HiZ mip 链与 8-tap gather 的 GPU 回读断言，否则降级该两项。

**S1-7 【实现不完整 / 基准模式虚假声称】`velocity_reprojection` 在 replay 基准输入模式下完全退化**
- 证据：
  - `runtime-audit`（探针 `tools/p2/_review-runtime-signals.mjs` / `_review-runtime-replay-vel.mjs` / `_review-runtime-replay-cut2.mjs`，数据 `tools/p2/_review-runtime-signals.json`，结论 `reports/p2/reviews/runtime-audit.md §8`）：
    - live 静止相机 `VelocityBuffer` 逐位 `[0,0,0,1]`（符合无运动）；
    - scripted（相机每帧跳 1m）mean `[0.0065,0.0055,0,1]`、max `[0.037,0.125,0,1]`，仅相机分量、B 通道恒 0；
    - **replay 模式恒 `[0,0,0,1]`**：相机 frame 20→70 位置 `0.0222→0.0808` 单调推进，且已推进到 authored camera cut（replay frame 300，`[0.35,1.55,3.05]→[-0.8,1.7,2.6]`）之后复测仍逐位为零。机理指向 `updateFrameMatrices` 的 `previousCameraWorld` / `prevRow*` 在 replay 路径未产生差分（未定，已同步 `shader-audit` 结合其 A4 排查）。
    - **补强逐帧证据（`runtime-audit` §8.5，定稿后新增）**：replay 连续 4 帧 309→312，相机 x 每帧 Δ`0.00134` 确实在动，而 `VelocityBuffer` 四帧均逐位 `[0,0,0,1]`；并做了受控同帧对照——静态 live 下 RT 全零且 debug 画布纯黑、scripted 运动下两者均非零。因此 **ab-matrix 提出的「debug view 非零 vs 回读全零 = present 层绑定问题」不成立**，是 OrbitControls damping 残余运动造成的时序假象（其已建议撤下）。本条 S1-7 **不引用该 debug-view 矛盾作为佐证**，只依据上述逐帧回读数据。
  - `feature-matrix.ts:45` 标 `supported`，reason 声称 "reprojects with previous-frame matrices; P15 samples history at uv - velocity"；`readiness.json:13` / `:84` 把 deterministic replay 当作已实现并已验收的能力；`readiness.json:48-50` userRequest「补 P3 质量 gates (motion)」标 `status: done`。
  - 验收层：`verify-runtime.mjs:163-165, 171-175` 只查 pass ID 与 producer 数；`verify-render.mjs:33-37` SIGNALS 不含 `VelocityBuffer`；无任何按输入模式分别验证 velocity 的断言。
- 判定：scripted 下非零，故**不是完全虚假**；但 replay 是确定性验证的基准输入模式，该模式下 reprojection 完全不生效，构成「实现不完整 / 针对基准模式的虚假声称」，且验收零覆盖。程度略轻于 S1-4/5/6（实现层 no-op），故单列 S1-7，不并入 `confirmedFalseClaims` 三项。
- **去重说明（供 team-lead 汇总）**：本条与 `runtime-audit` 报告中的 **R-17【中，确认现象 / 机理未定】是同一条发现，不是两条独立缺陷**。最终合并报告应写成一条、互相引用编号（S1-7 ≡ R-17），**不要把同一发现按多份报告累加缺陷计数**。本报告 `findings: 22` 仅指 claims-audit 自身条目数，非团队合并后的缺陷总数。机理未定部分由 `runtime-audit` 交 `shader-audit` 结合其 A4 排查，本报告不替其下结论。
- 建议：在 `verify-render.mjs` SIGNALS 加 `VelocityBuffer`，对 live / scripted / replay **三种输入模式**分别断言相机运动时非零；修复 `updateFrameMatrices` 在 replay 路径的 previous-matrix 差分；在 reason 注明「replay 模式下未生效」或降级该项。

### S2 — 高：弱断言 / 噪声级阈值 / 断言名与行为不符

**S2-1 PCF 断言阈值是噪声级，且 hard/pcf 的 stddev 完全相同**
- 证据：`verify-runtime.mjs:237-239` `'PCF kernel changes shadow edge pixels vs a single hard tap'` 只要求 `pcfDiff.changedFraction > 0.0005`；实测 `runtime-smoke.json:294` = `{"meanAbsDiff":0.09,"changedFraction":0.002,"strongFraction":0.001}`。`:235` `'hard and PCF filters both produce output'` 仅 `stddev>5`，实测 `hard=60.36 pcf=60.36`（完全相同）。
- 判定：0.05% 像素、平均亮度差 0.09 的阈值无法区分「3x3 PCF kernel 生效」与「浮点噪声」。`direct_shadow_pcf` 的 "pcf" 部分实质未被验证。（shader-audit 确认 P01/P05a/P05b 的 shadow/PCF 代码是真效果，故本条只针对验收阈值，不判虚假声称。）
- 建议：提高阈值到与 shadow A/B 同量级（如 `meanAbsDiff>1` 且 `strongFraction>0.01`），并断言 pcf 边缘过渡带宽度大于 hard。

**S2-2 `environment preset switch renders` 近乎恒真**
- 证据：`verify-runtime.mjs:202-206` 切到 `gradient_sky` 后只检查新截图 `mean>8 && stddev>5`，**没有与切换前图像比较**。实测 `gradient mean=126.27 stddev=60.36`。任何非空渲染都能通过，切换是否真的发生无法判定。
- 建议：与切换前 screenshot 做 per-pixel diff 并断言 `changedFraction` 显著。

**S2-3 `strict and presentation differ` 用 OR + 0.4 阈值**
- 证据：`verify-runtime.mjs:192-194` `Math.abs(strict.mean - presentation.mean) > 0.4 || Math.abs(strict.stddev - presentation.stddev) > 0.4`。OR 条件 + 极低阈值，几乎恒真；且 `environment_channel_separation`（四通道独立）本应逐通道验证。
- 建议：逐通道（background/diffuse/specular/giMiss）分别开关并各自做 A/B diff 断言。

**S2-4 断言名声称「KTX2 纹理细节」，实际只测图像方差**
- 证据：`verify-runtime.mjs:354-356` `'San Miguel GBuffer albedo shows real KTX2 texture detail'` 断言为 `albedo.stddev > 25 && nonBlackFraction > 0.2`。无纹理的带阴影几何同样可满足。
- 建议：回读 G0.rgb 并断言高频纹理能量 / 与未绑定纹理的 baseline 做 A/B。

**S2-5 fog 一致性断言阈值宽松，且仍存在「全局均值差」旧模式**
- 证据：`verify-runtime.mjs:258-267` `fogMeanDelta < 8`、`fogFroxelDiff.meanAbsDiff > 0.2 && < 30`（0.2 极低）；`verify-render.mjs:130-132` `'fog modes still produce distinct brightness'` 只检查 `|ΣRGB(froxel) − ΣRGB(off)| > 15` 的全局均值差（与已知先例「analytic vs froxel 均值差 >5」同属一类：用均值差代替数值正确性）。
- 判定：这些断言能证明「雾开关改变了亮度」，不能证明积分器数值正确 / 无蓝色 cast。
- 建议：保留 `verify-render.mjs` 的 FroxelGrid.a/b GPU 回读（当前最实的一类），补 `T ∈ [0,1] 沿路径不增`、`零密度 Iout=Iin`、`纯吸收 FSSS 不模糊` 等 §693 数值不变量断言（后者同时可覆盖 S1-4）。

**S2-6 断言名与断言行为不符：`injection scatter.b reaches alpha`**
- 证据：`verify-render.mjs:93-95` 名称声称 "three-channel radiance intact / scatter.b"，实际检查 `t01.FroxelInject.mean[3] > 0 && < 0.2`（alpha 通道均值小，实测 0.02327），并未检查 b(blue) 通道。`readiness.json:173` 说的却是 `FroxelGrid.b 9.995 -> 0.227`。
- 判定：命名误导；`froxel scatter stays bounded` (:96-98, `FroxelGrid.max[2]<1.5`) 才是 b 通道，但阈值 1.5 相对修复前 9.995 过松。
- 建议：改名并对 b 通道设基于修复前后数值的紧阈值。

**S2-7 大量 `mean>8 && stddev>5` 型「有图像」断言被当作特性证据**
- 证据：`verify-runtime.mjs:179-181, 191, 199, 206, 235, 345`；`verify-sanmiguel.mjs:120-125`（`stddev>5`、`mean∈(5,250)` 即 `ok`）；`verify-render.mjs:160-161`（`GBuffer.rgb max>0.5`）。
- 判定：这类断言只证明「画面非黑」，与具体特性无关。`verify-sanmiguel.mjs` 的 `ok` 完全由 `setSceneOk + 0 GPU 错误 + stddev>5 + mean 范围` 组成，无法证明「纹理正确绑定 / 无扁平帧」以外更深的东西。
- 建议：保留作为 smoke，但不得作为 `supported` 的支撑证据，报告中应标注为「存在性」而非「正确性」。

**S2-8 【断言错误行为 · 假阴性】R-17 新断言的 `camMotion > 0` 判据测的是缓存快照，会确定性误报失败**
- 证据：`verify-render.mjs:351-356, 374` 用 `status().camera.position` 在 4 个连续 `stepFrame()` 样本间算 `Math.hypot` 差作为 `camMotion`，并要求 `camMotion > 0`。但 `status()` 是 `emit()` 时的**缓存快照**，渲染循环只在 `frameIndex % 10 === 0` emit（`createRuntime.ts` 约 :735）。`shader-audit` 实测（探针 `tools/p2/_review-shader-statuslag.mjs`）：16 步内 `frameIndex` 只有 `[11,20]`、camera 只有 2 个不同值、4 样本 `camMotion=0`，而 GPU `VelocityBuffer.mean=[0.00046,0.00001,0,1]` **真实非零**——同断言的两个 velocity 判据（`velReplayMeanMax > 1e-5`、`velReplayPixelMax > 5e-5`，:365-374）都能过，唯独 `camMotion > 0` 确定性假阴性。
- 判定：断言测的不是它以为在测的东西（emit 节流的缓存快照，而非每帧相机运动）。与 S1-2 恒真断言 / S2 系列弱断言同类但**方向相反**：不是「放宽到恒真」，而是「测量通道错误导致确定性失败」，会把已生效的修复误判为失败。属审计后新增断言的残留风险（§6.1），**不改变「实现层已修」结论**。
- 建议（`shader-audit` 已直接发 `verification-hardening`）：删掉 `camMotion > 0` 判据，或改用 raw f16 / `u.cameraMotionUV` 之类真实每帧量；不要依赖 `status()` 缓存快照判定运动。
- 去重：与 `shader-audit` 给 `verification-hardening` / `team-lead` 的是同一条，汇总合并为一条、互相引用编号，不累加缺陷计数。

**S2-9 【断言错误行为 · 假阴性 · 已实测确认】FSSS 新断言 `fsssL1 > 0.002` 用 mean 阈值，实测 0.00057 确定性失败**
- 证据：`verify-render.mjs:237-246` 的 `FSSS GPU A/B` 断言要求 `l1(fsssOff, fsssOn) > 0.002`，其中 `l1()`（:233）按 `FoggedHDR.mean` 3 通道计算。`shader-audit` 精确复刻该判据实测（探针 `tools/p2/_review-shader-fsssl1.mjs`，结论 `shader-audit.md §7「附 2」`）：`fsss {enabled:false,strength:0}` vs `{enabled:true,strength:1}` 的 `FoggedHDR.mean` 3 通道 max 差 = **0.00057 < 0.002** → 断言确定性失败；`FinalHDR.mean` 差仅 `0.00008`；但 `FoggedHDR.max` 通道差 = **0.03906**（激进参数集 `0.13769`），余量 ~20×。
- 判定：FSSS 效应集中在极亮像素，**mean 只有 ~5e-4 级**，用 mean 阈值根本测不到；这是「断言测的不是它以为在测的东西」的假阴性，与 S2-8 同属审计后新增断言的残留风险，且**两条均已由实测确认**。印证 §6.5 保留的 A1 边界「A1 已生效但整体影响仍弱、断言别用 mean 阈值」。
- 建议（`shader-audit` 已直接发 `verification-hardening`）：把判据改为 `FoggedHDR.max` / 极亮 ROI 的 per-pixel diff，不要用 mean。
- 去重：与 `shader-audit` 给 `verification-hardening` 的是同一条，合并为一条互相引用编号，不累加缺陷计数。

**S2-10 【断言错误行为 · 假阴性 · 性质不同】A2 修复改变了被测不变量，`pcfRepeat===0` 确定性失败**
- 证据：`verify-runtime.mjs:363-365, 368-370` 两条 PCF 断言都要求 `pcfRepeat.meanAbsDelta === 0 && pcfRepeat.maxAbsDiff === 0`（同配置两次截图位恒等）。但 A2 修复（`ThreeBundle.ts:913-914` 把 `u.frame` / `u.jitter` 真正写入 shader）后，**同配置不同帧输出不再位恒等**。`shader-audit` 只读 gate 预检实测：repeat `1.776 / 5.3% / 166`（无 double-rAF 基线 `1.823 / 5.6% / 155`，证明与 `captureCanvas` 改动无关），冻结帧 `0/0/0`；相机恒 `[0,1.6,4]`，已排除相机运动 / HUD / 截图时序。
- 判定：这**不是**「度量口径错」（S2-8 的 `status()` 缓存快照、S2-9 的 mean 阈值都是），而是**「实现层修复改变了被测不变量」**——断言依赖的「同配置位恒等」前提本身被一次正确的修复打破了。性质不同，**去重时单列，不要与 S2-8 / S2-9 合并累加**。
- 附带（不必升级）：`pcfEdge`（`1.759 / 5.65% / 140`）与 repeat 量级相当，该 gate 现在靠时域噪声通过、意图已失真；但形式上仍过，**不必升级为「PCF 未实现」**（P01/P05a/P05b 的 shadow/PCF 是真效果，见 §3）。
- 建议：把「位恒等」判据改为「冻结帧 / 固定 jitter 下恒等」或容差阈值；`shader-audit` 已把细节发 `verification-hardening`（报告 §8）。
- 边界：以上均为**只读 gate 预检、非验收**；三个 `verify:*` 报告仍未重跑，§6.3 核心风险不变。

### S3 — 中：`verify:p2` 只读 JSON 不重验 + readiness 是过期快照，数字大面积不一致

**S3-1 `verify:p2` 全程 `readJson`，从不重新验证**
- 证据：`tools/verify-p2.ts` 全文：`:113` m0-spike.json、`:122` runtime-smoke.json、`:151` render-verification.json、`:175` p1/verification.json、`:180` readiness.json，全部 `readJson`；`:160` 只检查 `render.ok && render.errors.length===0`，`:129` 只检查 `runtime.ok`，`:176` 只检查 `p1.failed===0`。`package.json` 的 `verify:p2` 不前置依赖 `verify:runtime` / `verify:render` / `verify:sanmiguel`。
- 判定：直接 `pnpm verify:p2` 会对磁盘上任意陈旧、甚至手工伪造的 JSON 报 `60 passed / 0 failed`。报告过期风险完全不受控。
- 建议：在 `verify:p2` 里校验各报告 `checkedAtUTC` 的新鲜度与相互一致性，并在 CI 中把 `verify:p2` 串在三个 produce 脚本之后；或明确改名为 `verify:p2-report-consistency`。

**S3-2 readiness.json 的 evidence 数字与最终报告不符（旧快照未同步）**
文件 mtime（`stat`）：`readiness.json 10:05:42` **早于**所有验证报告（`san-miguel 10:08:28`、`runtime-smoke 10:10:53`、`render-verification 10:11:13`、`verification 10:11:15`）。readiness 无 `checkedAtUTC` 字段。逐条比对：

| 项 | readiness.json | 实际最终报告 | 差异 |
|---|---|---|---|
| shadow A/B | :27 `mean delta 6.40, changedFraction 0.144, strongFraction 0.103` | `runtime-smoke.json:284` `meanDelta=11.93, meanAbsDiff=11.97, changedFraction=0.217, strongFraction=0.104` | 显著不符 |
| fog means | :35 `119.19 / 127.73 / 126.26` | `runtime-smoke.json:299` `off 119.19 / analytic 127.72 / froxel 126.25` | 末两位偏移 |
| browser checks | :50 `33/33`; :157 `34/34` | `runtime-smoke.json` 实际 34 个 check、全 ok | 同文档内自相矛盾 |
| camera drag / reset | :65 `4.802 m / 0.054 m` | `runtime-smoke.json:329/334` `4.581 m / 0.151 m` | 不符 |
| San Miguel stddev | :75 `stddev 46.32, nonBlackFraction 0.392` | `runtime-smoke.json:369` `stddev 58.13, nonBlack 0.903`；`san-miguel-check.json:12` `stddev 65.92, nonBlack 1` | 三个数互不相同 |
| defects 数 | :4 `six implementation-level defects` | `closedRenderDefects` 实际 **7** 个（:166,171,176,181,186,191,196；decision 漏列 `VIEW_WORLD_SPACE_MISMATCH`） | 少算 1 |
| p2Framework | :156 `55 passed / 0 failed / 1 skipped` | `verification.json:4-7` `60 passed / 0 failed / 1 skipped / 61 total` | 55 vs 60 |
| unitTests | :154 `55 passed / 0 failed` | 与 :156 同为 55，疑似复制粘贴；无对应报告文件 | 无法核对 |

- 判定：readiness 是更早一轮验证的手写快照，最终一轮报告更新后未同步；`verify-p2.ts:192-211` 对这些条目只检查 `status==='done' && evidence.length>0`、`code 存在`、`root.length>0 && fix.length>0`，**从不核对 evidence 里的数字**，因此全部漏过。
- 建议：evidence 改为引用报告字段而非硬编码数字；或在 `verify:p2` 中交叉校验关键数值（shadow delta、camera delta、check 计数、defects 计数）与报告一致。

**S3-3 报告时间戳彼此接近但 readiness 无时间戳**
- `san-miguel 18:08:28Z` → `runtime 18:10:53Z` → `render 18:11:13Z` → `verification 18:11:15Z`，同一会话连续产生，彼此一致；`p1/verification.json 18:07:07Z` 稍早但合理。问题只在 **readiness 无 `checkedAtUTC` 且 mtime 早于全部报告**，无法证明它与最终报告同版。
- 建议：给 readiness.json 加 `checkedAtUTC` / `sourcesHash`，由生成脚本写入而非手写。

### S4 — 中低：诚实边界 / 把「框架能力」写成「质量 gate 通过」

**S4-1 `userRequests` 把「代码侧 pass 接线」标成「质量 gates done」**
- 证据：`readiness.json:48-50` `request: "补 P3 质量 gates (shadow / motion / froxel / transparency)"`, `status: "done"`, `evidence: "21-pass graph ... 33/33 browser checks"`。而 `docs §15.3:877-879` 的 M1/M2/M3 gate 是「参考材质一致 / T01–T08 / T09–T12、T15」，`:883` 明确「不能把未实现子用例记为 passed」。`readiness.json:80-83` `NO_OFFLINE_REFERENCE`(error)、`:135-150` gates M1/M2/M3 = `partial`、`:162` `goSignal=false`。
- 判定：同一文档里「质量 gates done」与「质量 gates NOT passed」并存，措辞把「框架能力/代码接线」当成「质量 gate 通过」。这是任务点名要找的「把框架能力当质量 gate 通过」的表述。叠加 S1-4（FSSS no-op）后，该 request 的 evidence「21-pass graph」更不能作为质量 gate 证据。
- 建议：把该 request 的 `status` 改为 `code_done_gate_open` 或措辞改为「补 P3 对应 GPU pass 接线；质量 gate 仍 open」，与 `gates` / `goSignal` 对齐。

**S4-2 `decision` / `phaseBoundary` / `P2_GATE_NOTES` 中 "quality-gate gaps closed / delivers the M1/M3 gates" 的措辞**
- 证据：`readiness.json:4` "P3 closed the code-side M1/M3 **quality-gate gaps**"、`:163` "P3 delivers the code-side M1/M3 **gates**"；`feature-matrix.ts:78` "P3 closed the code-side M1/M3 blockers: real shadow map + 3x3 PCF, velocity reprojection, ..."。
- 判定：`code-side` 与 `quality-gate` 连用易被读成 gate 已过；真值表本身对每项 reason 的限定（"simplified BRDF"、"first-order"、"no cascades"）反而是诚实的。但结合 S1-4/S1-5/S1-6，「closed the blockers」这一总括性表述掩盖了 3 个仍未实现 / 空壳的效果。
- 建议：统一改为「实现了对应 pass / 关闭了代码侧 blocker；§15.3 质量 gate 未过」，并列出 FSSS / short-history / HiZ 未闭合项。

**S4-3 诚实边界本身是自洽的（应肯定，非问题）**
`gates M1/M2/M3 = partial`、`goSignal=false`、`NO_OFFLINE_REFERENCE` 与 `M2_ESTIMATOR_NOT_VALIDATED` 为 `error`、`T01-T15` 以 `skip` 显式记录（`verify-p2.ts:224`）、`readiness.json:83` "No T01-T15 visual/numerical comparison has been run"、`:163` 明确 "does NOT claim that doc 15.3 milestone quality gates ... have passed"——这些与 `docs §15.3:876-883`、§883「报告保留 skipped 与原因」、`P2_GATE_NOTES:79-83` 一致。**未发现把 M1/M2/M3 直接标 `passed` 或 `goSignal=true` 的情况**。`verify-p2.ts:215-219` 对 `M0=passed / M1-M3≠passed / goSignal===false` 的检查方向也正确（虽然同样只是读字符串）。注意：M2 gate 层的诚实（partial）不能豁免真值表条目级 reason 的虚假技术声称（S1-6）。

---

## 3. 已确认「已修复、不构成误报」的项（避免重复报）

- **已知先例「fog modes produce distinct images 要求 analytic 与 froxel 均值差 >5 实为断言 alpha 覆盖 bug」**：`verify-runtime.mjs:248-267` 已把断言改为「两者必须接近（`fogMeanDelta < 8`）」并加注释明确说明旧断言只在 alpha bug 下才通过；`verify-render.mjs` 用 GPU 回读 `FogPrefix.a / FroxelGrid.a / FroxelInject.a / FroxelGrid.b` 取代。`tools/verify-p1.ts` 中已无该断言（grep `fog|distinct|analytic` 无命中）。**无残留**。但同类的「全局均值差」弱模式仍见于 `verify-render.mjs:130-132`（见 S2-5）。
- **`max(x, min(x, y))` 恒等式**：`ThreeBundle.ts:1218-1231` 注释明确「`max(fogged, min(fogged, previous))` is an identity」，已改为真实 4-tap 邻域 clamp（`lo/hi` 由 `n0..n3` 计算，`clamp(previous, lo, hi)`），`readiness.json:188` 如实记录；`shader-audit` 也确认「不是恒等式，请勿误报」。验收脚本与工具链中未发现同类恒真恒等式残留。**无残留**。
- `feature-matrix.ts` 的 `planned` / `unsupported` 与 `P2_GATE_NOTES` 未见把未实现项冒充 supported。
- **`velocity_reprojection` / `independent_transparency` / `direct_shadow_pcf` / fog 类**：`shader-audit` 确认 P03 相机 reprojection、P14 TransparentAccum、P01/P05a/P05b shadow+PCF、P07a_Transport / P07c / P08_Specular(rgb) / P11 / P12 fog / P02 / P17 / P18 均为真效果。**这些项的问题是验收漏测或阈值过松，不是虚假声称，不要误报**。

---

## 4. teammate GPU 回读结论（已收到，用于定级）

已收到 `shader-audit` 通读 `ThreeBundle.ts` P00–P18 + GPU 回读的结论（详见 `reports/p2/reviews/shader-audit.md` A1–A6 + 第四节），据此定级：

| 原开放项 | 回读结论 | 定级结果 |
|---|---|---|
| `fsss_a` / P13 是否 no-op | **是**：passSpecs 无 P13；FinalHDR.mean 完全不变、FoggedHDR 仅 1e-4；config.fsss 全死参数 | **升级为确凿虚假声称 → S1-4** |
| P07b short-history resolve | **数值恒等**：DirectionalRadiance == IndirectDiffuseIrradiance == GIHistory 三者全等；u.jitter/u.frame 死开关、每帧采样相同 | **升级为确凿虚假声称 → S1-5** |
| ConservativeHiZ / AOFilteredDepth | **空壳**：AOFilteredDepth 是 G0.a 点采样拷贝；HiZ 无 mip 链、min/max 与其相同；P06 把线性深度当 AO | **升级为严重夸大 → S1-6**（P07a/P08 rgb 真效果，非完全 no-op） |
| `msaa4` / `fxaa` 是否真生效 | **是**（`runtime-audit`）：`captureImage()` 逐像素 off↔msaa4 `meanAbsDelta 0.54 / changedFraction 0.00862`、off↔fxaa `0.783 / 0.02001`、msaa4↔msaa4+fxaa `0.656 / 0.0206`，噪声底仅 `0.056–0.135 / 0.00018–0.00048`，远高于噪声 | **不升级为确凿虚假声称**；S1-1 保持「验收未覆盖」 |
| `VelocityBuffer` / `TransparentAccum` 是否非零 | `TransparentAccum` **明确非零**（live mean `[0.0152,0.0213,0.0273,0.0304]`、`zeroAlphaFraction 0.956`，scripted/replay 同样非零）；`VelocityBuffer` live 静止全零（符合）、scripted 非零、但 **replay 恒 `[0,0,0,1]`** | `independent_transparency` **不升级**；`velocity_reprojection` 的 replay 退化 **升级 → S1-7** |
| P15 temporal mix | 静止场景条件性 no-op，动态相机 reprojection 真生效 | 按结论**不判为完全 no-op** |
| 旧 `max/min` 恒等式 | 已修成真实 4-tap clamp，非恒等式 | 确认 §3 无误报 |
| G3 motion / object motion | G3 写入 (0,0)、u.objectMotion 死开关 | 与 `motion_contract` planned、`M1_PREVIOUS_TRANSFORMS_MISSING` 一致，**诚实，非虚假声称** |
| `verify-render.mjs` SIGNALS 漏列 | `runtime-audit` 明确确认成立 | 支撑 S1-3 与 S1-7 |

**AA 为何只能断言状态（补充 S1-1 的能力边界）**：`runtime-audit` 指出 `window.__P2_RUNTIME` 不暴露 `gbuffer.samples`、`readSignalStats('GBuffer')` 也不返回采样数、`GBuffer.mean` 仅差 `4e-5`，因此 `verify-runtime.mjs:271-278` **当前只能断言状态回显，不是脚本偷懒而是 runtime API 没提供可断言的 GPU 量**；`status().antialiasing.msaaSamples` 回显 off→0 / msaa4→4 是对的。修正建议：S1-1 原建议「回读 GBuffer 的 `sampleCount`」需先在 runtime API 暴露该字段，或改用 `captureImage()` 原始画布逐像素 A/B（避开 HUD 叠加）——后者已被 `runtime-audit` 验证可行。AA 实现有效，**不升级为确凿虚假声称**。

---

## 5. 总体建议（按优先级）

1. **立即**：把 `fsss_a` 从 `supported` 降级（`passSpecs.ts` 无 P13、融合 no-op），并在 `readiness.json` / gateNotes 中撤下「fused FSSS-A implemented」；同时纠正 P07b short-history 与 HiZ/AO 的技术声称（S1-4/5/6）；修复 `updateFrameMatrices` 在 replay 路径的 previous-matrix 差分，并在三种输入模式下分别验收 velocity（S1-7）。
2. 把 `supported` 的判定口径从「pass 已接线 / config 有开关」收紧为「有逐特性 GPU 回读或 A/B 像素证据」；否则至少在 `reason` 里注明「效果未经 GPU 验收」。
3. `verify:p2` 增加报告新鲜度 + 关键数值交叉校验，并把三个 produce 脚本纳入前置依赖；把自我指涉的 `statusOf()==='supported'` 断言换成对 GPU 证据文件的核对。
4. 收紧 S2 列出的所有阈值，用「存在性断言」与「正确性断言」分层标注；给 `verify-render.mjs` 的 SIGNALS 补 `VelocityBuffer` / `TransparentAccum` / `ShadowDepth` / FSSS 信号。
5. 统一 readiness / gateNotes 措辞，消除「质量 gates done」与「gates partial / goSignal false」的并存矛盾，并给 readiness 加时间戳与来源哈希；evidence 引用报告字段而非硬编码数字。

---

## 6. 审计后修复状态复核（滚动更新 · 最终版）

> **本节为滚动复核，早期结论已过期**：第一次复核（约 23:30）时实现层未改；随后 `verification-hardening`（#14–#19）、`shader-fix` / `contract-wiring` 陆续落地大量修复。**汇总者请以本节最终版为准**，并据此更正我此前两条消息中「实现层 100% 未修、S1-4/5/6 依旧成立」的表述。

### 6.1 验收层修复（已落地，逐条对应本报告 finding）

| 本报告条目 | 修复位置 | 状态 |
|---|---|---|
| S1-1 AA 只验 config | `verify-runtime.mjs:397-402` 新增 `AA msaa4/fxaa per-pixel A/B differs from off` | **关闭**：脚本已补逐像素 A/B；且 `runtime-audit`（0.54 / 0.783）与 `shader-audit`（0.112 / 0.241 / 0.337）两路独立逐像素数据均证实 AA 实现有效 |
| S1-2 自我指涉恒真 | `verify-p2.ts:78-112` 改为逐特性交叉核对报告里有无匹配 check；`:255-324` 新增 `checkedAtUTC` 新鲜度与跨报告一致性校验 | 大幅缓解（仍读 JSON，但不再纯复读标签） |
| S1-3 SIGNALS 漏列 | `verify-render.mjs:80-85` 补 `VelocityBuffer/TransparentAccum/ShadowDepth`；`:165-178` 新增三信号 GPU 回读断言 | 验收层已修 |
| S2-1 / S2-2 / S2-3 / S2-6 | `verify-runtime.mjs:324-344`（PCF 改 raw canvas + 收紧阈值）、`:290-295`（preset 前后 diff）、`:255-260`（strict diff>1）；`verify-render.mjs:144-150`（命名修正 + b<0.6） | 已修 |
| S3-1 / S3-2 / S3-3 | `verify-p2.ts:255-324` 新鲜度 + readiness `checkedAtUTC` + p3Browser / verification 计数交叉校验 | 已修 |
| S4-1 | `verify-p2.ts:224` `the P3 quality-gate request stays open (code done, §15.3 gate not passed)` | 已修 |
| 新增主动检验实现层的断言 | `verify-render.mjs:235-308`：FSSS A/B(L244)、SSR confidence(L257)、GI temporal(L269/L275)、AO/HiZ(L295-303)、velocity 三模式(L308，注释标 `R-17≡S1-7`) | 已落地，注释直接引用 A1–A6 / S1-4/5/6 / R-17 |
| **新增断言的三条确定性假阴性（均已实测确认）** | ① `verify-render.mjs:351-356, 374` 的 `camMotion > 0` 依赖 `status()` 缓存快照（emit 节流 `frameIndex%10`），实测 4 样本恒 0 而 GPU velocity 真实非零（S2-8）；② `verify-render.mjs:237-246` 的 `fsssL1 > 0.002`（mean L1）实测 `0.00057`（复检 `0.00039`）`< 0.002`（S2-9）；③ `verify-runtime.mjs:363-365, 368-370` 的 `pcfRepeat===0` 同配置位恒等被 A2 修复打破，repeat `1.776/5.3%/166`（S2-10，**性质不同单列**） | 新增 **S2-8 / S2-9 / S2-10**；修法已由 `shader-audit` 发 `verification-hardening` |
| **修正方向已落地 + 只读预检通过（非验收）** | S2-8/S2-9 新判据只读预检：R-17 gate `live 0 / scripted 0.13115 / replay mean 0.00033 / pixelMax 0.00364`（余量 33×/73×），强制 emit 8 步 8 个 `frameIndex`（不强制仅 2 个）；FSSS 新 max-channel gate `0.04102/0.05079 > 0.02` 通过（旧 mean L1 `0.00039≤0.002` 仍会失败） | **预检通过 ≠ 正式验收**：三个 `verify:*` 报告仍未重跑，§6.3 核心风险不变，**不得据此关闭风险** |

### 6.2 实现层与真值表（第一次复核之后新增的改动）

`git status` 现显示 `M src/render/three/ThreeBundle.ts`（23:30 那次复核时**无**此改动）。可见的修复接线：

- `ThreeBundle.ts:280-281, 913-914`：`u.frame` / `u.jitter` 真正写入 → 针对 S1-5（A2 死开关）
- `:286-291, 919-927`：FSSS 真实参数（spread / scale / mipLevels / opticalDepthPower / strength）接线 → 针对 S1-4
- `:312-315, 443-485`：`previousCameraWorld` / `prevRow0-3` 计算 + 显式每帧相机平移（注释点名「R-17 慢速 replay 运动 ~1e-3 m/frame 低于 f16/readback 舍入下限」）→ 针对 S1-7
- `:1041-1077`：P04a `AOFilteredDepth` / P04b `ConservativeHiZ` 重写 → 针对 S1-6
- `:1017-1028`：G3 per-object motion 编码 → 部分针对 `motion_contract`

**真值表已被 contract-wiring 改写（重要更正）**：`feature-matrix.ts` 的 17 项仍全为 `supported`（`status` 未变），但 `ssilvb_ao_diffuse`(:54)、`screen_space_reflection`(:55)、`fsss_a`(:59) 的 **reason 已从「承诺具体技术」改为「如实记录实现缺口」**——逐条列出 A2/A5/S1-5、A3/A5/S1-6、A1/S1-4 的具体缺陷与 first-order 限定（例：fsss_a 现写明「没有独立的 P13 FSSS-A pass、config.fsss 参数未被任何 shader 读取、fsss on/off 下 FinalHDR 不变，效果实质为 no-op」）。因此 **S1-4/5/6 中「reason 作出具体技术承诺但实现 no-op」的「虚假声称」成分已被修正**，这是对我原先结论的重要更正。

仍未改：`passSpecs.ts` 无独立 P13 pass，`:84` label 仍写 `'P12 FogCompose + fused P13 FSSS-A'` → S1-4 的「pass 不存在」子项仍在。

### 6.3 仍未解决的核心风险：验证报告从未重跑

- `reports/p2/runtime-smoke.json` / `render-verification.json` / `verification.json` 的 `checkedAtUTC` 仍为 `18:08–18:11Z`（本地 10:08–10:11），mtime 未变，**修复后从未重新生成**。
- 修复后的代码（ThreeBundle.ts + 三个验收脚本）**从未被验收脚本实际执行验证**；磁盘上仍是旧实现的 `ok=true` 报告，其中 `verification.json` 的 `60 passed / 0 failed` 是旧快照。
- 新增的 FSSS A/B / GI temporal / AO-HiZ / velocity 三模式断言**没有任何对应的运行结果**。
- `verify-p2.ts` 新增的 `checkedAtUTC` 新鲜度校验若运行，恰会因报告陈旧而失败——设计意图正确，但也反证当前报告不代表修复后状态。
- **我未运行 `pnpm verify:*`（约束），不对「正式验收通过」下断言**：以上均为静态核对（`git status` / `grep` / `stat`）。
- **风险定性已精确化**：`shader-audit` 随后用只读 GPU 回读补了一份**独立快照**，证明实现层修复确实生效（见 §6.5）。因此「修复有效性零证据」应更正为「**实现层有效性有独立中间证据，但正式验收产物（`verify:*` 三个报告）仍未刷新**」——§6.3 的核心风险依然成立，只是补上了中间一层证据，**不改变「尚未正式验收」的定性**。

### 6.4 给汇总者的最终更正

1. **更正**我此前两条消息里的「实现层 100% 未修、S1-4/5/6 依旧成立」：实现层已有显式修复接线，真值表 reason 已改为如实记录缺口，「虚假声称」的声称层面已修正；但 `status: supported` 未变、P13 pass 仍无。
2. 修复请分三层表述：① 审计时确认的问题（§1–§2）；② 已落地的代码/脚本修复（§6.1/§6.2）；③ **尚未重跑验证（§6.3）**。不得把 ② 等同于「已修复并通过」。
3. 汇总时按 §6.1 逐条更新各 finding 状态；S1-7 仍与 `runtime-audit` R-17 为同一条，去重计数不变。

---

## 6.5 独立 GPU 快照：实现层确实生效（中间证据，非 `verify:*` 正式验收）

`shader-audit` 用只读 GPU 回读补上独立快照（探针 `tools/p2/_review-shader-fixcheck.mjs` / `_review-shader-r17d.mjs`，结论 `reports/p2/reviews/shader-audit.md §7`；其未跑 `verify:*`、未改 src、未写共享报告）：

| 缺陷 | 独立快照结论 |
|---|---|
| A2 (S1-5) | 已生效：8 帧 `DirectionalRadiance.mean(R)` = `0.07124/0.07187/0.07126/0.07177/0.07132/0.07176/0.07088/0.07133` 逐帧变化（HEAD 为 6 帧逐位相同） |
| A3 (S1-6 部分) | 已生效：`IndirectSpecularRadiance.alpha` `off=0 / on=0.27342`（HEAD 恒 `0.16298` 与开关无关）；`ClearOpaqueHDR` `0.15572→0.15724` |
| A5 (S1-6) | 已生效：`AOFilteredDepth.alpha.mean=0.9728`（真 AO）、`ConservativeHiZ 0.18458` vs AO `0.172` 不再相同；源码已是 16-tap AO + 3 级 HiZ |
| A6 | 已生效：debug 视图 `meanLum=43.86 / max=77`（线性 0.3×255≈77），不再是 ~103 亮灰 |
| A1 (S1-4) | **已生效但整体影响仍弱**：`FinalHDR` on/off `0.1968/0.15792/0.16806 → 0.19649/0.15741/0.16757`，`FoggedHDR.max 1.744→1.632`；**mean 仅 ~0.2% 级，断言别用 mean 阈值** |
| R-17 (S1-7) | 已生效：raw f16 `nonZero≈510957/518400`、`maxAbs=4.49e-4`，8 个 `stepFrame` 全非零；捕获 `u.cameraMotionUV` 每帧赋值 `[0.0011899,0.0001982]`（≈1.19mm，与 0.35m/299 帧吻合） |

**两条边界（汇总必须保留）**：
1. 这是**独立 GPU 快照，不是 `verify:*` 正式验收**；三个验证报告 `checkedAtUTC` 仍旧、仍需 `verification-hardening` 重跑。§6.3 的核心风险（正式验收产物未刷新）**依然成立**；本节只补上「实现层确实生效」的中间证据，**不改变「尚未正式验收」的定性**。
2. `fixcheck` 第一版 R-17 一度读到 `[0,0,0,1]`，经 `r17d` 三重印证（raw f16 + 单帧 stepFrame + `cameraMotionUV` 赋值捕获）确认是 **setInputMode 后未等帧稳定的测量时序伪影，不是修复失败**；`setConfig` 改动后复测仍非零（`nonZero=510554`）。不得把那个零写成「修复无效」。

**转给断言层同事的三条提醒（已直接发 `verification-hardening`）**：
- `verify-render.mjs:245` 的 FSSS 断言用 `fsssL1 > 0.002`（`FoggedHDR` **mean** L1）：**已由 `shader-audit` 精确复刻实测确认**（`_review-shader-fsssl1.mjs`）mean max 差 `0.00057 < 0.002`、确定性失败，而 `FoggedHDR.max` 差 `0.03906`（余量 ~20×）→ 升级为正式 finding **S2-9**；建议改用 `FoggedHDR.max` / 极亮 ROI 的 per-pixel diff 而非 mean 阈值。
- `captureImage()` 连续第二次调用返回空 dataURL（疑 WebGPU canvas 未 `preserveDrawingBuffer` / rAF 交换时序）；`verify-runtime.mjs:107` 用它取原始画布，断言脚本需注意调用时序或重试。
- R-17 的 `setInputMode` 时序伪影同样适用于 `verify-render.mjs:308` 的 velocity 三模式断言：切换输入模式后需等帧稳定再回读，否则会把伪影误判为修复失败。
