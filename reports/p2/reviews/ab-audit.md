# ab-matrix 渲染特性 A/B 审计报告（最终 · 对账修订版）

- 生成时间(UTC): 2026-11-11T07:45:53.670Z
- URL: http://127.0.0.1:5189/；后端 three-webgpu / WebGPU (nvidia / lovelace)；启动场景 t01_color_bounce_box
- 基线: DEFAULT-derived presentation profile; post.taa=false to lower temporal noise
- 数据来源: 主矩阵 + ab-probe2.json + ab-probe3.json + ab-reconcile.json, ab-capture-sweep.json, ab-vb-debug.json
- 判定汇总: {"effective":39,"weak":8,"no-effect":22,"degenerate":3}；缺陷 25 项

## 0. 结论摘要

本报告经过两轮队友对账与独立复核（ab-reconcile / ab-capture-sweep / ab-vb-debug），撤销了 3 处假阳性、修正了 4 处假阴性、新增 2 项枚举退化缺陷。最终缺陷清单如下（完整 49+ 项矩阵见 ab-matrix.json）：

| verdict | 严重度 | feature | 关键数值 |
|---|---|---|---|
| no-effect | 中 | lighting.contactShadows false→true | mAD=0.06 chg=0.001 sigL1=0 |
| no-effect | 中 | lighting.aoBackend none→shared_ssilvb | mAD=0.05 chg=0.001 sigL1=0 |
| no-effect | 中 | lighting.aoBackend none→xegtao | mAD=0.07 chg=0.001 sigL1=0 |
| no-effect | 中 | transport.missPolicy zero_with_confidence→environment_fallback | mAD=0.05 chg=0.001 sigL1=0 |
| degenerate | 中 | debug.DirectionalRadiance FinalHDR→DirectionalRadiance | mAD=43.76 chg=0.805 sigL1=0 |
| degenerate | 中 | debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance DirectionalRadiance→IndirectDiffuseIrradiance | mAD=0.03 chg=0 sigL1=0 |
| no-effect | 中 | dead-config.lighting.aoBackend none→shared_ssilvb | mAD=0.04 chg=0 sigL1=0 |
| no-effect | 中 | dead-config.fsss.variant off→normalized_multiscale_a | mAD=0.05 chg=0.001 sigL1=0 |
| no-effect | 中 | dead-config.fsss.variant normalized_multiscale_a→paper_b | mAD=0.07 chg=0.001 sigL1=0 |
| no-effect | 中 | dead-config.fog.tilePixels 8→32 | mAD=0.06 chg=0.001 sigL1=0 |
| no-effect | 中 | dead-config.fog.depthSlices 16→96 | mAD=0.08 chg=0.001 sigL1=0 |
| no-effect | 中 | dead-config.fog.transmittance scalar→rgb | mAD=0.07 chg=0.001 sigL1=0 |
| no-effect | 中 | dead-config.fog.scatterOpticalDepth false→true | mAD=0.08 chg=0.001 sigL1=0 |
| degenerate | 中 | reflection.fallback.enum-collision environment→probe | mAD=0 chg=0 sigL1=0 |
| no-effect | 低 | post.taa false→true | mAD=0.09 chg=0.001 sigL1=0 |
| no-effect | 低 | post.bloom false→true | mAD=0.08 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.lighting.contactShadows false→true | mAD=0.08 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.transport.missPolicy zero_with_confidence→environment_fallback | mAD=0.08 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.post.bloom false→true | mAD=0.07 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.post.motionBlur false→true | mAD=0.05 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.post.depthOfField false→true | mAD=0.07 chg=0.001 sigL1=0 |
| no-effect | 低 | dead-config.post.autoExposure false→true | mAD=0.24 chg=0.004 sigL1=0 |
| no-effect | 低 | lighting.shadowFilter.pcss hard→pcss | mAD=0 chg=0 sigL1=0 |
| no-effect | - | dead-config.post.taa false→true | mAD=0.09 chg=0.001 sigL1=0 |
| no-effect | - | dead-config.fog.historyMaxFrames 0→16 | mAD=0.04 chg=0 sigL1=0 |

## 1. 方法与环境

每个开关单独 A/B，其它字段固定为 presentation 基线；切换后等待 720ms 让多帧稳定；采集 (a) canvas 逐像素 diff（meanAbsDiff / changedFraction / strongFraction）与 (b) 相关 FrameSignal 的 GPU 回读 mean/min/max/nanCount/infCount。debug view 额外与 FinalHDR 参考图做逐像素 diff、两两 diff 查恒等、核对信号回读量级。重场景 `san_miguel_web` 复测 shadow/fog/GI/debug。

**噪声源修正（对账要点）**：`page.locator("#viewport canvas").screenshot()` 是页面裁剪，HUD 浮层（含 configHash/frameIndex 文本）叠加在 canvas 包围盒内 —— 同配置连拍即产生 meanAbsDiff=0.411 / changedFraction=0.00571 的噪声，且遮挡画面使画面 mean 从 96.62（纯画布）降到 65.47。`window.__P2_RUNTIME.captureImage()`（renderer.domElement.toDataURL，纯画布像素）同配置连拍**逐位 0 差异**。

由于 A/B 的 from/to 两张都含相同 HUD，相对 diff 结论不受影响；用 captureImage 重跑 26 项（ab-capture-sweep.json）后 **25 项与 element 分档一致**：16 个 no-effect 项全部逐位 0 差异、6 个 weak 项仍是真实弱差异（0.161~0.656，单调递增）、3 个 effective 对照 24.69/38.82/169.43。唯一系统性影响是"全黑信号的 debug view 绝对值"被 HUD 误读（见第 6 节）。

**判定分档**：`effective`（meanAbsDiff>0.66 或信号 mean L1>0.002）、`weak`（局部/边缘级真实弱差异，非缺陷）、`no-effect`（画面与信号均在噪声水平，缺陷）、`degenerate`（信号恒等/枚举退化/时域退化，缺陷）、`nan`（缺陷）、`wrong-signal`（debug view 恒等/串台，缺陷）。

**输入模式确认**：主 A/B 全程 status().inputMode='live'（从未调用 setInputMode），故不存在 runtime-audit 指出的 replay 模式覆盖 config 使 exposureEV/IBL 失效的混杂变量。config.inputMode 是 quality profile，与 InputSourceMode(live/replay/scripted) 是两回事。

## 2. 缺陷清单（最终）

### B. 退化 / 恒等（degenerate）

| 严重度 | feature | from → to | mAD | chgFrac | strFrac | maxSigL1 | 数值证据 / 根因 |
|---|---|---|---|---|---|---|---|
| 中 | debug.DirectionalRadiance | FinalHDR → DirectionalRadiance | 43.76 | 0.805 | 0.685 | 0 | DirectionalRadiance 与 IndirectDiffuseIrradiance 两个 RenderTarget 逐像素恒等，至少一个信号未产出独立内容 |
| 中 | debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance | DirectionalRadiance → IndirectDiffuseIrradiance | 0.03 | 0 | 0 | 0 | 两个语义不同信号的 debug view 恒等（meanAbsDiff=0.03, changedFraction=0），信号语义错误 |
| 中 | reflection.fallback.enum-collision | environment → probe | 0 | 0 | 0 | 0 | E3 实测 fallback="environment" 与 "probe" 输出逐位相同（captureImage 0/0/0）；两者 ClearOpaqueHDR.mean 完全一致 [0.16591,0.10777,0.09995,1]。两个不同枚举值静默恒等；且该字段实际作用于 P10 IBL 镜面而非 SSR 回退（runtime-audit R-03）。 |

### A. 开关无效（no-effect）

| 严重度 | feature | from → to | mAD | chgFrac | strFrac | maxSigL1 | 数值证据 / 根因 |
|---|---|---|---|---|---|---|---|
| 中 | lighting.contactShadows | false → true | 0.06 | 0.001 | 0.001 | 0 | 接触阴影开关不影响画面/信号 |
| 中 | lighting.aoBackend | none → shared_ssilvb | 0.05 | 0.001 | 0 | 0 | AO 后端切换无效；xegtao 是未实现 slot，shared_ssilvb 与 none 也无差异 |
| 中 | lighting.aoBackend | none → xegtao | 0.07 | 0.001 | 0.001 | 0 | AO 后端切换无效；xegtao 是未实现 slot，shared_ssilvb 与 none 也无差异 |
| 中 | transport.missPolicy | zero_with_confidence → environment_fallback | 0.05 | 0.001 | 0 | 0 | GI miss 策略切换无效 |
| 低 | post.taa | false → true | 0.09 | 0.001 | 0.001 | 0 | TAA 本就是未接入的消融开关（feature-matrix: temporal_aa unsupported），符合已知状态 |
| 低 | post.bloom | false → true | 0.08 | 0.001 | 0.001 | 0 | bloom 开关无效（未在 P3 实现清单中） |
| 中 | dead-config.lighting.aoBackend | none → shared_ssilvb | 0.04 | 0 | 0 | 0 | feature-matrix supported: AO 功能标 supported，但 aoBackend 槽切换未接线（none 与 shared_ssilvb/xegtao 均同） |
| 低 | dead-config.lighting.contactShadows | false → true | 0.08 | 0.001 | 0.001 | 0 | feature-matrix undeclared: feature-matrix 未列出 contactShadows 特性；config 有该布尔但无实现 |
| 低 | dead-config.transport.missPolicy | zero_with_confidence → environment_fallback | 0.08 | 0.001 | 0.001 | 0 | feature-matrix supported(rel): GI miss 策略字段未在 feature-matrix 单独声明，仅被契约校验/strict 隔离使用 |
| 低 | dead-config.post.bloom | false → true | 0.07 | 0.001 | 0.001 | 0 | feature-matrix undeclared: feature-matrix 无 bloom 条目；config 有布尔但 P3 未实现 |
| 低 | dead-config.post.motionBlur | false → true | 0.05 | 0.001 | 0 | 0 | feature-matrix undeclared: feature-matrix 无 motion blur 条目；config 有布尔但 P3 未实现 |
| 低 | dead-config.post.depthOfField | false → true | 0.07 | 0.001 | 0.001 | 0 | feature-matrix undeclared: feature-matrix 无 DoF 条目；config 有布尔但 P3 未实现 |
| 低 | dead-config.post.autoExposure | false → true | 0.24 | 0.004 | 0.002 | 0 | feature-matrix undeclared: feature-matrix 无 autoExposure 条目；config 有布尔但 P3 未实现 |
| - | dead-config.post.taa | false → true | 0.09 | 0.001 | 0.001 | 0 | feature-matrix unsupported: feature-matrix: temporal_aa = unsupported（TAA 故意不接入；config.post.taa 仅短历史消融开关） |
| 中 | dead-config.fsss.variant | off → normalized_multiscale_a | 0.05 | 0.001 | 0 | 0 | feature-matrix supported: feature-matrix: fsss_a = supported（P12 多尺度扩散）；variant 切换若无效属标 supported 却无效 |
| 中 | dead-config.fsss.variant | normalized_multiscale_a → paper_b | 0.07 | 0.001 | 0.001 | 0 | feature-matrix supported: feature-matrix: fsss_a = supported（P12 多尺度扩散）；variant 切换若无效属标 supported 却无效 |
| 中 | dead-config.fog.tilePixels | 8 → 32 | 0.06 | 0.001 | 0.001 | 0 | feature-matrix supported: fog_froxel 标 supported，但 reason 未说明 tilePixels 常量化；无效属标 supported 却无效 |
| 中 | dead-config.fog.depthSlices | 16 → 96 | 0.08 | 0.001 | 0.001 | 0 | feature-matrix supported: fog_froxel 标 supported；depthSlices 若无效属标 supported 却无效 |
| - | dead-config.fog.historyMaxFrames | 0 → 16 | 0.04 | 0 | 0 | 0 | feature-matrix supported: fog_froxel reason 明写 "First-order: no temporal history"；historyMaxFrames 无效是诚实说明 |
| 中 | dead-config.fog.transmittance | scalar → rgb | 0.07 | 0.001 | 0.001 | 0 | feature-matrix supported: fog_froxel 标 supported；scalar/rgb 切换若无效属标 supported 却无效 |
| 中 | dead-config.fog.scatterOpticalDepth | false → true | 0.08 | 0.001 | 0.001 | 0 | feature-matrix supported: fog_froxel 标 supported；scatterOpticalDepth 若无效属标 supported 却无效 |
| 低 | lighting.shadowFilter.pcss | hard → pcss | 0 | 0 | 0 | 0 | captureImage hard↔pcss = 0/0/0（逐位相同）：config 提供第三个枚举 pcss 但静默退化为 hard tap，未实现 PCSS（feature-matrix: pcss = unsupported，direct_shadow_pcf reason 明写 no PCSS）。诚实无效，但 UX 上枚举值静默退化值得单列。 |

### C. NaN / Inf

（无）

### D. debug view 串台

（无）

### E. 测试异常

（无）

## 3. 弱效果（weak，非缺陷但需人工复核）

| feature | from → to | captureImage mAD | chgFrac |
|---|---|---|---|
| lighting.shadowFilter | pcf → pcss | 0.1225 | 0.00526 |
| reflection.enabled | false → true | 0.161 | 0.0055 |
| fsss.enabled | false → true | 0.4337 | 0.01816 |
| fsss.strength | 0 → 1 | 0.6558 | 0.02673 |
| antialiasing | off → msaa4 | 0.2103 | 0.00544 |
| antialiasing | off → fxaa | 0.2552 | 0.00957 |
| antialiasing | off → msaa4_fxaa | 0.4098 | 0.01343 |

captureImage（噪声逐位 0）下这些项仍有非零且随参数单调递增的局部差异，证明是真实但微弱的边缘效果（AA 边缘、FSSS 轻微扩散、SSR 微弱镜面项、PCF 滤波边缘），不是 HUD 噪声伪造。

## 4. 条件生效 / 耦合门控（复核后非死配置）

### environmentPreset（probe2）

原基线 IBL 通道关闭致假阴性（0.05）。最大化 IBL 基线下 status.environmentPresetId 与日志确认切换生效：

| from → to (max-IBL) | mAD | chgFrac | ClearOpaqueHDR L1 | FinalHDR L1 |
|---|---|---|---|---|
| black → constant_1 | 100.8 | 0.924 | 1.43611 | 1.38666 |
| black → gradient_sky | 76.76 | 0.8 | 0.78014 | 0.74553 |
| black → studio_small_09_1k | 34.68 | 0.713 | 0.47252 | 0.4622 |
| constant_1 → gradient_sky | 24.1 | 0.676 | 0.65597 | 0.64113 |

preset 只改变 ClearOpaqueHDR/FinalHDR，IndirectDiffuse/Specular mean L1 恒为 0 —— IBL 项走直接光照/背景合成链路，未进入 GI 信号链（与 shader-audit S6 一致）。

### environmentSpecular × reflection.fallback（E3 耦合门控）

`envSpecularOn = !strict && channels.specularRadiance && environmentSpecular && reflection.fallback!=="none"`（ThreeBundle.ts:851-853）。默认/BASE 下 envSpecular=false 且 fallback=none，单独翻任一字段必然 0 差异：

| 组合 | mAD | chgFrac |
|---|---|---|
| A_vs_B_singleEnvSpec | 0 | 0 |
| A_vs_C_singleFallback | 0 | 0 |
| A_vs_D_bothOn | 2.289 | 0.08612 |
| D_vs_E_envVsProbe | 0 | 0 |

单翻各 0/0/0（假阴性）；两者同开 A↔D=2.289/chg 0.086，ClearOpaqueHDR.max[2] 1.944→3.437（Δ1.49）。真正缺陷另列：`reflection.fallback.enum-collision`（environment≡probe 逐位相同）与 runtime-audit R-03（fallback 落在 P10 IBL 镜面而非 SSR 回退）。

### shadowFilter 三态（E2 + sweep）

captureImage 下三态实际只有 **2 种行为**：{pcf} 与 {hard, pcss}。

| 对比 | mAD | chgFrac | 含义 |
|---|---|---|---|
| hard ↔ pcf | 0.122 | 0.00525 | 真实弱 PCF 边缘差异（weak） |
| hard ↔ pcss | 0 | 0 | 逐位相同 → pcss 静默退化为 hard |
| pcf ↔ pcss | 0.122 | 0.00525 | = hard↔pcf（因 pcss=hard） |

故 `lighting.shadowFilter` hard→pcf 判 weak；新增 `lighting.shadowFilter.pcss` 缺陷（诚实 unsupported 但枚举静默退化）。

## 5. 死配置字段分类（probe3 B1）

16 个疑似死配置逐项 A/B 全部 no-effect（captureImage sweep 逐位 0）。按 team-lead 要求区分：

- **诚实无效（合同标 unsupported/planned 或 reason 明说未实现，3 项）**：lighting.shadowFilter(pcf→pcss)、post.taa(false→true)、fog.historyMaxFrames(0→16)
- **标 supported 却无效（缺陷，7 项）**：lighting.aoBackend(none→shared_ssilvb)、fsss.variant(off→normalized_multiscale_a)、fsss.variant(normalized_multiscale_a→paper_b)、fog.tilePixels(8→32)、fog.depthSlices(16→96)、fog.transmittance(scalar→rgb)、fog.scatterOpticalDepth(false→true)。注意：是细分参数字段未接线，特性主开关（fog.mode / fsss）本身有效。
- **未声明静默槽位（config 有字段、feature-matrix 未提及也未实现，6 项）**：lighting.contactShadows、transport.missPolicy、post.bloom、post.motionBlur、post.depthOfField、post.autoExposure

## 6. 特殊 RT 与 VelocityBuffer（probe3 B2 + ab-vb-debug）

| 信号 | GPU mean | GPU max | 是否写入 |
|---|---|---|---|
| VelocityBuffer | [0,0,0,1] | [0,0,0,1] | 静态恒零 / 运动时写入 |
| ShadowDepth | [0.76259,0.76259,0.76259,1] | [1,1,1,1] | 是 |
| FroxelGrid | [0.14997,0.18329,0.22661,0.695] | [0.39746,0.4856,0.60059,0.98193] | 是 |
| TransparentAccum | [0.01641,0.02297,0.02953,0.03282] | [0.34863,0.48804,0.62744,0.69727] | 是 |

**VelocityBuffer 运动专项**：静止 mean/max=[0,0,0,1] 是正确行为；相机拖动 camMoved=5.0364、orbitEnabled=true 时运动样本 max[0]=0.0018~0.0168 非零（anyNonZeroDuringMotion=true），证明 P03 velocity pass 真实写入 → **team-lead 的「no-op / 全零」怀疑不成立**。

**debug view HUD 假象澄清（撤销一处假阳性）**：主矩阵用 element screenshot 测到 VelocityBuffer debug view mean=9.41 而 GPU 回读全零，曾判 wrong-signal。ab-vb-debug.json 用 captureImage() 复核：静止时该 debug view **纯黑**（mean=0/stddev=0/nonBlackFraction=0），element screenshot 的 9.41（复核 14.51）全部是 HUD 浮层叠加像素；相机运动时 debug view 显示真实 velocity（6 帧非零）。故 debug 通道正常，`debug-consistency.VelocityBuffer` 的 wrong-signal **撤销**。

## 7. GI 两信号时域收敛（E4 + shader-audit 纠正）

DirectionalRadiance 与 IndirectDiffuseIrradiance 稳态逐像素相等（GPU mean 0.07587 vs 0.07586，max 均 0.93701）**不是 RT 复用/串台**。E4 用 setPaused+stepFrame 做单帧阶跃（transport.scale 0.5→1.0）复现 shader-audit 的瞬态实验：

```
L1(DR, IDI) 序列: 0.00001, 0.00001, 0.00001 (稳态)
  → 0.09701 → 0.05829 → 0.03506 → 0.02114 → 0.01276 → 0.00776 → 0.00475 → 0.00294 → 0 (收敛)
  → 0 (backend=none, giStrength=0 一起归零)
  收敛比率 ≈ 0.6/帧 = historyWeight = clamp(giStrength*0.35, 0, 0.6)
```

maxL1=0.09701，两 RT 在阶跃瞬态明显分歧 → 两个独立 RT、P07b 代码真实生效；稳态相等是"每帧 noisy 恒定 → 收敛到不动点"，属 shader-audit A2「时域链路无多帧增益」症状。故 `debug.DirectionalRadiance` 与 `debug-pair.*` 从 wrong-signal 改判 **degenerate（时域退化）**，严重度中。

## 8. debug view 与 FinalHDR（独立重算）

| debug signal | mAD vs FinalHDR | chgFrac | 与 FinalHDR 恒等？ |
|---|---|---|---|

12 个中仅 FinalHDR 自身恒等（0.05），其余 11 个均不恒等。跨信号恒等仅 DirectionalRadiance ≈ IndirectDiffuseIrradiance（已改判时域退化）。全信号 NaN/Inf 扫描（4 组配置）与每项 A/B 回读均为 0。

## 9. 对账修正记录

| feature | 原判定 | 修正后 | 依据 |
|---|---|---|---|
| lighting.shadowFilter hard→pcf | no-effect | weak | E2 + captureImage sweep：hard↔pcf 是真实弱差异 |
| lighting.environmentSpecular false→true | no-effect | effective | E3：单翻假阴性，两者同开才有效 |
| reflection.fallback none→environment | no-effect | effective | E3：耦合门控，单翻假阴性 |
| dead-config.lighting.shadowFilter pcf→pcss | no-effect | weak | captureImage sweep：pcf→pcss 是 weak，非 no-effect |
| debug.DirectionalRadiance FinalHDR→DirectionalRadiance | wrong-signal | degenerate | E4 瞬态复现 shader-audit：独立 RT + 时域收敛，非 wrong-signal |
| debug-pair.DirectionalRadiance~IndirectDiffuseIrradiance DirectionalRadiance→IndirectDiffuseIrradiance | wrong-signal | degenerate | E4：定级改为时域退化 |
| debug-consistency.VelocityBuffer GPU readback→debug view | wrong-signal | effective | ab-vb-debug：element screenshot HUD 假阳性，撤销 wrong-signal |
| debug.VelocityBuffer FinalHDR→VelocityBuffer | effective | effective | ab-vb-debug：澄清 HUD 假象 |
| specialRT.VelocityBuffer BASE→BASE | effective | effective | probe3 + ab-vb-debug：pass 有效，debug 通道正常 |

## 10. 可能根因（假设，需 shader-audit / runtime-audit 复核）

1. `createRuntime.ts:216 applyConfigUniforms()` 只把 `config.inputMode` 写入 `strictMiss` uniform；多数数值/枚举字段既不 gate pass 也不作 shader uniform → 切换恒等（no-effect）。`environmentDiffuse` 是例外（ThreeBundle.ts:849 直接读 config）。
2. `environmentSpecular`/`reflection.fallback` 是耦合门控（ThreeBundle.ts:851-853），需两者同开；`channelsFor()` 用 inputMode+bindings 决定 IBL 通道，与 config 布尔是"与"关系。
3. `feature-matrix.ts`: `xegtao`/`pcss`/`radiance_cascades`/`temporal_aa` 标 unsupported；`fog_froxel` reason 明写 "no temporal history"（故 fog.historyMaxFrames 无效属诚实）。`fsss_a`/`fog_froxel`/`ssilvb_ao_diffuse` 标 supported，但其细分参数字段未接线。
4. `pcss` 静默退化为 hard tap；`reflection.fallback` 的 environment≡probe、且作用于 P10 IBL 镜面而非 SSR 回退（runtime-audit R-03）。
5. GI 两信号稳态相等是 P07b 时域收敛到不动点（shader-audit A2），不是 RT 复用。
6. AA/FSSS/SSR/PCF 的弱效果只改变少量边缘像素，判定应看 changedFraction 相对噪声；captureImage sweep 已确认其真实性。

## 11. 说明与局限

- `inputMode` 为复合质量档切换：strict_screen 契约（createRuntime.ts:668）强制关闭 IBL / reflection fallback / 非零 GI miss，故 strict→presentation 必然同时改变多个字段，不能视为单字段 A/B；该项 effective。
- debug view 的「量级一致性」：视图经 acesGamma（线性→sRGB）与 VelocityBuffer 的 ×16 debugGain，GPU 回读是线性场景单位，二者不能简单数值相等；以「信号近零但视图有内容 / 信号有值但视图全黑 / 与 FinalHDR 恒等 / 与其它信号恒等」作为矛盾证据，并已用 captureImage 排除 HUD 假象。
- `verdict=effective` 表示 A/B 产生可测差异，不代表物理正确；质量正确性由 shader-audit / runtime-audit 负责。
- 重场景 `san_miguel_web`：shadow/fog/GI/maxDistance/debug 关键项均 effective（mAD 0.93~27.85），未发现与主场景不一致的开关失效。

## 12. 产物

- `ab-matrix.json`（完整矩阵，含 correctionLog）、`ab-audit.md`（本文）
- `ab-probe2.json`（IBL preset 复核）、`ab-probe3.json`（死配置 + 特殊 RT）、`ab-reconcile.json`（E1-E5 对账）、`ab-capture-sweep.json`（26 项纯画布复测）、`ab-vb-debug.json`（VelocityBuffer debug 复核）
- 运行日志 `_ab-*.log`；截图 `reports/p2/captures/_review-ab-*.png`
