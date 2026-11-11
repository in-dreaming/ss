# Runtime / RenderGraph 接线审查（runtime-audit）

审查范围：`RendererConfig`（zod strict 合同）→ `P00_Update` uniform / pass 条件 → `ThreeBundle` shader 实际使用；`RenderGraph.compile()` 的声明与 `createDeferredExecutors()` 执行是否一致；`setConfig()` / `setInputMode()` / `setScene()` / `setEnvironmentPreset()` / `setDebugSignal()` / `setAntialiasing()` 是否真的把状态送到 GPU。

与主对话完全隔离，不依赖任何对话历史。未修改 `src/`、`package.json`，未执行 `pnpm verify:*`，未 `git commit`。

---

## 0. 方法与判据

- **静态**：逐文件通读 `renderer-config.ts` / `feature-matrix.ts` / `validate.ts` / `createRuntime.ts` / `passSpecs.ts` / `RenderGraph.ts` / `ResourcePool.ts` / `ThreeBundle.ts` / `InputSource.ts` / `replay.ts` / `environments/index.json`；用 grep 统计每个配置字段在 `src/runtime`、`src/render`、`src/core`、`src/app`（排除 HUD 纯展示）中的读取点。
- **动态**：Chrome `C:/Program Files/Google/Chrome/Application/chrome.exe` + `--enable-unsafe-webgpu --no-sandbox` + `playwright-core`，Vite dev server `http://127.0.0.1:5189/`。等待 `status().phase==='ready'` 且 `frameIndex>=8`，每次 `setConfig` 后等待 ≥10 帧再回读。
- **探针**：
  - `tools/p2/_review-runtime-probe.mjs` → `_review-runtime-probe.json`：41 个配置变体 × 8 个 RT（`FinalHDR / ClearOpaqueHDR / DirectionalRadiance / IndirectSpecularRadiance / FogPrefix / FoggedHDR / ShadowDepth / GBuffer`）的 `mean/min/max/zeroAlphaFraction`，基线为「presentation + 尽量全开」。
  - `tools/p2/_review-runtime-api.mjs` → `_review-runtime-api.json`：`setEnvironmentPreset` / `post.taa` / replay 覆盖。
  - `tools/p2/_review-runtime-shadow2.mjs` / `_review-runtime-shadow.mjs` / `_review-runtime-noise.mjs`：`captureImage()` 原始画布逐像素对比（HUD 会污染 `locator.screenshot()`，已排除；噪声底实测 `meanAbsDelta 0.056–0.135`、`changedFraction 0.00018–0.00048`）。
  - `tools/p2/_review-runtime-taa.mjs`：`post.taa` 静态/运动逐像素。
  - `tools/p2/_review-runtime-aa.mjs`：`setAntialiasing` 像素差异。
  - 截图：`reports/p2/captures/_review-runtime-*.png`。
- **判据**：RT 回读 `<1e-4`（mean/min/max 全量）视为「无可测差异」；`>=1e-2` 视为「确实改变 GPU」。逐像素用「changedFraction > 噪声底 10 倍」判定。同一配置重复回读为逐位一致，故 0 差异是可靠证据（**HEAD 树**，当前树见下方声明）。

> **证据树版本（全报告统一标注）**：本报告全部动态数据 —— `tools/p2/_review-runtime-probe.mjs` / `-api` / `-signals` / `-replay-vel` / `-replay-cut*` / `-cut3` / `-dbgvel` / `-aa` / `-taa` / `-shadow*` / `-noise` 及其产出的 `_review-runtime-*.json` 与 `reports/p2/captures/_review-runtime-*.png` 截图 —— 均在审查当时的 **HEAD 旧树**上采集（下文简称「HEAD 树」）。`shader-audit` 后续用同一脚本在**当前工作树**（`shader-fix` 任务 #26 已改 `P03` 并新增 `cameraMotionUV`）复现对照，发现 R-17 的「严格全零」在当前树已不复现（§8.2）。凡引用本报告上述数值，均须标注「HEAD 树」。
> **判据边界**：`<1e-4` 噪声判据只适用于 HEAD 树上各 RT 的 A/B 差异比较；对 `VelocityBuffer` 修复后 1e-4~1e-5 UV 量级（mean≈6e-5）的正确微弱信号不适用 —— 该量级远低于旧 `>0.001` 粗阈值、会被 `mean===0` / `max===0` 误判，而 `readSignalStats`（`ThreeBundle.ts:549` `Math.round(x*1e5)/1e5`，步长 1e-5）仅对 <5e-6 抹平，故须用 `>1e-5` 阈值或回读原始 f16，详见 §8.2 / §9。
> **时域确定性前提的树版本（统一覆盖全报告）**：本报告凡出现「同一配置重复回读 / 截图逐位 0 差异」「确定性成立」「无时域抖动」「`u.jitter`/`u.frame` 死开关」等表述（`§1` 探针、`R-02` 重复测量、`R-11`、`§8.4`、`§9` 的 PCF/AA/噪声底），均为 **HEAD 旧树**观测 —— 彼时 `u.jitter`/`u.frame` 写入后从不采样。当前工作树 `shader-audit` 的 A2 已真正接线（`ThreeBundle.ts:927-928 / 1165-1178 / 1211 / 1241 / 1455`），同配置不同帧约有 5% 像素变化：`repeat meanAbsDelta 1.776 / changedFraction 0.05306 / maxAbsDiff 166`，仅 `setPaused(true)` 冻结帧才回到 `0/0/0`。故上述 0 噪声判据在当前树不再成立；`R-11` 同为 HEAD 树缺陷、当前树已修复。重要：这只是噪声源变化，**不改变 R-02（`pcss≡hard`）与 PCF 确实生效的结论**，详见 §9 PCF 行。

> 说明：本报告聚焦「配置开关/运行时接线有没有真正传到 GPU」与「RenderGraph 语义与执行是否一致」。shader 内部的能量/数值缺陷（FSSS-A 近似 no-op、SSR confidence 死通道、AO/HiZ 伪实现、G3 motion 等）由 `shader-audit.md` 的 A1–A6 详述，本报告在重叠处引用并补充配置侧证据，不重复其 shader 级机理分析。

---

## 1. 配置字段 → P00 uniform / pass 条件 → shader 使用（完整映射表）

图例：**有效** = 有 GPU 可测差异；**死配置** = 全 `src/` 无运行时/GPU 读取；**语义不符** = 被读取但落在错误通道/取值被折叠；**仅校验** = 只在校验函数/守卫里出现，不改 GPU 行为。

### 1.1 顶层

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `schemaVersion` | `parseConfig` | 无 | 无 | 元数据 |
| `backend` | `validateFeatureSupport`（仅测试）、`buildResult`（硬编码 `'three-webgpu'`） | 无 | 无 | **死配置** |
| `threeRevision` | `validateFeatureSupport`（仅测试） | 无 | 无 | **死配置** |
| `pipelineId` | `setPipeline`（`registry.has` + status） | 无 | 无 | **语义不符**：`setPipeline` 不切换 pass/executor（见 R-13） |
| `inputMode` | `P00_Update:828,847`、`applyConfigUniforms:218`、`channelsFor:201`、`setConfig` 守卫、`compile:169` | `u.strictMiss`、`envAllowed`、`envDiffuseOn/envSpecularOn/giMissFallbackOn`、`qualityProfile` | 有（strict ↔ presentation） | **有效**，但 replay 输入模式被覆盖（R-09）；`compile` 的 qualityProfile 分支实际死代码（R-05） |
| `comparisonMode` | `buildResult`（被 arm 覆盖）、HUD | 无 | 无 | 元数据 |
| `resolution.{internal,output,devicePixelRatio,dynamic}` | **零访问** | 无 | 无 | **死配置**（`createThreeBundle` 用 `host.clientWidth/Height`、`setPixelRatio(1)`） |
| `coordinates.{units,depth,velocity,jitterOwner}` | **零访问** | 无 | 无 | **死配置**（`jitterOwner='temporal_output'` 与实现不符，见 R-11） |

### 1.2 `lighting.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `environmentDiffuse` | `P00:850` | `u.envDiffuseOn` → P10 `envDiffuse` | 有（presentation） | 有效，受 `strict`/channels 门控 |
| `environmentSpecular` | `P00:852` | `u.envSpecularOn` → P10 `envSpecular` | 有 | 有效，但被 `reflection.fallback` 错误门控（R-03） |
| `shadowMaps` | `ThreeBundle:317`、`P00:835` | `u.shadowOn` → `shadowVisibility()` | **有**（`DirectionalRadiance.max` 0.934→1.123，Δ0.189） | 有效；但不移除 P01 pass（R-05） |
| `contactShadows` | **零访问** | 无 | **0** | **死配置** |
| `aoBackend` | 仅 `validate.ts` `FEATURE_BINDINGS` / 测试 | 无 | **0** | **死配置** |
| `shadowFilter` | `ThreeBundle:318`、`P00:836` | `u.shadowPcf = (filter==='pcf')?1:0` | `hard`↔`pcf` 有（0.98% 像素）；`pcss`↔`hard` **0** | **语义不符**（R-02） |

### 1.3 `transport.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `backend` | `P00:829` | `u.giStrength = (backend==='none')?0 : scale*2` | `none` 有（Δ0.68）；`ssilvb` ↔ `radiance_cascades` **0** | **语义不符**：三值折叠成两态（R-10/R-07） |
| `scale` | `P00:829` | `u.giStrength`（×2）→ P07a GI 乘子 + P07b `historyWeight` | **有**（Δ0.75） | 有效但 ×2 且耦合历史权重（R-12） |
| `missPolicy` | 仅 `setConfig` strict 守卫、`validateEnvironment` | 无（GI miss 实际由 `u.giMissFallbackOn` 控制） | **0**（`environment_fallback` Δ4e-5） | **死配置 / 仅校验** |
| `multiBounce` | 零访问 | 无 | 0 | **死配置** |
| `historyMaxFrames` | 零访问 | 无 | 0 | **死配置** |
| `deepLayer` | 仅 `validateCapabilities`（测试） | 无 | 0 | **死配置**，且 strict 守卫漏检（R-07） |
| `guardBandPixels` | 同上 | 无 | 0 | 同上 |

### 1.4 `reflection.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `enabled` | `P00:830` | `u.ssrStrength = enabled?scale*2:0` → P08 | **有**（`IndirectSpecularRadiance.max` 0.0186→0） | 有效，幅度很小 |
| `scale` | `P00:830` | `u.ssrStrength`（×2） | 有（Δ0.015） | 有效 |
| `source` | 零访问（字面量） | 无 | 0 | **死配置** |
| `historyMaxFrames` | 零访问 | 无 | 0 | **死配置** |
| `fallback` | `P00:853`（`envSpecularOn` 门控）、`setConfig` 守卫 | `u.envSpecularOn` → **P10 IBL 镜面** | `none` 有（Δ1.40）；`environment`↔`probe` **0** | **语义错位**（R-03） |

### 1.5 `fog.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `mode` | `P00:832,833`、`ThreeBundle:319` | `u.fogDensity`（off→0）、`u.fogFroxelOn`（froxel→1）→ P11a/P11/P12 | **有**（off/analytic/froxel 三者不同，`FogPrefix.a` 0.919→0.885→1） | 有效 |
| `tilePixels` | 零访问 | 无 | 0 | **死配置**（`FROXEL_TILE_W/H` 硬编码 80×45） |
| `depthSlices` | 零访问 | 无 | 0 | **死配置**（`FROXEL_SLICES` 硬编码 **24**；默认配置却写 **48**） |
| `historyMaxFrames` | 零访问 | 无 | 0 | **死配置** |
| `maxDistanceMeters` | `ThreeBundle:320`、`P00:834` | `u.fogMaxDistance` → P11a `sigma`、P11 `sliceF` | **有**（Δ0.085） | 有效 |
| `transmittance` | 零访问 | 无 | 0 | **死配置**（`scalar`/`rgb` 无区别） |
| `scatterOpticalDepth` | 零访问 | 无 | 0 | **死配置** |

### 1.6 `fsss.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `variant` | 仅 `validateCapabilities` / 测试 / HUD | 无 | **0**（`off`/`paper_b`/`normalized_multiscale_a` 三者 Δ≤1e-5） | **死配置**（R-04） |
| `enabled` | `P00:831` | `u.fsssStrength = enabled?strength:0` → P12 | **有**（`FoggedHDR.max[2]` Δ0.080） | 有效（但近似 no-op，见下） |
| `strength` | `P00:831` | `u.fsssStrength` | 有（`FinalHDR.max[0]` Δ0.072） | 有效（同上） |
| `scale` | 零访问 | 无 | 0 | **死配置** |
| `mipLevels` | 零访问 | 无 | 0 | **死配置**（无 mip 链） |
| `spreadScreenFraction` | 零访问 | 无 | 0 | **死配置**（硬编码 `tau*0.012*strength`） |
| `opticalDepthPower` | 零访问 | 无 | 0 | **死配置** |
| `historyMaxFrames` | 零访问 | 无 | 0 | **死配置** |
| `transparentSources` | 零访问 | 无 | 0 | **死配置** |

> `fsss.enabled/strength` 虽写到 `u.fsssStrength`，但 `mean` 变化仅 ~1e-4（与 `shader-audit.md` A1 一致：FSSS-A 实质近似 no-op）；回读只在极亮像素的 `max` 上测到 0.07–0.08 差异。故「有接线、无可感知效果」。

### 1.7 `post.*`

| 字段 | 读取点 | GPU 落点 | 可测差异 | 判定 |
|---|---|---|---|---|
| `taa` | `P00:824` | `taaEnabled` → P15 `temporal = taaEnabled ? mix(fogged, clamped, 0.35) : fogged` | **逐像素 0**（静态与 scripted 运动均 `meanAbsDelta=0`、`changedFraction=0`） | **无效果**（R-01；与 `shader-audit` A2 互证） |
| `bloom` | 零访问 | 无 | 0 | **死配置**（图中无 `stage:'post'` 的 pass） |
| `motionBlur` | 零访问 | 无 | 0 | **死配置** |
| `depthOfField` | 零访问 | 无 | 0 | **死配置** |
| `autoExposure` | 零访问 | 无 | 0 | **死配置** |
| `exposureEV` | `frameContext:435` → `P00:858` | `u.exposure *= 2**EV` → P15 `FinalHDR`、P17 天空 | **有**（EV=3 使 `FinalHDR.max` 3.04→24.3，Δ21.3） | 有效（live/scripted）；**replay 模式失效**（R-09） |
| `outputTransformCount` | 仅 `validateCapabilities`（warning）/ 测试 | 无 | **0**（=3 与 =1 完全相同） | **死配置**（P17 固定一次 ACES+gamma） |

### 1.8 `benchmark.*`

`historyStart` 仅用于 `buildResult()` 的结果记录；`tickRateHz`、`seed`、`warmupFrames`、`historyPreRollFrames`、`measureStartFrame`、`captureFrames`、`repeats`、`ordering`、`captureImagesDuringTiming` **全部零访问**。`runBenchmark(arm, count)` 使用显式 `count` 参数，完全忽略上述字段。

### 1.9 非 config 但相关的运行时开关

| 开关 | 落点 | 可测差异 | 判定 |
|---|---|---|---|
| `debugSignal` | P17 `debugTexture()` rebind `fxaaNodes[].value`、`u.showBackground`、`u.debugGain` | **有**（null↔DirectDiffuseIrradiance 94.8% 像素、null↔VelocityBuffer 98.3%、两者互异 14.1%） | **有效**（R-15 备注） |
| `antialiasing`（独立状态，非 config） | `setMsaaSamples` → `gbuffer.samples`；`setFxaaEnabled` → `u.fxaaOn` | **有**：`off`↔`msaa4` 画布 0.86% 像素 + `GBuffer.mean` Δ4e-5；`off`↔`fxaa` 2.0% 像素 | **有效** |
| `setEnvironmentPreset` | `envTexNode/envMissTexNode.value` 重绑 | **有**（presentation 下 `FoggedHDR.max[2]` Δ0.90） | 纹理切换有效；**通道/绑定 preset 未接**（R-08） |

---

## 2. RenderGraph 声明 ↔ executor 一致性

### 2.1 一一对应：通过

- `DEFERRED_PASSES` 共 **21** 个 pass；`createDeferredExecutors()` 中 `executors.set(...)` 也是 **21** 个，ID 集合完全相同（P00_Update … P18_Metrics）。`renderFrame()` 里 `executors.get(pass.id)` 缺失时会记 `missing executor`，实测 21 个 pass 全部被计时（`lastTiming.passes.length === 21`）。
- 静态 `validate()` 无 `MISSING_PRODUCER` / `MULTI_WRITER` / `DEAD_OUTPUT` / `SELF_READ` / `DEPTH_ALIAS`：每个 `reads` 信号都有唯一生产者（含 `FinalHDR`/`IndirectDiffuseIrradiance` 自读用 `usesHistory:true` 豁免）；`AOFilteredDepth` 与 `ConservativeHiZ` 分属不同 `aliasGroup`。
- `requiresFeatures` 只有 P07a(`ssilvb_ao_diffuse`)、P08(`screen_space_reflection`)，两者在 `FEATURE_MATRIX_P1` 均为 `supported`，故 `compile()` 的 `disabled` 恒为 `[]`（探针确认）。

### 2.2 条件编译整体失效：**确认缺陷 R-05**

- `passSpecs.ts:19-40` 的 `pass()` 助手对所有 pass 默认 `qualityProfile: 'both'`；**21 个 pass 无一覆盖 `qualityProfile`，无一声明 `condition`**。
- 因此 `RenderGraph.compile()` 的三条过滤路径全部是死代码：`evaluateCondition` 永远收到 `undefined`（恒 true）、`qualityProfile` 的 `strict/presentation` 分支永不进入、`gateNotes` 恒空；`disabled` 只能由 feature matrix 触发，而本 pipeline 永不触发。
- **动态证据**（`_review-runtime-probe.json` → `api.graphWhenOff`）：以下 6 种「关闭/开启」配置下 `status().graph.passes.length` **恒为 21**、`disabled` **恒为 []**：
  `fog.mode='off'`、`reflection.enabled=false`、`lighting.shadowMaps=false`、`fsss.enabled=false`、`transport.backend='none'`、`post.bloom=true`。
- 后果：关掉特性只是把对应 `strength` uniform 置 0，GPU **仍跑满 21 个 pass**。`P01_Shadow` 在 `shadowMaps=false` 时仍渲染 1024² 阴影图，`P11a_Froxel` 在 `fog=off/analytic` 时仍注入 640×135 froxel atlas，`P07a/P07b/P08` 在 `transport.backend='none'` / `reflection.enabled=false` 时仍全量计算。没有 `stage:'post'` 的 pass，所以 `post.bloom/motionBlur/depthOfField` 连挂载点都不存在。

### 2.3 声明的 `reads/writes` 与 executor 实际采样不一致：**确认缺陷 R-06**

| Pass | 声明 `reads` | executor 实际读取 | 问题 |
|---|---|---|---|
| P07b_DiffuseResolve | `DirectionalRadiance`, `IndirectDiffuseIrradiance`（自读/`usesHistory`） | `DirectionalRadiance` + **`bundle.giHistory`**（独立 RT，非 FrameSignal） | 自读声明是假象 |
| P15_TemporalOutput | `FoggedHDR`, `FinalHDR`（自读）, `VelocityBuffer`, `TransparentAccum` | `FoggedHDR`, `VelocityBuffer`, `TransparentAccum`, **`bundle.history`** | 自读声明是假象；实际历史来源未声明 |
| P18_Metrics | `FinalHDR` | **`FoggedHDR`**（写 `history`）+ **`IndirectDiffuseIrradiance`**（写 `giHistory`） | 声明的 `FinalHDR` 未被读取；写入的 `history`/`giHistory` 不是 FrameSignal |
| P11a_Froxel | `GBufferDepth` | **完全不采样任何 signal**（injectMaterial 只用 `fogDensity/fogColor/fogMaxDistance/tile`） | 声明的依赖是虚的，拓扑排序把它排在 P02 之后但没有数据依赖 |
| P14_Transparency | `GBufferDepth`, `FoggedHDR` | **完全不采样**（只渲染 layer-1 几何） | 同上 |
| P17_Present | `FinalHDR` | `FinalHDR`（默认）或任意 debug RT（运行时 rebind） | 可接受，但它是唯一读画布外 RT 的 pass |

**关键后果**：`compiled.resources[].consumedBy` / `lastUse` 漏掉了 P18 对 `FoggedHDR` 与 `IndirectDiffuseIrradiance` 的真实消费（P18 的 `order` 更晚）。若将来按 `firstUse/lastUse` 做资源别名/复用，会在 P18 读取前就释放/覆盖这两个纹理 —— 即「producer/consumer 顺序错误导致读到被覆盖纹理」的**潜在**缺陷。当前之所以无害，是因为 `stableTarget()` 让 `read === write`、`swap()` 为空操作，所有 RT 都是一张永不复用的稳定纹理。

**ResourcePool 整体脱节**：`createRuntime.ts:586-588` 只调用 `pool.register(signal, aliasGroup, aliasGroup+':previous')`（两个 slot 传的是**字符串**而非真实 RT），`renderFrame:521` 只调用 `pool.advance(...)`。`current()` / `previous()` / `swap()` / `snapshot()` / `validFrames()` / `invalidate()` **全项目零调用**。真正维护历史的是 P18 里硬编码的两张 RT（`history`、`giHistory`），完全在 graph 之外。即「资源生命周期 / ping-pong」机制是装饰性的，与 GPU 执行无关。

---

## 3. 运行时 API 接线审查

### 3.1 `setConfig()` —— 部分有效，缺口明显

- **有效**：`parseConfig` 严格校验；内联 `STRICT_SCREEN_ENV_ISOLATION` 守卫对 `lighting.environmentDiffuse/Specular`、`reflection.fallback!=='none'`、`transport.missPolicy!=='zero_with_confidence'` 生效（探针 `strictGuard.threw=true`）。配置在 `P00_Update` 每帧从 `ctx.config` 重新读取，故 `setConfig` 后下一帧即生效（`applyConfigUniforms()` 只是冗余地再设一次 `strictMiss`）。
- **缺口 R-07**：`setConfig` **只调用 `parseConfig`**，从不调用 `validateCapabilities` / `validateFeatureSupport` / `validateEnvironment`（这三个函数全项目只在 `contracts.test.ts` 被调用）。探针 `api.unsupportedAccepted`：`shadowFilter='pcss'`、`transport.backend='radiance_cascades'`、`lighting.aoBackend='xegtao'`、`fsss.variant='off' && enabled=true` **全部被接受**，而 feature matrix 把 `pcss`/`radiance_cascades`/`xegtao` 标为 `unsupported`，`validateCapabilities` 会对 `fsss.variant='off'&&enabled` 报 `FSSS_VARIANT_MISSING`。
- **缺口 R-07**：内联守卫不覆盖 `transport.deepLayer` / `guardBandPixels`，也不覆盖 `comparisonMode='expanded_inputs' && inputMode='strict_screen'`（后者 `validateCapabilities` 会报 `MISLABELLED_INPUTS`）。探针 `strictGuardDeepLayer`：`deepLayer=true, guardBandPixels=16` 在 strict_screen 下被接受。
- **R-13**：`status().inputMode` 返回的是闭包 `InputSourceMode`（`live/replay/scripted`），**不是** `config.inputMode`（`strict_screen/presentation`）。探针 `afterStrict.inputMode === 'live'`，尽管 config 已切到 strict_screen。HUD 另用 `getConfig()` 显示，但任何读 `status()` 的消费者会被误导。

### 3.2 `setInputMode()` —— 相机切换有效，但 replay 覆盖 config

- 探针 `api.inputModes`：`live` 相机 `[0,1.6,4]`、`replay` 相机 `[0.221,1.532,3.105]`（T01 replay 关键帧插值）、`scripted` 相机 `[1,1.6,4]`（+1 x），`orbitEnabled` 在 live 为 true、其余为 false，`replayAttached=true`。**切换本身工作正常**。
- **R-09（确认）**：`frameContext()` 在 `sampled.mode !== 'replay'` 时注入 `replayFrame.environment = { channels: channelsFor(), exposureEV: config.post.exposureEV, intensity:1, rotation:0 }`；在 replay 模式则直接使用 `sampleReplay()` 返回的真实帧环境。于是切到 `replay` 后：
  - `environmentChannels` 变成 replay 帧的 `{ background:true, diffuseIrradiance:false, specularRadiance:false, giMissFallback:false }`，**覆盖 presentation 的 IBL 配置** → `ClearOpaqueHDR.max[2]` 3.379→1.976（Δ1.40）。
  - `post.exposureEV=3` 在 live 产生 Δ21.5（×8），在 replay 仅 Δ0.0078（噪声）→ **曝光开关静默失效**。
  - `P00` 读 `ctx.replayFrame.environment.exposureEV/intensity/rotation`，config 的 `post.exposureEV` 不再进入 GPU。
- 另：`loadScene()` 里 `input.useReplay(...)` 后**立即** `input.useLive()`（`createRuntime.ts:390-391`），所以 `setInputMode('replay')` 必须显式调用；`setInputMode('replay')` 在 `replayJson` 为 null 时是静默 no-op，但 `status().inputMode` 仍会改成 `'replay'`（本场景 replay 已加载，未触发）。

### 3.3 `setScene()` —— replay 相机有效，环境预设未接

- **有效**：`loadScene()` 先加载版本化 replay，取 `camera[0]`（authored frame-0）作为 `defaultCamera`，`input.setLiveCamera(defaultCamera)` + `syncControls(defaultCamera)`，并把 `setDepthScale` 归一到 `defaultCamera.far`。探针 replay 相机确为插值后的 authored 视角。
- **R-08（确认）**：`setScene()` **不调用 `setEnvironmentPreset()`**，也不按 `environments/index.json` 的 bindings 重新解析 preset。探针 `afterSetScene`：`sceneId='t01_color_bounce_box'`，但 `environmentPresetId` 仍是之前手动设的 `'gradient_sky'`，并未回到 `t01_strict` 声明的 `'black'` 或 `t01_presentation` 声明的 `'studio_small_09_1k'`。
- 同一问题：`start()` 硬编码 `setEnvironmentPreset('studio_small_09_1k')`；`channelsFor()` 在 strict 直接返回硬编码 `STRICT_CHANNELS`，在 presentation 只取 binding 的 `channels`，**完全忽略 binding 的 `presetId` / `rotationRadians` / `intensity` / `exposureEV` / `skyMotionReprojection`**。`frameContext` 把 `intensity=1`、`rotation=0`、`exposureEV=config.post.exposureEV` 写死。replay 帧声明的 `presetId:'black'` 同样被忽略（探针 `replayEnvironmentPresetId='studio_small_09_1k'`）。
- **可见后果**：切到 `strict_screen` 后 `environmentPresetId` 仍是明亮的 `studio_small_09_1k`（峰值 524），而 `t01_strict` 声明的是全零 `black` 基线、`t15_constant_strict` 声明 `constant_1`。strict 结果的可见背景（`envBackgroundOn=1`，P17 的 `withBackground`）不是声明的黑场。

### 3.4 `setEnvironmentPreset()` —— 纹理有效，通道切换无效

- **有效**：`RGBELoader` 加载后 `setEnvironmentTexture()` 重绑 `envTexNode/envMissTexNode.value`。探针 `presetInPresentation`：`studio_small_09_1k` → `gradient_sky` 使 `FoggedHDR.max[2]` 3.125→2.227（Δ0.90）。
- **R-08（确认）**：它只换纹理，**不切换通道**。`afterPreset.environmentChannels` 与之前完全一致；`channelsFor()` 才是通道来源（由 `config.inputMode` + binding 决定）。在 strict_screen 下切 preset 对 8 个 RT 的 `mean/min/max` 全部 0 差异（`api.presetDelta=0`），因为 IBL 三个通道全关、背景只在 P17 画布上生效而不进任何 RT。

### 3.5 `setDebugSignal()` —— **确认有效**

- P17 把 `fxaaNodes[].value` 重绑到 `bundle.debugTexture(signal).textures[0]`，并设 `u.showBackground=0`（有 debug 时隐藏天空）、`u.debugGain`（VelocityBuffer 用 16）。探针逐像素：null↔`DirectDiffuseIrradiance` 94.8% 像素变化、null↔`VelocityBuffer` 98.3%、两者互异 14.1%。
- 备注（低）：`debugTexture('GBufferDepth')` 返回的是 4-MRT GBuffer 的 `textures[0]`（G0 = albedo+归一化深度），名为 Depth 实为 G0；`debugTexture()` 对未注册信号会 fallback 到 `gbuffer`，因此所有 GBuffer 系调试值都显示 G0。

### 3.6 `setAntialiasing()` —— **确认有效**

- `setMsaaSamples` 改 `gbuffer.samples`（`off`→0、`msaa4`→4），`setFxaaEnabled` 改 `u.fxaaOn`。探针：`off`↔`msaa4` 原始画布 `meanAbsDelta 0.54` / `changedFraction 0.00862`，且 `GBuffer.mean` Δ4e-5；`off`↔`fxaa` `0.783` / `0.02001`；`msaa4`↔`msaa4+fxaa` `0.656` / `0.0206`。均远高于噪声底。
- 注意 `verify-runtime.mjs` 的 AA 检查**只校验状态字段**（`st.mode`/`st.msaaSamples`），并未做像素差异断言；本次补上了像素证据。

### 3.7 `setPipeline()` —— 空操作（低）

`createRuntime.ts:698-702` 只做 `pipelineId = id; emit()`。registry 仅注册 `deferred_screen_space` 一个 pipeline；`setPipeline` 不重新 `graph.register`、不 `compile()`、不换 `executors`，因此 GPU 行为完全不变，只是 status 字段撒谎。

---

## 4. 确认缺陷（按严重度）

> 每条均为「确认」：既有静态代码定位，又有 GPU 回读 / 逐像素证据。

### R-01【高】`post.*` 整组几乎未接线；`taa` 逐像素 0 差异，`outputTransformCount` 完全无效
- **证据**：`DEFERRED_PASSES` 21 个 pass 中无任何 `stage:'post'`；P17 固定一次 ACES+gamma。探针 8 个 RT 的 mean/min/max：`post.bloom/motionBlur/depthOfField/autoExposure=true`、`outputTransformCount=3` 相对基线 Δ≤1e-5（噪声）。`captureImage()` 逐像素：`post.taa` on/off 在**静态与 scripted 运动**下都是 `meanAbsDelta=0`、`changedFraction=0`。
- **机理**：`taaEnabled` 虽经 `P00:824` 接入 P15，但 `clamped = clamp(previous, lo, hi)` 被当前帧 4 邻域钳住，在收敛帧上恒等于 `fogged`，`mix(fogged, clamped, 0.35)` 退化为恒等。`outputTransformCount` 全项目零 GPU 读取。
- **重要精化（与 `shader-audit` 交叉核对后）**：这里说的是「运行时观测上退化为恒等」，**不是说 P07b/P15 的时域代码是死代码**。`shader-audit` 用 `setPaused+stepFrame` 阶跃 `transport.scale 0.5→1.0` 证实：P07b 的 temporal 分支是生效的 —— `DirectionalRadiance` 立即翻倍（0.14231），`IndirectDiffuseIrradiance` 滞后到 0.09958 并逐帧以约 0.6/帧收敛（L1 0.097→0.00293）。根因是 `u.jitter` / `u.frame` 死开关（R-11）使每帧输入完全相同，历史收敛后 `previous ≈ noisy`，`mix` 才退化为恒等。与 `shader-audit.md` A2 的修订结论一致。
- **修法**：要么实现 bloom/DOF/motionBlur/autoExposure 对应 pass 与 uniform 并通过 `condition` 挂进 graph、让 `outputTransformCount` 真正控制 P17 变换次数；要么把这些字段从 `renderer-config.ts` 与 HUD 移除并在 feature matrix 明确标 `unsupported`。`taa` 要么实现有效时域采样，要么改名/删除（当前 `TAA_NOTE` 只说「不是 AA 方案」，没说「完全无效」）。

### R-02【高】`lighting.shadowFilter='pcss'` 与 `'hard'` 完全等价，第三档未实现
- **证据**：`ThreeBundle.ts:836` `u.shadowPcf.value = shadowFilter === 'pcf' ? 1 : 0`，`hard`/`pcss` 同为 0。8 个 RT 的 mean/min/max 逐位相同；`captureImage()` 原始画布 `hard-vs-pcss` = `meanAbsDelta 0` / `changedFraction 0`，而 `hard-vs-pcf` = `0.294` / `0.00979`、`pcf-vs-pcss` = `0.294` / `0.00979`；重复测量 `hard-vs-hard2`、`pcss-vs-pcss2` 均为 0（确定性成立）。
- **shader 侧根因（`shader-audit` S3）**：`shadowVisibility()` 的 `weight/denom`（`ThreeBundle.ts:813,817`）只认 `u.shadowPcf` 的 0/1 两态，没有 PCSS 接触硬化内核，故第三档在 shader 里根本无分支可达。
- **关联**：`setConfig({shadowFilter:'pcss'})` 被接受（R-07），而 `FEATURE_MATRIX_P1` 明确 `pcss: unsupported`。
- **修法**：把 `shadowPcf` 扩成 3 态并实现 PCSS 内核；或在 `setConfig` 拒绝 pcss / 从枚举移除。

### R-03【高】`reflection.fallback` 语义错位：控制的是 IBL 镜面（P10）而非 SSR 反射回退，且 `'environment'` 与 `'probe'` 等价
- **证据**：`ThreeBundle.ts:851-853` `u.envSpecularOn = !strict && channels?.specularRadiance && environmentSpecular && reflection.fallback !== 'none'`；P08（SSR）与 P07a（GI miss）都**不读** `fallback`（GI miss 用 `u.giMissFallbackOn`）。回读：`fallback='none'` 使 `ClearOpaqueHDR.max[2]` 3.379→1.983（Δ1.40）；`environment` vs `probe` Δ1e-5（噪声）；`IndirectSpecularRadiance` 不随 fallback 变化。`.envSpecularOn` 还额外要求 `environmentSpecular=true` 与 `specularRadiance` 通道，三重门控使这个字段几乎不可解。
- **shader 侧根因（`shader-audit` A3）**：P10 的 `envSpecular`（`ThreeBundle.ts:1101-1103`）是无条件 `.add` 到最终合成的 IBL 项，SSR 的 `confidence`（写在 `IndirectSpecularRadiance.a`）**从未参与混合**；`'environment'` 与 `'probe'` 在 P00 只判 `fallback !== 'none'`，走同一分支，故输出一致。
- **关联**：与 `shader-audit.md` A3（P10 无条件 `add` SSR 与 envSpecular、未按 confidence 混合）是同一处能量重复/回退缺失。
- **修法**：把 `fallback` 接到 P08 的 SSR miss 分支，按 `environment`/`probe` 分别实现并按 confidence 加权；IBL 镜面开关交回 `lighting.environmentSpecular`。

### R-04【高】`fsss.variant` 完全被忽略；`enabled=true` 且 `variant='off'` 仍会模糊
- **证据**：`P00:831` 只读 `config.fsss.enabled/strength`；P12 固定 5-tap FSSS-A 内核，从不检查 `variant`。回读 `off` / `paper_b` / `normalized_multiscale_a` 三者 Δ≤1e-5；`validateCapabilities` 的 `FSSS_VARIANT_MISSING` 在运行时从未调用，`setConfig` 接受 `variant:'off', enabled:true`。
- **关联**：`scale`/`mipLevels`/`spreadScreenFraction`/`opticalDepthPower`/`transparentSources`/`historyMaxFrames` 同为死配置；`enabled/strength` 虽有 `u.fsssStrength` 但 mean 近似 no-op（详见 `shader-audit.md` A1）。
- **修法**：`variant` 接入真实分支或拒绝非法组合；把 `spreadScreenFraction`/`opticalDepthPower`/`mipLevels` 做成 uniform 或从契约删除。

### R-05【高】RenderGraph 条件编译对本 pipeline 整体失效：config 无法过滤任何 pass
- **证据**：`passSpecs.ts` 的 `pass()` 默认 `qualityProfile:'both'`，21 个 pass 无一覆盖 `condition`/`qualityProfile`；仅 P07a/P08 有 `requiresFeatures` 且对应 feature 均 `supported`。探针 6 种 off/on 配置下 `graph.passes.length` 恒 **21**、`disabled` 恒 **[]**。`evaluateCondition()`、`compile()` 的 qualityProfile 分支、`gateNotes` 全为死代码。
- **后果**：关闭特性只置零 strength，P01 阴影图、P11a froxel atlas、P07a/P07b/P08 仍全量执行；`post.bloom/motionBlur/depthOfField` 连 pass 挂载点都不存在。
- **修法**：给相关 pass 加 `{kind:'flag', path:'…', equals:…}` 条件（或 `allOf`），让 `compile()` 真正按 config 过滤；或至少补上 `qualityProfile` 让 strict/presentation 分流。

### R-06【中】声明的 `reads/writes` 与 executor 实际采样不一致；真实历史纹理在 graph 之外，生命周期机制装饰化
- **证据**：见 §2.3 表格。P07b/P15 的「自读」声明是假象（实际读 `giHistory`/`history`）；P18 声明读 `FinalHDR` 实读 `FoggedHDR`+`IndirectDiffuseIrradiance` 并写两张非 FrameSignal 的 RT；P11a/P14 声明的依赖完全不采样。`compiled.resources[].consumedBy` 漏掉 P18 对 `FoggedHDR`/`IndirectDiffuseIrradiance` 的消费（`lastUse` 偏早）。`ResourcePool` 只调 `register()`/`advance()`，`current/previous/swap/snapshot` 全项目零调用，且 `register` 的两个 slot 传的是 aliasGroup 字符串。
- **后果**：目前靠 `stableTarget`（read==write、swap 空操作）侥幸无害；一旦启用基于 `firstUse/lastUse` 的别名复用，会读到被覆盖/未初始化的纹理。
- **修法**：让声明与实际纹理一致；把 `history`/`giHistory` 建成显式历史信号（或标注 `usesHistory` 的真实来源）；让 ResourcePool 真正驱动 swap，或删除装饰性 pool。

### R-07【中】`setConfig()` 未调用契约层三个校验函数，可设置 truth table 声明 unsupported 的配置并静默降级
- **证据**：`validateCapabilities`/`validateFeatureSupport`/`validateEnvironment` 仅在 `contracts.test.ts` 被调用；`setConfig` 只有 `parseConfig` + 一段内联守卫。探针 `unsupportedAccepted`：`pcss`/`radiance_cascades`/`xegtao`/`fsss_off_enabled` 全部 `accepted`。内联守卫也不覆盖 `deepLayer`/`guardBandPixels`/`expanded_inputs`（探针 `strictGuardDeepLayer` 在 strict_screen 下接受 `deepLayer=true, guardBandPixels=16`）。
- **修法**：在 `setConfig` 调用 `validateFeatureSupport(config, matrix)` 与 `validateCapabilities(config, caps)`，并把守卫规则与 `validateEnvironment` 的 strict 条款统一，避免两套规则漂移。

### R-08【中】环境索引 bindings 的 `presetId`/通道切换/`intensity`/`rotation`/`exposureEV` 全部未被运行时消费；strict_screen 显示明亮 studio HDRI 而非声明的 black
- **证据**：`channelsFor()` 在 strict 返回硬编码 `STRICT_CHANNELS`、在 presentation 只取 binding 的 `channels`，忽略 `presetId`；`start()` 硬编码 `setEnvironmentPreset('studio_small_09_1k')`；`setScene()` 不重应用 preset。探针 `afterStrict.environmentPresetId='studio_small_09_1k'`（而 `t01_strict` 声明 `black`、`t15_constant_strict` 声明 `constant_1`）；`afterSetScene.environmentPresetId='gradient_sky'`；`replayEnvironmentPresetId='studio_small_09_1k'`（replay 帧声明 `black`）。`frameContext` 把 `intensity=1`/`rotation=0` 写死，忽略 binding 的对应值。
- **修法**：`setScene` / `setConfig(inputMode)` / `setEnvironmentPreset` 统一从 `environmentIndex.bindings` 按 `(inputMode, sceneId)` 解析 `presetId + channels` 并应用；`frameContext` 使用 binding 的 `intensity/rotation/exposureEV`，或明确文档化「bindings 仅为契约校验输入、运行时不消费」。

### R-09【中】`setInputMode('replay')` 用 replay 帧 environment 覆盖 config，使 `post.exposureEV`、IBL 开关与 `config.inputMode` 静默失效
- **证据**：`frameContext()` 在 `sampled.mode==='replay'` 不注入 `channelsFor()`，P00 改读 `ctx.replayFrame.environment`。探针：presentation+IBL 切到 replay → `environmentChannels` 变为全关（除 background），`ClearOpaqueHDR.max[2]` 3.379→1.976（Δ1.40）；`exposureEV=3` 在 live Δ21.5、在 replay Δ0.0078（噪声）。
- **修法**：明确 replay 与 config 的优先级并文档化；或让 config 的 exposureEV/IBL 与 replay 通道显式合成，而不是整体替换。

### R-10【中】大批 RendererConfig 字段是死配置（零 GPU 影响）
- **清单**（均已 grep 确认零运行时/GPU 读取 + 探针 Δ≤1e-5）：
  `lighting.contactShadows`、`lighting.aoBackend`；
  `transport.missPolicy`（仅 strict 守卫）、`multiBounce`、`historyMaxFrames`、`deepLayer`、`guardBandPixels`，以及 `backend` 的 `ssilvb`/`radiance_cascades` 等价；
  `reflection.source`、`reflection.historyMaxFrames`；
  `fog.tilePixels`、`fog.depthSlices`（硬编码 24，契约默认 48）、`fog.historyMaxFrames`、`fog.transmittance`、`fog.scatterOpticalDepth`；
  `fsss.variant/scale/mipLevels/spreadScreenFraction/opticalDepthPower/historyMaxFrames/transparentSources`；
  `post.bloom/motionBlur/depthOfField/autoExposure/outputTransformCount`（另见 R-01）；
  `resolution.*`、`coordinates.*` 全部零访问；`benchmark.*` 除 `historyStart` 外全部零访问。
- **典型证据**：`fog.depthSlices=96` 与默认 48 输出完全一致（`FROXEL_SLICES` 编译期常量 24）；`transport.backend='radiance_cascades'` 与 `'ssilvb'` 8 个 RT 逐位相同（Δ=0）；`lighting.contactShadows=false`、`aoBackend='xegtao'` Δ=0。
- **修法**：接线或删除；至少在 HUD/契约标注 `unsupported`，避免「看起来能调」。

### R-11【低】`coordinates.jitterOwner='temporal_output'` 与实际不符；`u.jitter`/`u.frame` 写入后从不采样
- **证据（HEAD 树）**：`ThreeBundle.ts:825-826` 设置 `u.frame`/`u.jitter`，全文件无任何 shader 引用；`updateFrameMatrices()` 只复制 `camera.projectionMatrix`，无子像素抖动（与 `shader-audit.md` A2 一致）。
- **修法**：实现 jitter 注入或删除该字段并修正文档。当前工作树已按 `shader-audit` 的 A2 接线（`ThreeBundle.ts:927-928 / 1165-1178 / 1211 / 1241 / 1455`），本条缺陷在当前树已不复现；「同配置重复 0 噪声」前提亦随之失效，见 §0 树版本声明。

### R-12【低】`transport.scale` / `reflection.scale` 被 ×2；`transport.scale` 同时改变 GI 增益与 GI 历史混合权重
- **证据**：`P00:829-830` `giStrength = scale*2`、`ssrStrength = scale*2`（默认 scale=0.5 → 实际 1.0）；`giStrength` 同时用于 P07a `gi = accum/8 * giStrength` 与 P07b `historyWeight = clamp(giStrength*0.35, 0, 0.6)`，一个「强度」旋钮耦合了两个无关语义。
- **修法**：1:1 映射或改名；把 GI 历史权重拆成独立字段/uniform。

### R-13【低】`setPipeline()` 空操作；`status().inputMode` 显示 live/replay/scripted 而非 `config.inputMode`
- **证据**：`createRuntime.ts:698-702` 只改状态字段；`snapshot():176` 的 `inputMode` 是闭包 `InputSourceMode`。探针 `afterStrict.inputMode='live'`（config 实为 strict_screen）。
- **修法**：`setPipeline` 重建 graph/executors 或移除；`RuntimeStatus` 增加 `configInputMode` 字段。

### R-15【信息 / 非缺陷】`setDebugSignal()` 确实切到对应 RT
- 探针逐像素 94.8% / 98.3% / 14.1% 变化（§3.5）。唯一小瑕疵：`debugTexture('GBufferDepth')` 实为 4-MRT 的 G0（albedo+归一化深度），命名易误导；未注册信号会 fallback 到同一个 GBuffer。

### R-16【信息 / 非缺陷】`setAntialiasing()` 确实产生像素差异
- `msaa4` 改 `GBuffer` 与画布（0.86% 像素），`fxaa` 改画布（2.0% 像素），见 §3.6。`verify-runtime.mjs` 只校验状态，本报告补上像素证据。

---

## 5. 可疑 / 未定（需进一步构造条件，不列为确认）

- **S-1【可疑】`stableTarget` + P18 顺序是潜在 producer/consumer 顺序错误**：当前所有 RT 稳定且 P18 在 P15 之后，实测无「读到上一帧/未初始化纹理」；但 `consumedBy/lastUse` 漏掉 P18（R-06），一旦启用别名复用即触发。建议用 `ResourcePool.snapshot()` 的 `validFrames` 与真实 RT 绑定做一次针对性别名测试。
- **S-2【可疑】`transport.backend='none'` 未完全关闭 transport**：探针 `DirectionalRadiance.mean` 从 0.0747 降到 0.00169 而非 0 —— presentation 下 `giMissFallbackOn=1` 仍向 P07a 注入 HDRI miss 辐射，且 P07a/P07b 仍执行。是否属于设计允许（GI 增益关但环境 miss 保留）未定，建议明确语义。
- **S-3【可疑】MSAA 在 RenderTarget 创建后改 `gbuffer.samples` 是否被 three r187 完整采纳**：像素上 `msaa4` 确有差异（R-16），但差异幅度较小（0.86% 像素）；`setMsaaSamples` 未 `dispose()`/重建 RT。建议在更锐利的边缘场景复核 MSAA 4x 是否真的 4 采样。
- **S-4【可疑】`reflection.enabled` 的可测幅度极小**：`IndirectSpecularRadiance.max` 仅 0.0186→0，SSR 贡献本身很弱；开关有效，但「是否产生肉眼/数值显著差异」存疑，与 `shader-audit.md` A3（SSR 近似、未按置信度混合）相关。
- **S-5【可疑】`post.taa` 在极端不连续深度/高速运动下可能有微弱效果**：本次静态与 scripted 交替相机均测到逐像素 0，倾向确认无效；但 `clamped` 的邻域钳制在理论上仍可能产生极小的边缘平滑，故保留为可疑以免过度断言。

---

## 6. 建议修复优先级

1. **P0（正确性 / 会误导结论）**：R-02（pcss≡hard）、R-03（fallback 错位）、R-01（post 组空转 + outputTransformCount 无效）、R-07（校验未接，可设 unsupported 配置）、R-08（strict 背景不是声明的 black）。
2. **P1（架构一致性）**：R-05（条件编译失效，21 pass 恒跑）、R-06（声明/执行不一致 + pool 装饰化）、R-09（replay 覆盖 config）、R-04（fsss.variant 忽略）。
3. **P2（合同清洁度）**：R-10（删/接死配置）、R-11、R-12、R-13。
4. **交叉验证**：本报告与 `shader-audit.md` 在「jitter 链路（A2 ↔ R-11）」「FSSS（A1 ↔ R-04/R-01）」「SSR/envSpecular（A3 ↔ R-03）」三处重叠且结论一致；建议合并为一份对外缺陷清单时按「配置侧 / shader 侧」分工引用，避免重复编号。

---

## 7. 复现

```bash
# 需先启动 Vite dev server: pnpm dev (port 5189)
node tools/p2/_review-runtime-probe.mjs      # -> tools/p2/_review-runtime-probe.json
node tools/p2/_review-runtime-api.mjs        # -> tools/p2/_review-runtime-api.json
node tools/p2/_review-runtime-shadow2.mjs   # 原始画布逐像素 hard/pcf/pcss
node tools/p2/_review-runtime-shadow.mjs    # -> _review-runtime-shadow.json（HUD 污染版，仅留作噪声对照）
node tools/p2/_review-runtime-noise.mjs     # 相同配置截图噪声底
node tools/p2/_review-runtime-taa.mjs       # post.taa 静态/运动逐像素
node tools/p2/_review-runtime-aa.mjs        # setAntialiasing 像素差异
```

原始数据：`tools/p2/_review-runtime-probe.json`（41 变体 × 8 RT 全量 mean/min/max）、`tools/p2/_review-runtime-api.json`、`tools/p2/_review-runtime-shadow.json`。
截图：`reports/p2/captures/_review-runtime-*.png`。

---

## 8. 补充：`VelocityBuffer` / `TransparentAccum` 回读与跨组对账

应 `claims-audit` 请求补测（`tools/p2/_review-runtime-signals.mjs`、`_review-runtime-replay-vel.mjs`、`_review-runtime-replay-cut2.mjs` → `_review-runtime-signals.json`）。

> 本节 §8.1–§8.5 全部 GPU 回读 / 画布像素数据均为 **HEAD 树**采集；当前工作树对照与 R-17 最终定案见 §8.2。

### 8.1 `TransparentAccum` —— 确实非零，P14 有真实内容

| 输入模式 | mean (RGBA) | max (RGBA) | zeroAlphaFraction |
|---|---|---|---|
| live | `[0.01518, 0.02125, 0.02732, 0.03036]` | `[0.349, 0.488, 0.627, 0.697]` | 0.956 |
| scripted | `[0.0110, 0.0154, 0.0198, 0.0220]` | 同上 | 0.968 |
| replay | `[0.0251, 0.0351, 0.0452, 0.0502]` | 同上 | 0.928 |

约 3–7% 像素被半透明面板覆盖，NaN/Inf 均为 0。结论：`independent_transparency` 特性有真实 GPU 输出，`verify-render.mjs` 的 `SIGNALS` 列表不含 `TransparentAccum` 属于**验收未覆盖**，但不是「虚假声称」。

### 8.2 `VelocityBuffer` —— 只在 `scripted` 每帧跳变时非零；`live`(静态) 与 `replay` 恒为零

| 输入模式 | mean | max | 说明 |
|---|---|---|---|
| live（静止相机） | `[0,0,0,1]` | `[0,0,0,1]` | 完全零，符合「无运动」 |
| scripted（相机每帧跳 1 m） | `[0.00652, 0.00549, 0, 1]` | `[0.03705, 0.125, 0, 1]` | 仅相机 reprojection 分量；B 通道恒 0 |
| replay（replay 相机逐帧插值） | `[0,0,0,1]` | `[0,0,0,1]` | **异常**：相机确实在动但未产生 velocity |

- 已排除「replay 相机不动」：`status().camera.position` 在 frame 20→70 依次为 `0.0222→0.0340→0.0457→0.0574→0.0691→0.0808`（逐帧推进），并已推进到 authored cut（replay frame 300，相机从 `[0.35,1.55,3.05]` 跳到 `[-0.8,1.7,2.6]`）之后（frame 309/382）复测，`VelocityBuffer` 仍逐位为零。
- 因此 **R-17【中，已定位（P03 输出表达式折叠）+ 待落地复验】**（HEAD 树）：`replay` 输入模式下 `P03_Velocity` 恒输出零速度，即使相机逐帧运动甚至发生 camera cut；replay 基准输入下 `P15` 的 velocity reprojection 退化为 `uv()`，与 `velocity_reprojection` 的 feature 声称不符。静态 live 的零值是正确行为，不计缺陷。**与 `claims-audit` 的 S1-7 为同一发现，合并时互引编号、不重复计数。**
- **机理（由 `shader-audit` 源码级直读定位，见 `shader-audit.md` 第六节 C1；本报告据此修订）**：恒零**不在 reprojection 链路**，而在 HEAD 的 P03 输出表达式 `ThreeBundle.ts:911` `vec4(cameraMotion.mul(valid).add(objectMotion).mul(geometryMask),0,1)` —— 在 replay ~1.17 mm/帧（0.35 m / 299 帧）慢速运动下该表达式折叠为 0；scripted 1 m 交替跳跃下正常。逐项排除链：
  - `updateFrameMatrices()`（`ThreeBundle.ts:430-451`）在 replay 每帧确有差分：`prevVP = P·inv(previousCameraWorld)·cameraWorld` 与当前投影的 L1≈**0.0038**（scripted 1.86），按 viewPosition 重建的预期 UV 位移 1e-5~4.1e-4；
  - `camera.matrixWorld` 逐帧推进（`frameContext` `createRuntime.ts:470` 与 P00 捕获位置一致，0.1112→0.11706、cut 后 -0.7893→-0.78261），排除「矩阵未更新 / 相机被覆盖成常量 / uniform 上传时序」；
  - `geometryMask` 非 0（乘它的 `DirectDiffuseIrradiance.mean=0.0482`、`SourceRadiance.mean=0.0612`）；`objectMotion` 恒 (0,0)。
  - 故 **prevRow / matrixWorld / frameContext / geometryMask / valid 整条 reprojection 链路全部排除**；精确折叠子项因 `shader-fix` 在途改写尚未完全隔离。
- **撤回原方向**：本报告早期收口曾「强指向 `prevRow` 无差分 / P03 在 replay 没拿到差分输入」，该方向被上述源码级直读**证伪**，在此明确撤回，不得写入最终汇总。
- **HEAD 严格全零是真值、非度量假象**：`shader-audit` 同设备 raw f16 回读 HEAD `nonZero=0`，并非 f16 精度 flush 或 `readSignalStats` 统计 round 造成的「读不出来」，此结论保留。
- **证据树对照（`shader-audit` 同脚本同设备，HEAD 原测 → 当前工作树）**：raw f16 `nonZero 0 → 470914~507264 / 518400`、120 帧 sweep `nonzeroFrames 0/120 → 120/120`、`maxAbs 0 → 2.5e-4`、`readSignalStats mean [0,0,0,1] → [6e-5,3e-5,0,0]`。即 **R-17 的「严格全零」在当前工作树（shader-fix 已改 P03）已不复现**，现象与修复绑定；待 `shader-fix` / `contract-wiring` 落地后须按新树复验再结案。
- **度量陷阱（交 `verification-hardening` / #30 落地，阈值 0.001→1e-5）**：`readSignalStats`（`ThreeBundle.ts:523`）按 **5 位小数 round**；修复后正确的 replay velocity 仅 **1e-4~3e-4 UV**（mean≈**6e-5**），且 T01 replay 只有 **frame 300 一次 cut**、cut 前后仍是慢速插值（`sampleReplay` 的 `cutAtOrBefore` 使 frame 299 冻结），不是持续大位移。故三模式 `VelocityBuffer` 断言必须回读**原始 f16** 或用 **>1e-5 阈值**，**禁用 `mean===0` / `max===0`**（会把正确信号误判成「无」）；`readSignalStats` 的聚合 5 位小数口径只够判「逐位全零 vs 明显非零（如 scripted 0.07）」。
- 对 `claims-audit` 的判定建议：`velocity_reprojection` 不能升级为「完全虚假」（scripted 下确实有非零速度），但「只有 pass ID 存在性检查、且 replay（基准输入模式）在 HEAD 树下实际恒零」足以维持「验收未覆盖 + 实现不完整」。

### 8.3 AA 的 `sampleCount` 可观测性

- `window.__P2_RUNTIME` 只暴露 `status().antialiasing.msaaSamples`（探针 `off→0`、`msaa4→4`，即**状态回显**），不暴露 `gbuffer.samples` 或 GPU 采样数；`readSignalStats('GBuffer')` 也不返回 sampleCount。
- 但输出像素确实变化：`captureImage()` 原始画布 `off`↔`msaa4` `meanAbsDelta 0.54` / `changedFraction 0.00862`，`off`↔`fxaa` `0.783` / `0.02001`（均远高于实测噪声 `0.056–0.135` / `0.00018–0.00048`）。故 `msaa4` / `fxaa` 实现有效，`verify-runtime.mjs:271-278` 只校验状态回显属于**验收未覆盖**，建议补逐像素断言而非升级为虚假声称。

### 8.4 与 `ab-matrix` 的差异对账（供其修订 `ab-audit.md`）

1. **`lighting.shadowFilter` 不是「完全无效」**：`hard`↔`pcf` 用 `captureImage()` 原始画布测得 `meanAbsDelta 0.294` / `changedFraction 0.00979`（0.98% 像素，高于其噪声 0.003），属真实但微弱的边缘效应；真正的缺陷是 **`pcss` 与 `hard` 逐像素完全相同（0 差异）**，即第 3 个枚举值未实现（R-02）。`ab-matrix` 的「no-effect 带 0.05~0.13」与我实测的 `locator.screenshot()` HUD 叠加噪声带 `0.056–0.135` 完全吻合 —— 建议改用 `captureImage()`（`toDataURL` 原始画布）复测，可消除该假阴性。
2. **`environmentSpecular` 与 `reflection.fallback` 是耦合门控，不是全局死配置**：`u.envSpecularOn = !strict && channels.specularRadiance && environmentSpecular && reflection.fallback !== 'none'`（`ThreeBundle.ts:851-853`）。默认配置（`strict_screen` + `fallback:'none'` + `environmentSpecular:false`）下两者自然全死，故 A/B 基线会得到假阴性。在 `presentation` + `fallback:'environment'` + `environmentSpecular:true` 下，`fallback='none'` 使 `ClearOpaqueHDR.max[2]` 3.379→1.983（Δ1.40）。真正缺陷是 **fallback 落在 IBL 镜面而非 SSR 回退，且 `environment`≡`probe`**（R-03）。
3. **一致项**：`post.taa`（逐像素 0）、`post.bloom`、`contactShadows`、`aoBackend`、`missPolicy`、`multiBounce` 等死配置；`AA`/`fsss.enabled/strength`/`reflection.enabled` 属真实但微弱；`setEnvironmentPreset` 需 IBL 通道开启才可见（strict 下 Δ=0、presentation 下 Δ0.90）；全信号 NaN/Inf 为 0。
4. **噪声底说明**：`readSignalStats` 对同一配置逐位确定（重复回读 Δ=0），故我把 RT `mean/min/max` 全量 Δ≤1e-5 判为「无效果」、≥1e-2 判为「有效果」；这与基于画布截图的 `changedFraction` 判据互补。

### 8.5 `VelocityBuffer` debug view 与 RT 回读的一致性（受控同帧对照）

`ab-matrix` 曾提出「debug view 显示非零内容却与 GPU 回读全零矛盾，属 present 层绑定问题」。我用**同一状态、连续取数**的受控实验复核，结论是**该矛盾不成立，present 绑定忠实**，原观察是时序假象。数据：`tools/p2/_review-runtime-dbgvel.mjs`、`tools/p2/_review-runtime-cut3.mjs`。

| 状态 | `readSignalStats('VelocityBuffer')` | `captureImage()` + `setDebugSignal('VelocityBuffer')` | 一致性 |
|---|---|---|---|
| 静态 live（切回 live 后 settle 40 帧，让 OrbitControls damping 收敛） | 逐位 `[0,0,0,1]` | mean **0** / stddev **0** / nonBlackFraction **0**（纯黑） | 一致 |
| scripted（相机每帧跳 1 m） | mean `[0.00686, 0.00610, 0, 1]`、max `[0.06982, 0.08148, 0, 1]` | mean 29.23 / stddev 34.67 / nonBlackFraction 0.479 | 一致 |

对照组证明 `fxaaNodes[].value` 重绑本身有效：`dbg-null` 画布 mean 94.69、`dbg-DirectDiffuseIrradiance` 34.22、`dbg-AOFilteredDepth` 123.79，三者互不相同（若重绑失效则都会等于 FinalHDR）。

**矛盾来源**：debug 截图与 RT 回读不在同一状态。我主探针里的 `dbg-VelocityBuffer` 截图也曾出现非零（mean 15.36 / stddev 27.43），但它是在 `setInputMode` 循环刚从 `scripted` 切回 `live` 之后拍摄的 —— **OrbitControls damping 残余运动**使相机仍在动、velocity 非零，于是 debug view 自然非黑；而 RT 回读取自另一个静止时刻。`ab-matrix` 的 `camMoved=5.04` 相机运动测试同理（live/orbit 拖拽），与 P03 真实写入一致，不构成「RT 未写入」证据。

**R-17 逐帧强化证据（HEAD 树）**：replay 模式 frame 309→310→311→312 连续 4 帧，`status().camera.position` 的 x 依次 `-0.78930 → -0.78796 → -0.78662 → -0.78528`（每帧 Δ≈0.00134，相机确实在动），四帧 `VelocityBuffer` 均逐位 `[0,0,0,1]`；frame 20→70 段同样如此。因此不是「偶尔采到静止帧」。R-17 的边界保持为：**仅 replay 输入模式**产出零速度，静态 live 的零值正确、scripted/live 运动时非零，P03 本身不是空 pass。R-17 的最终机理定位与「当前工作树已不复现」的同脚本对照见 §8.2；本 §8.5 关于 debug rebind 忠实 / wrong-signal 假阳性的结论不受该修订影响。

---

## 9. 与验收层断言阈值的对齐（应 `verification-hardening` 请求）

`verification-hardening` 已把 `verify-p2.ts` 的 `supported` 标签绑定到逐特性 GPU 证据（证据名须含 GPU/readback/per-pixel/A-B/diff，纯 config 回显不算），并新增/收紧断言且**按要求如实保留、未放宽阈值**。我把自己的 GPU 实测值逐条对齐，供其判断「断言失败」到底意味着什么。

**口径差异（必须先统一，否则会误判）**
- 我的 `captureImage()` 逐像素指标：`meanAbsDelta` = 逐像素 `|ΔR|+|ΔG|+|ΔB|` 的均值；`changedFraction` = `sum(|ΔR|+|ΔG|+|ΔB|) > 6` 的像素占比。
- `verify-runtime.mjs` 的 `diffStats`：`la = (R+G+B)/3`，`meanAbsDiff` = `|la-lb|` 的均值，`changedFraction` = `|la-lb| > 6` 的占比。即它的 `meanAbsDiff` 约为我的 `meanAbsDelta / 3`，阈值 `d>6` 等价于我的 `>18`，因此 `changedFraction` 也显著更小。
- 且 `locator('#viewport canvas').screenshot()` 是页面裁剪、含 HUD 叠加，实测噪声 `meanAbsDelta 0.056–0.135` / `changedFraction 0.00018–0.00048`（HEAD 树）；`captureImage()` 取 `toDataURL` 原始画布，HEAD 树下同配置重复为逐位 0 差异（当前树 A2 接线后逐帧有时域抖动，须 `setPaused(true)` 冻结帧才回 0，见 §0）。**建议验收层统一改用 `captureImage()` 并在冻结帧下取样**。

| 断言 | 阈值 | 我的实测（captureImage，sum-RGB 口径） | 换算到 diffStats 口径 | 判定与提醒 |
|---|---|---|---|---|
| PCF `hard`↔`pcf` | `meanAbsDiff>0.5 && changedFraction>0.01` | `0.294` / `0.00979` | ≈`0.098` / ≈`0.002` | **必失败**（与现有报告 0.09/0.002 吻合）。但 **PCF 确实生效**：0.98% 像素的边缘差异、重复测量 0 噪声（**HEAD 树**）、`hard`↔`pcf` 与 `pcf`↔`pcss` 对称。失败原因是「仅边缘变化」的效果无法把全局均值推到 0.5，**不是 PCF 未实现**。真正的 PCF 缺陷是 `pcss≡hard`（R-02）。建议把该失败标注为「效果过弱/阈值与度量口径不匹配」，或改用边缘 ROI 的 max-abs-diff / 原始画布 changedFraction 断言，不要据此把 `direct_shadow_pcf` 判为虚假声称。**当前树补充（`shader-audit` §8）**：A2 接线后同配置不同帧约 5% 像素时域变化（`repeat meanAbsDelta 1.776 / changedFraction 0.05306 / maxAbsDiff 166`），`verify-runtime.mjs` 的 `pcfRepeat===0` 会确定性失败，但成因是 A2 真实时域抖动、**不是 PCF 未实现**；且 `pcfEdge`（`1.759 / 5.65% / 140`）现与 repeat 量级相当，该 gate 形式上过但已不能隔离 PCF 核，建议改用 `setPaused(true)` 冻结帧下的边缘 ROI 断言（冻结帧才回 `0/0/0`）。**独立印证（`verification-hardening` 全量回归只读诊断）**：rAF 自然推进相邻两帧 raw canvas 自身即 ~4.5% 像素变化（`meanAbsDelta 1.389 / changedFraction 0.045 / maxAbsDiff 132`，与上者同向），`setPaused(true)` 冻结帧（frameIndex 65→65）两次 capture 逐位全 0，连拍 5 次 `emptyCount=0` 排除空 dataURL —— 故 `captureImage()` 本身确定性成立，两条 `verify:runtime` PCF determinism FAIL 的根因就是 A2 时域抖动，而非 API 非确定、空 dataURL 或 PCF 未实现。 |
| AA `off`↔`msaa4` | `meanAbsDiff>0.05` | `0.54` / `0.00862` | ≈`0.18` | 通过 |
| AA `off`↔`fxaa` | `meanAbsDiff>0.05` | `0.783` / `0.02001` | ≈`0.26` | 通过 |
| environment preset 逐像素 diff | 有 diff | presentation 下 `FoggedHDR.max[2]` Δ0.90，画布强差异 | — | 通过。**注意**：strict_screen 下 8 个 RT 的 mean/min/max 全 0 差异（IBL 通道全关、背景只在 P17 画布生效），若断言读 RT 会假失败；必须读画布或先开 IBL 通道。 |
| strict↔presentation 逐像素 diff | 有 diff | `reflection.fallback='none'` 使 `ClearOpaqueHDR.max[2]` 3.379→1.983（Δ1.40） | — | 通过 |
| `VelocityBuffer` 静止≈0 | ≈0 | live 静止逐位 `[0,0,0,1]`（HEAD 树） | — | 通过。但 **replay 模式（HEAD 树）也恒零**（R-17），若断言只测「静止」会漏掉基准输入模式下的退化。**度量陷阱**：`readSignalStats` 按 5 位小数 round，修复后正确 replay velocity 仅 1e-4~3e-4 UV / mean≈6e-5，会被 `mean===0`/`max===0` 误判；三模式断言须回读原始 f16 或用 >1e-5 阈值（已交 #30 落地，阈值 0.001→1e-5），详见 §8.2。 |
| `TransparentAccum` T01 非零 | 非零 | mean `[0.0152,0.0213,0.0273,0.0304]`、max `[0.349,0.488,0.627,0.697]`、`zeroAlphaFraction 0.956` | — | 「mean/max 非零」通过。**警告**：仅约 4.4% 像素被半透明面板覆盖，若断言写成 `nonBlackFraction>0.5` 或 `zeroAlphaFraction<0.5` 会假失败。 |
| `ShadowDepth` 非常数(<1) | <1 且非常数 | mean `0.7626`、min `0.3101`、max `1.0` | — | 「mean<1」或「stddev>0」通过。**警告**：天空/远平面像素恰为 1.0，若断言写成 `max<1` 会假失败。 |

另：`verify-p2.ts` 要求证据名含 GPU/readback/per-pixel/A-B/diff、纯 config 回显不算数 —— 这与我的 R-16（`verify-runtime.mjs:271-278` 的 AA 只校验 `status().antialiasing` 回显）和 `claims-audit` 的结论一致，方向正确。

**噪声上界换算补充（避免把 0.05 阈值与 0.135 直接比较）**：我报的 HUD 叠加噪声 `0.056–0.135` 是 `meanAbsDelta`（sum-RGB 口径）。换算到 `diffStats` 的 `meanAbsDiff`（mean-of-RGB）是约 `0.019–0.045`。因此 AA 阈值 `>0.05` 虽只略高于噪声上界，但实测信号 `off↔msaa4 ≈ 0.18`、`off↔fxaa ≈ 0.26` 都远高于噪声，断言不会假通过；若仍想彻底消除页裁剪噪声，把该组对比改为 `captureImage()` 原始画布即可（HEAD 树下同配置重复为逐位 0 差异；当前树须 `setPaused(true)` 冻结帧，见 §0）。`PCF` 那行则要反过来注意：它的信号 `≈0.098` 也仅略高于噪声上界，噪声会污染 `changedFraction`，这也是建议改用原始画布的原因之一。
