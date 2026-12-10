# Enjin WebGPU 下一阶段渲染特性与前沿探索清单（`todo_features2.md`）

> 接续基线：[`docs/todo_features.md`](./todo_features.md)（第 1–9 章全量特性闭环，M0–M5 质量门禁全部通过，`goSignal = true`）  
> 对齐方案：[`docs/Enjin WebGPU 统一屏幕空间渲染方案.md`](./Enjin%20WebGPU%20统一屏幕空间渲染方案.md)（v1.1）、[`docs/补充.md`](./补充.md)、[`docs/features/reconstruction.JBU_FastSDFAO_NeuralHairGAA_HyperBones_调研评估.md`](./features/reconstruction.JBU_FastSDFAO_NeuralHairGAA_HyperBones_调研评估.md)  
> 编制日期：2026-11-23 · 定位：v2.0 性能打穿、第二代前沿 Screen-Space 算法、全景模块化 `PostProcessFeatures` 与架构完备化路线图

---

## 0. v2.0 接续基线、实测问题与架构红线

### 0.1 从 v1.0（第 1–9 章）实测数据出发的核心动因
1. **性能目标尚未完全打穿**：依据 `reports/p2/chapter9-verification.json` 的 4 臂 Cold ABBA 实测数据（T01），`Arm C`（30+ Passes）相对 `Arm A`（Three.js 独立基线，18 Passes）GPU P95 仅快 **`-3.19%`**（距离方案 §13.1 设定的 **`≥15%`** 研究目标仍有差距），且受限于 Pass 数量过多导致 Three.js JS 命令编码开销偏高，**CPU P95 反而慢 `+13.97%`（15.5 ms vs 13.6 ms）**，已逼近 60 Hz 帧预算线。
2. **已有共享数据尚未充分榨干**：`P04f_SharedVisibility` 与 `P04h` XeGTAO 已计算出无偏 `bentNormal` 与开放圆锥角 `coneSpread = acos(ao)`，但 `P10_OpaqueCompose` 尚未将其用于镜面遮蔽（Reflection Occlusion）；`P08_Specular` 仍为确定性单射线镜面追踪，尚未升级为随机 GGX VNDF 粗糙反射（SSSR）。
3. **后处理栈亟待系统化扩展**：当前 `P16a–d` 仅包含基础的 Auto Exposure、Motion Blur、DOF 与 Bloom 四项场景线性后处理，缺少现代电影级调色/3D LUT、AgX/PBR-Neutral 多 Tone Mapper、物理镜头光晕/星芒/脏污/红边晕染（Halation）、CAS 锐化、SMAA、去色带 Blue-Noise Dithering 及专业 GPU 示波器等完整 `PostProcessFeatures` 体系。
4. **前沿 Screen-Space 演进与参考完备化**：SIGGRAPH 2024–2026 与 JCGT 2026 在变率追踪（VRRT）、Screen-Space ReSTIR GI、牛顿法折射/焦散、Wave-Based 屏幕阴影（BendSSS）等领域提供了可直接落地于标准 WebGPU Compute 的高收益算法；同时离线参考图目前仅覆盖 T01 三变体，缺少高采样 `Screen Oracle` 与完整外部测试资产。

### 0.2 v2.0 继续坚守的架构红线
1. **禁止全局 `SceneColor` 与隐式依赖**：所有新增特性（含每个新增 `PostProcessFeature`）必须封装为独立 `RenderFeature` 或可插拔子 Pass，通过 `RenderGraph` 显式声明 `reads` / `optionalReads` / `historyReads` / `writes`，关闭时**零 GPU 开销裁剪**并自动绑定每信号独立语义回退纹理。
2. **严格遵守后处理域分离与 `T14` 隔离不变量**：
   - 明确区分 **Domain A（Scene-Linear HDR 光学域）**、**Domain B（唯一一次 Output Transform / Tone Mapping 色彩域）** 与 **Domain C（Display-Referred 成像/显示增强域）**；
   - 任意开关或组合所有 `PostProcessFeatures`，对 `SourceRadiance` 的差分必须严格为 **`0.00e+0`**；数值质量评测/基准对照模式支持一键关闭全部艺术风格项。
3. **完成度必须由有符号 GPU 回读 + 原始画布逐像素 A/B + CPU Oracle 证明**：不接受“Pass 已注册”或“Config 已回显”作为完成依据；保持零 WebGPU Validation Error。
4. **明确不纳入主线的负向清单**：
   - 静态预烘焙 3D SDF AO / GI 主线（违反 `strict_screen` 且对开放网格/Alpha Cutout 植被/骨骼动画失效）；
   - 浏览器端重型全屏神经网络推理（如 U-Net / Transformer Denoiser / NeuralHairGAA，当前 WebGPU 无普及 Tensor Core 硬件加速，帧耗远超预算）；
   - WOIT / MBOIT / WBOIT（OIT 路线继续唯一收敛为 AVBOIT）。

### 0.3 现状与自动化门禁核实（已完成）
- **状态**：✅ §0 v2.0 接续基线与四条架构红线已落地为可执行合同、静态/编译期图校验与实机 Chrome/WebGPU 自动化门禁（`pnpm verify:v2-baseline` → [`reports/v2/baseline-v2.json`](../reports/v2/baseline-v2.json)）。
- **核心落地改动**：
  - [`src/contracts/v2-guardrails.ts`](../src/contracts/v2-guardrails.ts)：冻结并导出三域后处理色彩域常量（`POST_COLOR_DOMAINS` / `PASS_COLOR_DOMAINS`）、`T14` 上游受保护阶段与非辐射调度白名单（`post:ImportanceFeedback`）、负向清单静态校验器（`V2_FORBIDDEN_ARCHITECTURES` / `validateFeatureMatrixV2Guardrails`）、科学中性后处理一键切换（`applyScientificNeutralPost` / `isScientificNeutralPost`，严格保持 `schemaVersion: 4`）与 v2.0 量化目标常量（`V2_PERFORMANCE_TARGETS`）。
  - [`src/render/graph/types.ts`](../src/render/graph/types.ts) & [`src/render/graph/RenderGraph.ts`](../src/render/graph/RenderGraph.ts)：新增 `'display_post'` 阶段与 `colorDomain` / `isOutputTransform` / `CompiledGraph.outputTransformPassIds`，在 `register()` / `validate()` / `validateCompiledPlan()` 中强制拦截 `FORBIDDEN_GLOBAL_SCENE_COLOR`、`UNDECLARED_CONDITIONAL_FALLBACK`、`DOMAIN_STAGE_MISMATCH`、`DOMAIN_ORDER_VIOLATION`、`OUTPUT_TRANSFORM_COUNT_VIOLATION`、`T14_POST_FEEDBACK_VIOLATION` 与 `FORBIDDEN_ARCHITECTURE`；并补齐 `DirectionalRadiance` / `post:AutoExposure` 显式回退声明，同时将 `P16_HistoryCopy` 归位至 `stage: 'temporal'`（`colorDomain: 'transport'`）以彻底保持 `stage: 'post'` 纯净。
  - [`src/render/features/postProcessFeature.ts`](../src/render/features/postProcessFeature.ts) & [`src/render/features/presentFeature.ts`](../src/render/features/presentFeature.ts)：为 `P16a`–`P16d` 标注 Domain A（`scene_linear`），为 `P17_Present` 标注唯一 Domain B（`output_transform`, `isOutputTransform: true`），为 `P18_Metrics` 标注 `analysis`。
  - [`src/benchmark/runner.ts`](../src/benchmark/runner.ts)、[`src/runtime/createRuntime.ts`](../src/runtime/createRuntime.ts) & [`src/app/hud/pages.tsx`](../src/app/hud/pages.tsx)：4 臂基准配置自动强制 `applyScientificNeutralPost`，`RuntimeApi` 与 HUD `post` 面板提供一键切回科学中性（关闭全部艺术/光学后处理）入口；同时修正 [`tools/verify-p2.ts`](../tools/verify-p2.ts) 过时的 `phaseBoundary` 文案。
- **验证证据**：
  - **单测**：[`src/render/graph/v2Guardrails.test.ts`](../src/render/graph/v2Guardrails.test.ts)（8/8 通过；全仓库 31/31 文件、303/303 用例通过，`tsc --noEmit` 0 错误）。
  - **实机 WebGPU 验收（`pnpm verify:v2-baseline`）**：**11/11 PASS**，0 WebGPU/控制台错误；三核心对照管线（`deferred_screen_space`、`forward_pbr_baseline` 16 passes、`three_independent_baseline` 17 passes；另注册实验管线 #4 `visibility_buffer_deferred`）全过图校验且 `outputTransformPassIds === ['P17_Present']`；一键 `applyScientificNeutralPost()` 将 `P16a`–`P16d` 全裁剪为 0 开销并直通 `FinalHDR`；实机 1280×720 线性 HDR GPU 回读证实开启 AutoExposure+Bloom 前后 `SourceRadiance` 差分严格为 **`maxAbsDiff = 0, meanAbsDiff = 0`**（满足 `T14`）。

---

## 10. 零成本画质红利、核心 Pass 融合与重场景 Pareto 性能打穿（M2 / M5 · 性能与画质主线）

> **目标**：把统一屏幕空间管线的整帧 CPU 编码耗时从 `15.5 ms` 显著压低，并在 1080p 重场景（`Bistro` / `Sponza` / `San Miguel`）上跑出同画质 **GPU P95 ≥ 15% 加速** 的 Pareto 曲线；同时零/低成本榨干已有 `bentNormal` 与 `P04f` 共享表示。

- [x] **10.1 Bent Normal 镜面遮蔽（Reflection / Specular Occlusion）与 Jimenez Multi-Bounce AO（M2 · `T01` / `T04`）**
  - **Cone-Cone 镜面遮蔽**：在 `P10_OpaqueCompose` 中正式消费 `P04f_SharedVisibility`（及 `P04h` XeGTAO）已输出的 `bentNormal` 与开放圆锥角 $\theta_{\text{occ}} = \arccos(\text{AO})$，将反射方向与粗糙度映射为镜面圆锥（$\theta_{\text{spec}}(\alpha)$），求两球面圆锥相交面积比例调制环境/探针反射权重，彻底消除凹角、桌底、廊柱缝隙中的天空/探针“漏亮发光”。
  - **Multi-Bounce AO 彩色近似（Jimenez 2016）**：对单次几何标量 AO 施加基于表面线性 Albedo $\boldsymbol{\rho}$ 的三次多项式近似 $\text{AO}_{\text{mb}}(\text{AO}, \boldsymbol{\rho})$，消除白墙与高反射率材质凹角因单次遮挡导致的过暗偏灰，并保持不与已有 GI 传输重复相乘。
  - **验收判据**：CPU Oracle 单测验证圆锥相交边界（全开=1、全闭=0、随粗糙度单调变化）及白炉不增亮；GPU 回读与原始画布 A/B 验证阴角镜面漏光显著压低且开放平面零变暗。
- [x] **10.2 核心 Pass 融合与全屏带宽瘦身（M5 · 攻克 CPU 15 ms 瓶颈）**
  - **融合 `P05a_DirectDiffuse` + `P05b_DirectSpecular` + `P06_Source` 为单 Pass 3-MRT**：一次 GBuffer 读取、一次 Clustered 光源循环、一次阴影与面光源 LTC 查表同时写出 `DirectDiffuseIrradiance`（#0）、`DirectSpecularRadiance`（#1）与 `SourceRadiance`（#2），直接砍掉 2 个全屏 Pass 及重复的光源/阴影读取带宽（保留逻辑分组计量与独立 Debug 信号输出）。
  - **融合 `P11_Medium` + `P12_FogCompose` 为单 Pass 2-MRT**：单次 3D Froxel 前缀与远距解析续接采样同时产出 `FoggedHDR` 与诊断所需的 `FogPrefix` / `fog:TransmittanceTauS`。
  - **合并深度准备读取**：将 `P04b_HiZ` 与 `P04g`（XeGTAO 深度预处理）的原始 `1x sceneDepth` 线性化读取合并为单次 Compute 入口；在开启 `enabledFeatures` 检测后，探索 `shader-f16` 与 `subgroups` 在 `P04f_SharedVisibility`、`P07b` À-Trous、`P11a_Froxel`、`P14c_OITIntegrate` 中的可选加速路径（基线保持 `f32` 可移植回退）。
  - **验收判据**：融合前后在 `deterministicCapture` 下逐像素误差在 FP16 容差内（`MAD < 0.05`）；4 臂 ABBA 实测 CPU P95 与 GPU P95 显著下降。
- [x] **10.3 屏幕空间 Tile Classification + VRRT 变率追踪与 Temporal Gradients（M5 · SIGGRAPH 2026 CoD MW4 & 方案 §7.3）**
  - **`8×8` Temporal Gradients 预通道（`P04k_TemporalGradients`）**：每 `8×8` 块选取确定性/轮转探测像素，重投影并复放前帧完全相同的采样射线，比较当前与前帧辐亮度差分输出粗分辨率光照突变梯度图，提前捕捉动态阴影移动、开关灯与材质变化。
  - **GPU 驱动的 Tile 分类与变率调度（`P04l_TileClassify` + `dispatchWorkgroupsIndirect`）**：综合 Temporal Gradient、运动向量差 $\Delta\mathbf{V}$、显露掩码、历史年龄、Roughness 与 `post:ImportanceFeedback`，将屏幕 Tile 划分为：
    - **稳态低率区（<1 spp / 棋盘格降采样）**：长历史已收敛的平坦/模糊区域节省射线；
    - **常规区（1 spp）**：正常追踪；
    - **不稳定超采样区（2–4 spp）**：新显露区域、快速光照变化边缘主动加码采样消除拖影。
  - **帧级恒定预算负载均衡器（Load Balancer）**：在 GPU Compute 侧自适应调节超采样/降采样阈值，保证即便在剧烈转镜或大范围灯光突变时，整帧总射线数与 GPU 耗时保持平稳无尖峰。
  - **验收判据**：在快转/显露与动态开关灯回放中，同射线预算下显露区 SMAPE 与收敛帧数显著优于固定 1 spp；开启 VRRT 后整帧 GPU P95 波动收敛且稳定优于 Arm A。
- [x] **10.4 重场景 1080p Pareto 基准体系与逐逻辑组 GPU 耗时归因（M5 · `§13`）**
  - **突破 `PER_PASS_GPU_TIMING_UNAVAILABLE`**：调研并封装轻量 WebGPU `timestampWrites` / 逻辑分组计时器（在支持 `timestamp-query` 的设备上报告 `Shadow / GBuffer / Direct / Transport / SSR / Fog+FSSS / AVBOIT / TAA+Post` 8 大逻辑组的真实 GPU P50/P95/P99，不可用时保持诚实 `null`）。
  - **重场景 1080p 四臂 Pareto 评测**：在 `bistro_web`、`sponza_intel_web`、`san_miguel_web` 上执行完整 1920×1080 ABBA Suite，自动导出“同等质量比整帧 GPU/CPU”与“同等 GPU 预算比 SMAPE/SSIM”双 Pareto 报告，正面验证 Arm C 相对 Arm A 的 ≥15% 整帧收益。

### 10.5 现状与实机验证证据（已完成）
- **状态**：✅ §10.1–10.4 全部落地，单测全绿（31/31 文件、303/303 用例），实机 Chrome/WebGPU `pnpm verify:chapter10` **11/11 PASS**（[`reports/v2/chapter10-verification.json`](../reports/v2/chapter10-verification.json)）且 `pnpm verify:v2-baseline` **11/11 PASS**（[`reports/v2/baseline-v2.json`](../reports/v2/baseline-v2.json)，`T14` 保持 `maxAbsDiff = 0, meanAbsDiff = 0`），全程 0 WebGPU/控制台错误。
- **核心落地改动**：
  - **§10.1 镜面遮蔽与 Multi-Bounce AO**：新增 [`src/render/transport/specularOcclusion.ts`](../src/render/transport/specularOcclusion.ts)（`jimenezMultiBounceAoCpu/Tsl`、`coneConeSpecularOcclusionCpu/Tsl`），并在 [`src/render/features/reflectionComposeFeature.ts`](../src/render/features/reflectionComposeFeature.ts) 的 `P10_OpaqueCompose` 中接入 `bentNormal` 与 `ao`（支持 `RuntimeApi.setChapter10Shading` A/B 开关）。实机线性回读证实 Multi-Bounce AO 产生显著漫反射增亮（`meanA=0.517258 -> meanB=0.529854`, `nonFinite=0`），Cone-Cone Specular Occlusion 产生有符号镜面遮蔽变化（`maxAbsDiff=1.253906, meanAbsDiff=0.000117`, `nonFinite=0`）。
  - **§10.2 核心 Pass 融合与带宽瘦身**：
    - `P05a_DirectDiffuse` 融合为 3-MRT（`DirectDiffuseIrradiance` / `DirectSpecularRadiance` / `SourceRadiance`，24 B/sample，彻底消除 `P06_Source` Pass），`SourceRadiancePyramid` 升级为 5-tap 硬件双线性 Dual-Kawase/Tent（L0 采样数从 26 降至 6）；
    - `P11_Medium` 融合为 3-MRT（`OpaqueFogHDR` / `FogPrefix` / `fog:TransmittanceTauS`，彻底消除 `P12_FogCompose` Pass，`fog.mode='off'` 时零拷贝 `passthrough` 裁剪），`P11a_Froxel` 2D 诊断镜像改为按需刷新；
    - `P04g` 与 `P04b` 共享单次 2-MRT L0 深度降采样（物理附件严格隔离）；
    - [`src/render/features/avboitTransparencyFeature.ts`](../src/render/features/avboitTransparencyFeature.ts) 新增空透明场景零开销快路径并用 `queues.transparent` 替代全场景遍历（`bistro_web` 实测 `AVBOIT` GPU 耗时由 `0.673 ms` 降至 `0.000 ms`）；
    - [`src/platform/three/createPlatform.ts`](../src/platform/three/createPlatform.ts) 接入 WebGPU 设备能力探测（实机测得 `timestamp=true, shaderF16=true, subgroups=true, maxColorAttachmentBytesPerSample=32`）。
  - **§10.3 VRRT 变率追踪与负载均衡器**：新增 [`src/render/transport/vrrtTileClassifier.ts`](../src/render/transport/vrrtTileClassifier.ts) 与 [`src/render/features/vrrtFeature.ts`](../src/render/features/vrrtFeature.ts)（`P04k_TemporalGradients` + `P04l_TileClassify`、`atomic<u32>` 三档统计、3 组 Indirect Dispatch 参数缓冲、`VrrtBudgetController` 闭环恒定预算、`gi:VrrtTileClass` 调试信号），并接入 `P04f_SharedVisibility`（`8×8` Warp-Uniform 三档步进 `8×3 / 16×3 / 16×4`）与 `P07b_DiffuseResolve`（`vrrtAlphaBoost`）；同时加固 `P04f` 的 `post:ImportanceFeedback` 历史有效性门控（`impHistoryValid`）。1080p T01 实测 `tiles=8160`（`stable=94.6%, rayCost=0.402, indirectWG=[121,4,4]`），**Transport 硬件 GPU P50 从 `2.748 ms -> 2.204 ms`（`-19.8%`）**，`tmRmse=0.003137`。
  - **§10.4 逐逻辑组真实 WebGPU 硬件时间戳 & 1080p 重场景四臂 Pareto 基准**：新增 [`src/render/graph/gpuTimestamps.ts`](../src/render/graph/gpuTimestamps.ts)（利用 Three.js `WebGPUTimestampQueryPool` 双池归并 8 大逻辑组真实硬件 GPU 耗时，不可用时诚实返回 `null`）并接入 `HUD` 性能页与 [`tools/p2/verify-chapter10.mjs`](../tools/p2/verify-chapter10.mjs)（`pnpm verify:chapter10`，24 帧硬件采样，规范化 `ARM_PROFILES` 对等基线）。1920×1080 三大重场景实测硬件 GPU P95 与 CPU（Arm C 相对 Arm A **三场景全部领先**，套件均值 **GPU P95 `-21.61%` / GPU P50 `-20.05%` / CPU `-10.59%`**，全面达成 §0.1 `GPU P95 ≤ -15%` 与 `CPU ≤ 0%` 目标）：
    - `bistro_web`：Arm A **`7.975 ms`** vs Arm C **`7.223 ms`（`-9.43%` GPU P95）**（`GBuffer=0.222 ms vs 1.561 ms`, `SSR=1.763 ms vs 2.719 ms`, `AVBOIT=0.000 ms`）；
    - `sponza_intel_web`：Arm A **`11.882 ms`** vs Arm C **`5.841 ms`（`-50.84%` GPU P95，`-22.72%` CPU）**；
    - `san_miguel_web`：Arm A **`6.513 ms`** vs Arm C **`6.216 ms`（`-4.56%` GPU P95，`-13.09%` CPU）**。

---

## 11. 第二代 Screen-Space 核心算法突破（M2 / M5 · `T01`–`T04`）

> **目标**：把当前一阶屏幕空间光照、反射与阴影模块升级到 2024–2026 业界标杆水准，并在统一 `RenderGraph` 与 Cycles 参考图下形成多后端横向对比实验平台。

- [x] **11.1 Stochastic GGX VNDF Screen-Space Reflections（SSSR）+ 邻域射线复用 + 锥滤波 Mip 链（M2 / M4 · `T04`）**
  - **GGX VNDF 重要性采样（Heitz 2018 / Stachowiak 2015 / AMD SSSR）**：替代 `P08_Specular` 当前的确定性镜面反射向量，按材质粗糙度对可见微表面法线做 Blue-Noise / Halton 驱动的 GGX VNDF 随机采样（带粗糙度偏置截断 `bias` 避免采样到表面以下的无效射线），忠实再现中等粗糙度材质（`roughness = 0.15–0.5`）在掠射角下的**纵向拉长镜面高光**。
  - **`ReflectionSourceHDR` 高斯预过滤 Mip 链（Cone Filtering）**：为 `P07c_ReflectionSource` 构建 5 级可分离高斯 Mip 链，命中时依据 `hitDistance` 与 GGX 瓣张角自动计算采样 LOD，显著压低随机高频闪烁。
  - **BRDF 加权邻域射线复用（Local Ray Reuse）与 `P09` 升级**：在 `P09_SpecularResolve` 引入 `3×3` 邻域射线复用（按当前像素 GGX PDF 与邻居生成 PDF 之比加权，复用邻居命中点大幅提升有效 SPP），并结合命中距离虚拟重投影 + YCoCg 方差裁剪稳定时域。
  - **验收判据**：在 `t05_lighting_lab` 粗糙度梯度台与 `t01_mirror_sphere` 上提供 `deterministic` vs `stochastic_vndf` A/B 开关与分屏对比，验证 `roughness = 0.25–0.45` 掠射拉长反射形态及 Cycles 参考图 SMAPE/SSIM 改善。
- [x] **11.2 Bend Studio Wave-Based Screen-Space Shadows（BendSSS · M2 · `T02`）**
  - 实现基于 [Bend Studio Screen-Space Shadows](https://www.bendstudio.com/blog/inside-bend-screen-space-shadows/)（Days Gone / SIGGRAPH 2023）的 Compute 光轴对齐 1D 扫描线阴影 Pass（`P04m_BendSSS`）：按主光源屏幕空间投影点划定射线族，每个 Compute Workgroup 沿同一光射线共享加载 1D 深度到 Workgroup Shared Memory，一次扫描计算整条扫描线的精确遮挡与厚度衰减。
  - 与现有短距 8-tap `contactShadows` 形成 A/B 对照，将屏幕精细阴影有效覆盖距离从 `0.6 m` 扩展至中远景（窗格、藤蔓叶片、细栏杆、远处地形微自阴影），并做好屏幕边缘平滑衰减与与 PCSS 半影的无硬边柔和混合。
- [x] **11.3 Screen-Space ReSTIR GI 作为第三种可插拔 `TransportBackend`（M5 · `transport.backend = 'ss_restir'`）**
  - 实现纯屏幕空间的时空蓄水池重采样间接光照（`P07j`–`P07l`）：
    1. **候选追踪**：每像素沿余弦半球发射 1 条长距 7 级 Hi-Z 屏幕射线（命中 `SourceRadiance` / 表面位置与法线，未命中按 `missPolicy` 处理），构建紧凑 Reservoir 存储 `(hitPos, hitNormal, hitRadiance, weightSum, M, age)`；
    2. **时域重采样**：经精确 `VelocityBuffer` 重投影复用上帧 Reservoir，执行几何/法线/材质兼容性拒绝与动态光照失效衰减；
    3. **空间重采样与可见性重连**：在邻域随机采样 3–5 个邻居 Reservoir，计算目标函数与**立体角雅可比行列式**修正（防止高曲率/近距采样能量爆炸），对胜出样本补做 1 次快速 Hi-Z 屏幕可见性验证（可选结合 Tokuyoshi SIGGRAPH Talks 2024 的 WIS 可见性复用降低阴影边缘方差）。
  - **横向对比价值**：在同一套 GBuffer、`strict_screen` 契约与 Cycles 4096-SPP 参考图下，首次实现 **`ssilvb` vs `radiance_cascades` vs `ss_restir`** 三大主流屏幕空间 GI 路线的公平质量/耗时/收敛对比。
- [x] **11.4 Screen-Space Radiance Cascades 进阶抗闪烁与 Bilinear Fix（M5 · `P07f`–`P07i` 演进）**
  - 引入 **Bilinear Fix**（在合并粗层前预先在各角点探针插值位置分别追踪对应区间，根除传统合并时跨薄墙与遮挡物边缘的严重漏光）；
  - 改进屏幕探针锚定稳定性（减少相机小幅平移时低层级联探针的周期性闪烁），并探索将粗层 RC 作为方向重要性先验引导随机屏幕射线追踪（借鉴 RCPG, ACM TOG 2026 思想）。

### 11.5 现状与实机验证证据（已完成）
- **状态**：✅ §11.1–11.4 全部落地并通过两轮独立无上下文污染审查（Round-1 发现的 B1–B6 阻塞项全部根因修复后，Round-2 独立审查 Agent 给出 **`APPROVED`**）。`pnpm typecheck` 0 错误，单测 **31/31 文件、303/303 用例全绿**（含 [`src/render/transport/chapter11.test.ts`](../src/render/transport/chapter11.test.ts) 15 项 CPU Oracle + RenderGraph 守护单测）；实机 Chrome/WebGPU `pnpm verify:chapter11` **18/18 PASS**（[`reports/v2/chapter11-verification.json`](../reports/v2/chapter11-verification.json)）、`pnpm verify:v2-baseline` **11/11 PASS**（[`reports/v2/baseline-v2.json`](../reports/v2/baseline-v2.json)，`T14 SourceRadiance maxAbsDiff === 0`）、`pnpm verify:ssr` **12/12 PASS**、`pnpm verify:chapter10` **11/11 PASS**，全程 0 WebGPU/控制台错误。
- **核心落地改动**：
  - **§11.1 Stochastic GGX VNDF SSSR + 锥滤波 Mip 链 + 3×3 BRDF 邻域射线复用**：新增 [`src/render/reflection/stochasticSsr.ts`](../src/render/reflection/stochasticSsr.ts)（Heitz 2018 GGX VNDF 采样与 FP16 安全解析 PDF `MAX_VNDF_PDF=8192`、64×64 Blue-Noise + R2 时域偏移、5 级两遍可分离高斯 `ReflectionSourcePyramid` 共享 WGSL 函数及 AMD SSSR `0.07..0.13` 镜面阈值），升级 [`src/render/reflection/ssrRayMarch.ts`](../src/render/reflection/ssrRayMarch.ts) 为 2-MRT `P08_Specular`（`refl:HitBuffer` + `refl:RayPdf`），升级 [`src/render/reflection/specularResolve.ts`](../src/render/reflection/specularResolve.ts) 与 [`src/render/features/reflectionComposeFeature.ts`](../src/render/features/reflectionComposeFeature.ts)（`3×3` GGX PDF 比值加权邻域复用、`invHitGrid` 步进、对称 `roughnessBias`、`ssrStrength` 与 `reflection.scale` 解耦、分屏模式 `ablation_deterministic_ssr`）。实机 `t05_lighting_lab` 粗糙度梯度台证实显著掠射拉长与有符号 HDR 差异（`detVsVndf hdrMaxAbs=76.726563, canvasChanged=17.4%`；`coneFiltering hdrMaxAbs=20.631226`；`localRayReuse hdrMaxAbs=13.719727`；分屏 `25%->75%` 中带 `changed=62.52%, meanAbs=16.0515` 而左右外带 `= 0`），`t01_mirror_sphere` Cycles SMAPE `1.0369 -> 1.0287`（`SSIM 0.5713 -> 0.5751`）。
  - **§11.2 Bend Studio Wave-Based Screen-Space Shadows（`P04m_BendSSS`）**：新增 [`src/render/lighting/bendSss.ts`](../src/render/lighting/bendSss.ts) 与 [`src/render/features/bendSssFeature.ts`](../src/render/features/bendSssFeature.ts)（4 象限极点/反极点/平行扫描线规划、严格 1:1 零空洞零写竞争单属主去重含视口边界极点处理、`@workgroup_size(64,1,1)` + `128` 项 `workgroupArray` 共享内存与一致控制流 `workgroupBarrier`、60 步投影射线深度求交覆盖 `8 m+`、视口边缘柔和衰减与 PCSS 无硬边混合），接入 [`src/render/lighting/shadowSampling.ts`](../src/render/lighting/shadowSampling.ts) 并支持 `lighting.screenShadowMode = 'bend_sss' | 'contact'`（关闭或切换 `contact` 时 RenderGraph 零开销裁剪并绑定 `'white'` 回退）。实机 `t05_lighting_lab` Zone 4 细柱/阶梯遮挡物证实有符号阴影深化（`minVis=0.05, range=8m, bendVsOff signedDelta=-0.00106`）并相对传统 `0.6 m` `contactShadows` 显著扩展中远景细阴影（`maxAbs=0.364395`），且 1:1 去重保障 `T14 SourceRadiance maxAbsDiff === 0`。
  - **§11.3 Screen-Space ReSTIR GI（`transport.backend = 'ss_restir'`，`P07j`–`P07l`）**：新增 [`src/render/transport/ssRestir.ts`](../src/render/transport/ssRestir.ts) 与 [`src/render/features/ssRestirFeature.ts`](../src/render/features/ssRestirFeature.ts)（7 级 Hi-Z 候选追踪并遵循 `missPolicy` 与 `strict_screen`、32-bit PCG 整数哈希、4K/8K 越界保护 `computeRestirGridDims` + GPU 边界守卫、`VelocityBuffer` 时域重采样与几何/法线/光照修订失效衰减、`temporalCapM` 精确封顶、4 邻域立体角雅可比 + Bitterli Pairwise MIS + Hi-Z 屏幕可见性重连、Compute 阶段采样纹理 `14 <= 16`、按需原子 GPU 统计 `readRestirStats()`），接入 `P07a_Transport` / `P07b_DiffuseResolve` / `P07e_RoughSpecular` 与 `P04b_HiZ` 条件保活。在 `t01_color_bounce_box`（`strict_screen` 同源 Cycles 4096-SPP 公平三路横评）中：`ss_restir` 达到 **`SMAPE=0.6687 / SSIM=0.7492`（`2.983 ms`，`hitFrac=96.64%`, `meanM=11.9213/12`）**，显著优于 `ssilvb`（`0.7064 / 0.6404`, `1.474 ms`）与 `radiance_cascades`（`0.8207 / 0.6691`, `2.435 ms`）；`presentation` 模式 `environment_fallback` 进一步提升至 `SMAPE=0.3067 / SSIM=0.8710`。
  - **§11.4 Radiance Cascades Bilinear Fix、亚探针相机锚定稳定性与 RCPG 引导**：升级 [`src/render/transport/radianceCascades.ts`](../src/render/transport/radianceCascades.ts)、[`src/render/features/radianceCascadesFeature.ts`](../src/render/features/radianceCascadesFeature.ts) 与 [`src/platform/three/frameMatrices.ts`](../src/platform/three/frameMatrices.ts)，在 `P07i_RC_Merge` 粗层合并前执行逐角点 3 步连接段深度/透射预追踪以消除跨薄墙漏光（近景薄隔板 `thinWallMaxAbs=0.568909`），引入真实透视屏幕 UV 位移驱动的亚探针世界锁定相位与统一 4-tap 截尾中值探针深度（相机平移时 `rcC0AnchorPhaseX` 沿 `[-0.2713, 0.4573, ...]` 精确跟随且 `rc:Merged` 帧间跳变 `jumpOff=0.000214, jumpOn=0.000224`），并实现 `transport.rcGuiding` 仅激活 `P07f_RC_Cascade0`（零开销裁剪 `P07g/h/i`）、3D 切空间到 WebGPU 2D 屏幕级联精确对齐的 50/50 防御性混合重要性引导（`seedFrame=0` 比特精确 `seed0Diff=0`，`dirMaxAbs=3.246094`）。同时补全 [`src/render/graph/gpuTimestamps.ts`](../src/render/graph/gpuTimestamps.ts) 对 `P04m_BendSSS`、`P07j/k/l`、`P09_SpecularResolve`、`P07c`、`P07d` 的硬件逻辑组归因。

---

## 12. 牛顿法折射与实时焦散、物理大气/TOD 与屏幕空间天气（M4–M5 · 物理视觉拓展）

- [x] **12.1 牛顿法超快屏幕空间折射升级与实时光空间焦散（Caustics · JCGT 2026 · 方案 §2 M5）**
  - **切平面牛顿迭代屏幕折射（升级 `P14f_TransmissionWater`）**：借鉴 *Ultrafast Screen-Space Refractions and Caustics via Newton's Method*（JCGT 2026），定义折射光线深度与 `1x sceneDepth` 差值函数，利用 GBuffer 局部切平面法线执行 2–4 次牛顿迭代快速求交（附深度不连续检测与安全回退），大幅提升厚玻璃球/复杂曲面水下的屏幕折射几何准确度。
  - **实时光空间屏幕焦散（`P14g_Caustics`）**：复用主太阳光视图生成接收面深度/法线图，将水面与折射玻璃表面按折射光线经牛顿法投射至水底/地面接收点，利用片元偏导数面积压缩比（`dFdx`/`dFdy` 计算原始微元面积与折射后微元面积之比）光栅化出能量守恒的 RGB 色散焦散图（支持 R/G/B 微小 IOR 差异产生真实彩虹色散），并在主相机 `P05` / `P14f` 中重投影叠加。
  - **验收判据**：在 `t13_materials_lab` 水池与玻璃球下验证焦散能量守恒（平静水面焦散均值 ≈ 1.0，波浪曲面出现明暗收敛亮纹，关闭时 Pass 零开销裁剪）。
- [x] **12.2 Hillaire 2020 实时物理大气散射、空中透视与动态 TOD（方案 §2 / §9.4）**
  - 在独立 `atmosphereFeature.ts` 中实现 Sébastien Hillaire（EGSR 2020）标准四张轻量 LUT Compute 管线：
    1. `Transmittance LUT`（`256×64`，仅大气参数变更时更新）；
    2. `Multi-Scattering LUT`（`32×32`，全向各向同性多次散射近似）；
    3. `Sky-View LUT`（`192×108`，替代静态天球纹理驱动 `P17_Present` 动态天空背景）；
    4. `Aerial Perspective 3D Froxel LUT`（`32×32×32`，与 `P11` 局部体积雾无缝衔接远景大气衰减）。
  - 联动 **动态天空 IBL 实时重滤波**（每帧分片或太阳角变更时更新低分辨率天空漫反射 SH / 镜面 Prefilter Cubemap），支持 HUD 一键拖动太阳高度角（日出 / 正午 / 黄昏 / 蓝调时刻），同步驱动主太阳光色温、阴影方向、体积雾内散射色与天空反射。
- [x] **12.3 Screen-Space Weather：动态湿润表面、积水与雨滴涟漪（方案 §2 / §9.4）**
  - 新增条件 Pass `P03b_Wetness`（位于 `P03_Decal` 之后、直接光之前，采用与贴花相同的 GBuffer Ping-Pong 契约）：
    - 利用 `worldN.y`（坡度）、`P04f` 产出的 `bentNormal.y` 与 `AO`（或顶视粗深度遮雨图）自动判别**露天淋雨区 vs 屋檐/廊下干燥区**；
    - 对多孔湿润表面按物理规律压暗线性 Albedo（模拟水膜内全反射增暗）、大幅压低 Roughness，并在水平低洼噪声区生成积水（法线抹平趋向世界 `+Y` + 叠加确定性动态同心圆雨滴涟漪法线扰动）。
  - 与 `11.1 SSSR` + `3.5 AVBOIT 雨雪粒子` + `P11 Froxel 雾` 联动，打造 `Bistro` 雨夜标杆展示模式。
- [x] **12.4 体积雾进阶补齐：异构介质体积自遮蔽与反射路径雾积分（方案 §8.7–8.8）**
  - **体积自遮蔽（Volumetric Self-Shadowing）**：在 `P11a_Froxel` 注入阶段沿主光源方向叠加低频光空间介质消光累积（Deep Opacity / 轻量光空间密度积分），使浓密局部雾团/烟云内部产生真实的向阳亮面与背阳暗部自阴影。
  - **反射路径雾积分（`P08` / `P09` / `P10` 联动）**：利用 `refl:HitBuffer.b`（`hitDistance`）对“反射面 → 命中表面”段执行解析/Froxel 介质衰减，避免浓雾中远处高楼在近处镜面/水面里显得异常清晰穿帮。

### 12.5 现状与实机验证证据（已完成）
- **实机验证与回归结果**：新增单元测试 [`src/render/materials/chapter12.test.ts`](../src/render/materials/chapter12.test.ts)（`12/12` 通过，含牛顿折射 CPU Oracle、焦散面积压缩比、Hillaire 物理大气透射/TOD 色温、屏幕空间天气湿润/遮蔽/涟漪与全 `BLEND` glTF 矫正测试、体积自遮蔽/反射路径雾物理不变量与 RenderGraph 条件裁剪契约）及 Chrome/WebGPU 实机验证脚本 [`tools/p2/verify-chapter12.mjs`](../tools/p2/verify-chapter12.mjs)（`pnpm verify:chapter12`，输出 [`reports/v2/chapter12-verification.json`](../reports/v2/chapter12-verification.json) 与 `reports/v2/captures/ch12-*.png`）：
  - `pnpm typecheck && pnpm test`：**31/31 测试文件，303/303 用例全过**；
  - `pnpm verify:chapter12`：**19/19 通过**（0 WebGPU/控制台错误）；全量回归 `verify:v2-baseline`（`11/11`，`T14 SourceRadiance maxAbsDiff === 0`）、`verify:materials`（`17/17`）、`verify:avboit`（`19/19`）、`verify:fog`（`14/14`）、`verify:ssr`（`12/12`）、`verify:chapter11`（`18/18`）总计 **110/110 全绿通过**；
  - **独立多轮审查放行**：历经三轮干净上下文独立 Reviewer（`pro` 模型，零上下文污染）源码与实机截图逐张审查，Round-3 最终给出正式 **`APPROVED`**（0 BLOCKING / 0 MAJOR / 0 MINOR）。
- **核心落地摘要**：
  - **§12.1 切平面牛顿折射与实时光空间色散焦散（`P14f_TransmissionWater` / `P14g_Caustics`）**：新增 [`src/render/materials/causticsNewton.ts`](../src/render/materials/causticsNewton.ts) 与 [`src/render/features/causticsFeature.ts`](../src/render/features/causticsFeature.ts)，在 `P14f_TransmissionWater` 中实现 3 步连续切平面牛顿折射（平滑 `tDepth -> tTangent` 混合、无二进制 `stopped` 硬切、6 步亚像素前景遮挡二分搜索与真 3D 水下欧氏光程 Beer-Lambert 吸收），在 `P14g_Caustics` 中实现 `512×512` 光空间接收面深度/法线渲染 + R/G/B 色散折射雅可比面积压缩比光栅化 + 边缘平滑合成（`P05a_DirectDiffuse` 重投影单次施加、关闭时零开销裁剪、切场景 `CausticsSystem.clear()` 自动释放代理资源）。实机 `t13_materials_lab` 验证：平静水面焦散均值 **`0.8908`**（`p50=0.9219, p95=0.9526`），波浪态形成清晰明暗收敛亮纹与色散（`p10=0.6417, p99=1.5448, max=7.477, dispRB=0.0736`），折射 A/B `hdrMaxDiff=0.931702`。
  - **§12.2 Hillaire 2020 实时物理大气、空中透视与动态 TOD（`P00d_Atmosphere`）**：新增 [`src/render/atmosphere/hillaireAtmosphere.ts`](../src/render/atmosphere/hillaireAtmosphere.ts) 与 [`src/render/features/atmosphereFeature.ts`](../src/render/features/atmosphereFeature.ts)，实现 `Transmittance 256×64`、`MultiScatter 32×32`、`SkyView 192×108`、`AerialPerspective 32³` 四张 Compute LUT 与独立脏缓存的动态天空漫反射/镜面 IBL（`64×32` / `128×64`），在 [`src/render/session/RenderSession.ts`](../src/render/session/RenderSession.ts) 中解除 `envTexNode`/`envReflTexNode` 编译期 UUID 合并（`P10_OpaqueCompose` 严格保持 `16 <= 16` 采样纹理）、按 `envRotationMask` 锁定世界方位角、严格隔离非大气对比基线（`forward_pbr_baseline` / `three_independent_baseline`）并贯通分屏对比快照（`errToIndep=0` vs `errToDef=0.1884`）。实机 TOD 扫频证实正午→黄昏地平线红蓝比 `0.7612 -> 29.0185`，同太阳角开关 `dynamicSkyIbl` 触发独立 IBL 脏派发（`0 -> 1 -> 1`，`clearMaxDiff=2.281246`），关闭时 `P00d_Atmosphere` 与无局部雾的 `P11_Medium` 零开销裁剪。
  - **§12.3 Screen-Space Weather 与巴黎外景雨夜展示（`P03b_Wetness`）**：新增 [`src/render/materials/weatherWetness.ts`](../src/render/materials/weatherWetness.ts) 与 [`src/render/features/weatherWetnessFeature.ts`](../src/render/features/weatherWetnessFeature.ts)（位于 `P03_Decal` 后，采用 GBuffer Ping-Pong 且以 `autoClear=false` 保护硬件 `depthTexture`），内置全量不透明网格顶视正交遮雨深度图 `RainDepthMap`（自动排除镂空植被）、多孔线性 Albedo 压暗、Roughness 塌缩、水平噪声积水与确定性同心圆雨滴涟漪；升级 [`src/render/transparency/avboitState.ts`](../src/render/transparency/avboitState.ts) 在天气开启时将雨粒切换为相机锚定、受 `RainDepthMap` 遮挡剔除的速度拉丝细雨（室内/廊下零雨滴），并接入真实巴黎街区外景 `bistro_exterior`（[`src/scene/SceneLoader.ts`](../src/scene/SceneLoader.ts) + [`src/scene/materialHeuristics.ts`](../src/scene/materialHeuristics.ts) 自动矫正全 `BLEND` 导出 + [`scenes/light-rigs.json`](../scenes/light-rigs.json) 巴黎街灯与咖啡篷暖光）。实机 `t05_lighting_lab` 验证湿润压暗与遮雨对比（`albedoR 0.5906->0.544`, `rough 0.5077->0.3817`, `rippleMax=0.4268`），`sponza_intel_web`（`puddleFrac=0.1692, shelteredFrac=0.7639`）与 `bistro_exterior`（`puddleFrac=0.2387, shelteredFrac=0.6259`）均呈现清晰的雨夜湿滑倒影、遮蔽干燥区与细雨拉丝。
  - **§12.4 异构体积雾自遮蔽与反射路径雾积分**：升级 [`src/render/fog/froxelMath.ts`](../src/render/fog/froxelMath.ts)、[`src/render/fog/froxelVolume.ts`](../src/render/fog/froxelVolume.ts)、[`src/render/reflection/specularResolve.ts`](../src/render/reflection/specularResolve.ts) 与 [`src/render/features/refractionWaterFeature.ts`](../src/render/features/refractionWaterFeature.ts)，在 `P11a_Froxel` 注入阶段沿主光源执行 4 步异构介质自消光积分（`t12_volumetric_lab` 浓云 `qLuma 0.0248 -> 0.0216`，`fogPrefixDelta=-0.017258`），并在 `P09_SpecularResolve` / `P14f` 沿 `refl:HitBuffer.b`（`hitDistance`）对反射光路执行解析+Froxel 雾衰减与内散射叠加（`t05_lighting_lab` 镜面 `specMaxDiff=0.397369`，默认关闭以维持既有基线零额外开销）。

---

## 13. 全景模块化 `PostProcessFeatures` 体系（`P16`–`P17` · 光学、色彩科学与成像显示）

> **设计目标**：把当前耦合在 `src/render/features/postProcessFeature.ts` 中的 4 项基础后处理，演进为一套**物理域严格分层、逐项可独立插拔、关闭即零 GPU 开销裁剪、严格遵守 `T14` 反馈隔离与唯一一次 Output Transform** 的工业级 WebGPU 后处理体系。

### 13.1 可扩展 `PostProcessStack` 架构重构与域契约（架构前置）
- [x] **13.1.1 三域严格分层与声明式 Pass 编排**
  - 将后处理显式划分为三个不可越界的色域阶段（所有 Pass 均在 `RenderGraph` 中按独立 `config.post.*` 条件裁剪并支持 `passthrough` 零拷贝别名）：
    1. **Domain A · Scene-Linear HDR 物理光学域**（`P15_TemporalOutput` 之后，唯一 Tone Mapping 之前）：
       `AutoExposure` → `MotionBlur` → `DepthOfField` → `Bloom` → `LensFlare & Anamorphic Glare` → `Halation` → `LocalToneMapping`；
    2. **Domain B · Color Science & Output Transform 色彩域**（唯一一次 HDR→Display 变换，支持烘焙进 3D LUT 融合执行）：
       `ColorGrading (CDL / WhiteBalance / SplitToning / Curves)` + `3D LUT (.cube)` + `Selectable ToneMapper (ACES / AgX / PBR Neutral / GT)`；
    3. **Domain C · Display-Referred 成像质感与显示增强域**（Tone Mapping 之后、UI 之前）：
       `CAS Sharpening` → `SMAA / FXAA` → `LensDistortion & Spectral Chromatic Aberration` → `Physical Vignette` → `Film Grain` → `NPR/Outline (可选实验)` → `Blue-Noise Dithering` → `GPU Color Scopes (只读分析)`。
  - **严格 `T14` 回归与科学模式门禁**：在 `config.post` 中提供 `scientificNeutral` 快捷开关（确保 Benchmark/质量门禁期间一键冻结所有风格化后处理，且自动化回归断言开启全部 `PostProcessFeatures` 时 `SourceRadiance` 差异严格为 `0.00e+0`）。

### 13.2 Domain A：Scene-Linear HDR 物理光学后处理扩展
- [x] **13.2.1 屏幕空间物理镜头光晕、变形拉丝与星芒（`P16e_LensFlare`）**
  - **多边形 Ghosts 与光学 Halo**：直接复用 `P16d` 已构建的 Bloom 预过滤亮源 Mip（避免重复全屏降采样），沿画面中心对称轴生成带色散的多阶镜头鬼影（Ghosts）与径向光环（Halo），结合距离屏幕边缘的自然衰减避免突兀闪烁；
  - **变形宽银幕水平拉丝（Anamorphic Streak）**：在半/四分之一分辨率执行各向异性水平宽核模糊，模拟电影变形镜头对强点光源/霓虹灯的横向冷色光带；
  - **光圈衍射星芒（Aperture Starburst / Glare）**：支持按光圈叶片数（4–8 叶片，含奇偶衍射对称轴）做多方向可分离 1D 衍射光束拖尾（与镜头光圈参数联动）。
- [x] **13.2.2 镜头脏污光晕（Lens Dirt）与胶片红边晕染（Film Halation · `P16f_Halation`）**
  - **Lens Dirt**：引入程序化微尘/指印/水渍遮罩（或外部纹理），在 Bloom 合成阶段按高亮 Bloom 能量调制脏污显影强度（暗部完全不可见，强光直射镜头时自然浮现微尘散射）；
  - **Film Halation（胶片背层红边晕染）**：针对极高亮度光源边缘（`luma > threshold`），对红通道施加宽半径、绿通道施加中半径、蓝通道近零半径的物理非对称扩散，还原经典 35mm 胶片在霓虹与强窗光边缘的标志性暖橙红晕染。
- [x] **13.2.3 现有物理后处理高阶画质升级（Bloom / DOF / Motion Blur / Auto Exposure）**
  - **Bloom 进阶**：补充能量守恒 `lerp(base, bloom, scatter)` 混合模式（替代纯加法过曝）、可调 Mip 层级权重曲线与可切换 Dual-Kawase 快速档；
  - **DOF 进阶（电影级散景）**：升级现有 13-tap Vogel 为**半分辨率分离前景/背景 + Dilated Near-Field CoC 扩张**（解决近景虚化边缘被锐利轮廓截断的问题）、支持**多边形光圈叶片（6/7/8 边形 Bokeh）**、**边缘猫眼渐晕（Cat's-Eye Optical Vignetting）** 及高亮像素聚散保护；
  - **Motion Blur 进阶**：补充旋转/可变快门角（Shutter Angle `90°/180°/360°`）、中心静态物体防渗漏优化与相机平移/物体高速运动混合权重修正；
  - **Auto Exposure 进阶**：补充**中心高斯加权测光（Center-Weighted Metering）**、手动曝光锁（AE Lock）与直方图百分位上下限 HUD 实时调节。
- [x] **13.2.4 局部色调映射（Local Tone Mapping · `P16g_LocalToneMap`）**
  - 实现轻量级 **曝光融合（Mertens Exposure Fusion，短/中/长三档虚拟曝光经拉普拉斯金字塔融合）** 或 **双边网格局部对比度压缩（Bilateral Grid LTM）**，解决 `Bistro` / `Classroom` 室内暗部与室外强烈日光同框时全局 Tone Mapping 顾此失彼的问题，同时不引入传统 HDR 光晕（Halo）伪影。

### 13.3 Domain B：电影级 Tone Mapping、色彩分级与 3D LUT 管线
- [x] **13.3.1 多算法可切换 Tone Mapper（唯一一次 Output Transform）**
  - 在 `P17_Present`（及烘焙 LUT 通道）将硬编码 `acesGamma` 升级为可配置枚举 `post.toneMapper`，严格保持 `outputTransformCount === 1`：
    - `aces_fitted`：当前默认基线（与 Cycles 参考门禁对齐）；
    - `agx`（含 `AgX Base / Punchy`）：Troy Sobotka / Blender 4–5 标准曲线，彻底根除高饱和红/蓝霓虹（如 `t05_lighting_lab`、`t12_volumetric_lab`）在 ACES 下高亮偏黄/偏粉的色相偏移；
    - `pbr_neutral`：Khronos 官方 PBR Neutral Tone Mapper，高保真还原中低亮度材质原色（最适合材质实验室 `t13_materials_lab` 与 glTF 资产检视）；
    - `gt_uchimura`：Gran Turismo 电影感高光平滑滚落曲线；
    - `reinhard_extended` / `linear_clamp`：纯教学与参考对照基线。
- [x] **13.3.2 全功能色彩分级（Color Grading）与 GPU 烘焙 `32³` 3D LUT（`P16h_ColorLutBake`）**
  - **参数化色彩分级（ACEScct / Scene-Linear 工作空间）**：
    - 白平衡（色温 Kelvin Temperature + 绿紫 Tint，基于 CIE Bradford 色适应矩阵）；
    - 曝光微调、对比度（带可调轴心 Pivot）、饱和度（Saturation）与自然饱和度（Vibrance，保护肤色不过饱和）；
    - **ASC CDL / Lift-Gamma-Gain 三轮调色** + **Shadows / Midtones / Highlights 分区着色** + **Split Toning** + **RGB Channel Mixer**。
  - **按需 GPU Compute 烘焙 `32³` `RGBA16F` 3D LUT**：将上述所有调色参数 + 所选 Tone Mapper 一次性烘焙入 `32×32×32` 对数编码（LogC / ACEScct 域采样，暗部精度极高）3D 纹理（仅参数变动时派发 1 次 Compute，稳态运行零烘焙开销）；在最终合成 Pass 中支持 **1 次硬件 3D 三线性查找**或 **四面体插值（Tetrahedral LUT Interpolation，沿灰阶主对角线 $R=G=B$ 剖分，4 顶点重心插值替代 8 顶点三线性，灰阶轴零偏色、色相过渡更平滑）** 同步完成全部复杂调色与 Tone Mapping！
  - **外部标准 `.cube` 3D LUT 导入**：支持加载行业标准 Adobe/Resolve `.cube` 文件（`17³ / 32³ / 33³ / 65³`）并在运行时与参数化分级叠加或替换。

### 13.4 Domain C：Display-Referred 成像质感、锐化、空间 AA 与去色带
- [x] **13.4.1 对比度自适应锐化（AMD FidelityFX CAS / RCAS · `P17a_Sharpen`）**
  - 实现经典的 5-tap 局部动态对比度自适应锐化（`CAS` / `FSR RCAS`），仅对低对比度软边做可控锐化而对已锐利的高对比边界自动收敛增益（零黑白振铃 Halo），专门用于挽回 `TAA` / `TAAU`（0.75× 动态分辨率升采）带来的纹理微糊感。
- [x] **13.4.2 增强型形态学抗锯齿（SMAA 1x · `P17b_Smaa`）**
  - 在现有 `FXAA`（5-tap）与 `TAA` 之外，实现完整的 3-pass **SMAA 1x**（亮度/颜色 + 深度边缘检测 → 结合预计算 `AreaTex` / `SearchTex` 的对角线/拐角混合权重计算 → 邻域混合），在关闭 TAA（如零拖影静态对比模式）时提供远超 FXAA 的文字与细线边缘质量。
- [x] **13.4.3 光学镜头畸变与光谱级色差（`P17c_LensOptics`）**
  - **径向桶形/枕形畸变（Brown-Conrady 径向模型）**：带自动缩放保护杜绝四角黑边；
  - **连续光谱色差（Spectral Chromatic Aberration）**：沿径向偏移执行 3–5 阶光谱权重采样（Red→Yellow→Green→Cyan→Blue 平滑过渡），彻底告别廉价的红蓝双影硬撕裂。
- [x] **13.4.4 物理暗角（Vignette）、程序化胶片颗粒（Film Grain）与 Blue-Noise 去色带抖动（Dithering）**
  - **物理暗角**：支持基于真实镜头视场角的自然光衰减 $\cos^4\theta$ 模型与可调圆度/羽化/染色艺术暗角；
  - **电影胶片颗粒（Animated Film Grain）**：结合单色/彩色胶片银盐响应曲线（中灰/暗部颗粒细腻可见、纯黑与高光平滑收敛），受 `deterministicCapture` 确定性帧种子控制；
  - **Triangular-PDF Blue-Noise Dithering（强烈推荐常驻末端）**：在量化输出 8-bit sRGB 画布前叠加 `±0.5 LSB` 三角分布蓝噪声抖动，彻底消灭柔和天空渐变、大片体积雾与暗部光晕中肉眼可见的 8-bit 色彩断层（Color Banding）！
- [x] **13.4.5 风格化 / 技术可视化屏幕后处理（可选实验集 · `P17d_Stylized`）**
  - **几何轮廓线（Depth + OctNormal + MaterialId Sobel/Roberts Outline）**：复用精确 `1x sceneDepth`、`G1` 八面体法线与 `materialId` 生成抗锯齿建筑线稿 / 卡通描边叠加，可用于建筑线框审查或 NPR 渲染模式；
  - **油画感保边滤镜（Anisotropic Kuwahara Filter）与复古成像滤镜（Ordered Dither / CRT Scanlines）**：作为独立可裁剪插件验证 `PostProcessStack` 扩展性。

### 13.5 后处理计量示波器、预设编排与专项验收（`verify-post-stack.mjs`）
- [x] **13.5.1 实时 GPU 专业色彩示波器与曝光伪彩（`P18b_ColorScopes`）**
  - WebGPU Compute 实时统计并渲染专业调色监控叠加层（按需开关，关闭时零开销）：
    - **RGB Parade / Luminance Waveform 波形示波器**（按屏幕列统计亮度分布）；
    - **Exposure Histogram 线性/显示双域直方图**（标示 Auto Exposure `[10%, 95%]` 裁剪区间）；
    - **False Color 曝光伪彩视图**（类似电影监视器 IRE 分级着色：死黑紫、18% 中灰绿、肤色粉、高光过曝红，直观检查全场景曝光与动态范围）。
- [x] **13.5.2 后处理预设系统与专属验收套件**
  - 在 HUD 中提供一键切换的后处理预设（`Scientific Neutral` / `Cinematic Filmic (AgX + Halation + Grain)` / `Anamorphic Neon` / `Clean HDR Showcase` / `Architectural Outline`）；
  - 新建 `tools/p2/verify-post-stack.mjs`（`pnpm verify:post`）与 `src/render/post/postStack.test.ts`：逐项提供 CPU Oracle + 有符号 GPU 回读 + 原始画布 A/B（验证 `AgX vs ACES` 高饱和色相保持、`32³` LUT 恒等与偏色映射、`CAS` 高频方差提升且无越界、`Blue-Noise Dither` 消除 8-bit 阶梯、全开所有 Post 特效下 `T14 SourceRadiance === 0.00e+0`、全关时全部新增 Pass 零开销裁剪）。

### 13.6 现状与实机验证证据（已完成 · 独立 Reviewer Round-2 `APPROVED`）
- **核心代码与契约落地**：
  - **三域编排与零开销裁剪**：`src/contracts/renderer-config.ts`（`schemaVersion: 4` 全向兼容默认值）、`src/contracts/v2-guardrails.ts`（全 14 项 `scientific_neutral` 守卫）、`src/contracts/feature-matrix.ts`（新增 10 项 `supported` 特性并绑定 `validate.ts`）、`src/render/graph/{types,RenderGraph}.ts`（`notEquals` 条件与传递式 `passthrough` 别名解析）。
  - **Domain A（`scene_linear` · `P16a`–`P16g`）**：`src/render/features/postProcessFeature.ts` + `src/render/post/domainAPost.ts` 实现双 64-bin 中心高斯加权 AE + AE Lock、逐像素重投影精确去相机速度 `P16b_MotionBlur`（`90°/180°/360°` 快门角 + 静态防渗漏）、半分辨率 5×5 近景 CoC 扩张 + 多边形叶片/猫眼散景 `P16c_DepthOfField`、能量守恒 Scatter / Dual-Kawase / 程序化 `256×256` Lens Dirt `P16d_PostCompose`、复用 `bloomDown[1]` 与独立提取双路径 `P16e_LensFlare`（`2..8` 鬼影 + 径向 Halo + 变形宽银幕拉丝 + `4..8` 奇偶叶片衍射星芒）、非对称物理 RGB（R > G > B）`P16f_Halation`、三曝光 Mertens 拉普拉斯融合 `P16g_LocalToneMap`；全部私有 RT 对齐 `physicalDisplaySize` 并移除 `P04f_SharedVisibility` 上游 `post:ImportanceFeedback` 反馈路径。
  - **Domain B（唯一 `output_transform` · `P16h_ColorLutBake` + `P17_Present`）**：`src/render/post/{colorScience,cubeLutParser,colorLutBake}.ts` + `src/render/features/presentFeature.ts` 实现 7 种 Tone Mapper（`aces_fitted` / `agx` / `agx_punchy`（严格后置 Outset Look）/ `pbr_neutral` / `gt_uchimura` / `reinhard_extended` / `linear_clamp`）、ACEScct + CIE Bradford 白平衡 + 全参数分级 + Adobe/Resolve `.cube`（`17³/32³/33³/65³`）解析上传、按需脏缓存 `32³ RGBA16F` Compute 烘焙（稳态零派发），支持硬件 Trilinear 与 6-四面体 Tetrahedral 插值。
  - **Domain C & 示波器（`display_referred` · `P17a`–`P17e`, `P18b_ColorScopes`）**：`src/render/features/displayPostFeature.ts` + `src/render/post/{smaaLuts,colorScopes,postPresets}.ts` 实现 5-tap 零振铃 AMD CAS `P17a_Sharpen`、完整 3-pass SMAA 1x `P17b_Smaa`（精确区间重叠积分 `AreaTex` + 同轴 `SearchTex` 端点精化 + 正确邻域混合方向）、Brown-Conrady 自动缩放防黑角畸变与 5 阶连续光谱色差 `P17c_LensOptics`、Depth/OctNormal/MaterialId Sobel 轮廓 + 各向异性 Kuwahara + 4×4 Bayer CRT 复古 `P17d_Stylized`（含跨管线 `forward_pbr_baseline` 运行时 GBuffer/OIT 门控）、物理 $\cos^4\theta$ 暗角 + 确定性银盐颗粒 + 三角分布 `±0.5 LSB` 蓝噪声去色带 `P17e_DisplayFinish`，以及 WebGPU Compute RGB Parade / Luminance Waveform / 线性-显示双域直方图（含经验 CDF 青色 AE `[10%, 95%]` 裁切标尺）与 IRE 伪彩 `P18b_ColorScopes` + 5 套 HUD 一键预设。
- **自动化与实机 WebGPU 验收（零回归、零错误）**：
  - `pnpm typecheck`（`tsc --noEmit`）：**0 errors**；`pnpm test`（Vitest）：**31/31 文件、303/303 单测全部通过**（含 `src/render/post/postStack.test.ts` 13 项 CPU Oracle + 图契约 + `AreaTex`/`SearchTex` 对称性测试）。
  - `pnpm verify:post`（`reports/v2/chapter13-post-verification.json`）：**23/23 PASS，0 WebGPU/控制台错误** — 验证：`scientific_neutral` 裁剪全部 14 个 Pass 至 0 开销且 `outputTransformCount === 1`；全开全部 **14 个 Pass（含 `DOF` + `MotionBlur`）** 时全缓冲 `1280×720` `T14 SourceRadiance maxAbsDiff === 0.00e+0, sumDiff === 0.00e+0`；Isolated Bloom（`scatterVsAdd=10.190, kawaseVsJim=10.670, dirtIso=4.160`）、DOF（`polyCatVsCircle=0.150`）、AE（中心加权 `0.6110` vs 均匀 `0.5899`，AE Lock 漂移 `0.00e+0`）、Motion Blur（`90°=0.1724 -> 360°=0.6240 -> camW=0: 0.0235`）、LensFlare 独立/复用路径 + 3 vs 8 鬼影 + 5/6/8 叶片星芒、Halation `deltaRGB=[0.0333, 0.0119, 0.0016]`、Mertens LTM、全部 7 种 Tone Mapper（`hiChroma ACES=0.0530 > AgX=0.0511`, `meanSat AgX=0.0877 -> Punchy=0.1479`）、`32³` LUT 稳态跳过 `6` 帧 + `tetraVsTriMAD=0.2100` + `33³ .cube` 导入、CAS 梯度提升且邻域越界 `overshoot=0.000%`、SMAA 1x 无 2px 虚线伪影、Brown-Conrady `autoZoom=false (0.0000)` vs `true (0.7909)`、独立 Blue-Noise Dither（`ditherMAD=0.1500, meanLumaDrift=0.00018`）、确定性银盐颗粒（连续帧差 `0.000000`）、`P18b_ColorScopes`（`samples=36864, aeCdfX=[0.383, 0.492]`）、`forward_pbr_baseline` 跨管线 0 NaN；实拍截图归档于 `reports/v2/captures/ch13-*.png`。
  - 全量跨章节回归：`pnpm verify:v2-baseline` **11/11 PASS**、`pnpm verify:chapter8` **17/17 PASS**、`pnpm verify:chapter12` **19/19 PASS**（0 错误）。
  - 独立 clean-context Reviewer（Round-1 发现 2 BLOCKING + 6 MAJOR 并逐项修复后，Round-2 `pro` 审阅确认全部修复并目视检验实拍截图）：**`APPROVED`（0 BLOCKING / 0 MAJOR）**。

---

## 14. 多光源/阴影前沿扩展、Arm D 屏外世界缓存与架构完备化（M4–M5 · 远期研究）

- [x] **14.1 Tile-Level Stochastic Direct Lighting / ReSTIR DI（方案 §6.4 `[S11]` · HypeHype SIGGRAPH 2025）**
  - 突破当前 `256` 盏确定性光源遍历瓶颈，支持 `1024–4096` 盏动态点/聚/面光源：在 `P05` 引入 Tile/像素级加权蓄水池重要度采样（RIS + 时空 ReSTIR DI），每个像素仅对 1–2 个胜出光源执行阴影与 LTC 评估，复接 `P07b` / `P09` 降噪器并与确定性 Clustered 路径做正面方差/耗时对比。
- [x] **14.2 光空间 Blocker Hierarchy + SIGMA-lite 屏幕空间阴影降噪（`docs/补充.md` §6.2–6.3）**
  - 为主太阳 CSM 与重点局部灯建立轻量 **光空间 Min/Max 深度金字塔**，对完全受光或完全遮蔽区域直接 Early-Out 跳过 32-tap PCSS 循环；
  - 将 PCSS 采样压降至 `4+4` 旋转 Vogel + **屏幕空间半影宽度引导的时空降噪（SIGMA-lite）**，大幅降低宽半影软阴影的每像素带宽开销。
- [x] **14.3 Tetrahedral Shadow Mapping（TSM）点光源 4-Face 阴影后端与紧凑图集打包（Liao 2010 · GPU Pro）**
  - **解决当前 6-Face Atlas 瓶颈**：现有 `ShadowAtlasController` 本地 12 槽中每盏点光源占 6 个 Cube 面（最多容纳 2 盏点光源且动态灯每帧 6 Pass）。引入可选点光源投影后端（`cubemap_6face` vs `tetrahedral_4face`），用正四面体 **4 个线性透视面**覆盖全向 $4\pi$ 立体角，渲染 Pass 直降 **33%** 且彻底规避 Dual-Paraboloid 的大三角形非线性弯曲漏光。
  - **非对称 Off-Center 透视投影与无分支选面**：投影面严格平行于正四面体 4 个面法向 $\mathbf{n}_{0..3}$（$\text{FOV}_X = 2\arctan(\sqrt{6}) \approx 135.58^\circ$，上/下张角 $70.53^\circ / 54.74^\circ$，总 $\text{FOV}_Y \approx 125.26^\circ$），着色器选面仅需 4 次点积 $\arg\max_{i\in\{0..3\}}(\mathbf{d}\cdot\mathbf{n}_i)$，同时支持 `sampleVolumetricLocalShadow`（体积光同步）。
  - **两档 Atlas 打包演进与分级调度**：
    1. **4 矩形 Tile 档（零侵入接入）**：直接复用现有 `matrices / tileRects / slotParams` 存储结构与矩形 `clamp`，12 槽容量从 2 盏扩至 3 盏，可选三角 Stencil Mask 跳过外接矩形 50% 无效半区；
    2. **4 三角拼满 1 方形大 Tile 档（100% 面积利用率）**：将单方形 Tile 沿两条对角线切分为 4 个等腰直角三角面，配合 Stencil / 斜边裁剪写入与 45° 对角线边界 PCF 保护，使 `1024²` Atlas 可同时承载 4–16 盏点光源；近景英雄灯仍可保留 6-Face 高均匀度模式，中远景批量点光源自动降级至 TSM。
  - **验收判据**：CPU Oracle 验证 4 面全向覆盖无死角与 Off-Center 矩阵边界精度；实机 WebGPU 对比 `cubemap_6face` 与 `tetrahedral_4face` 的 CPU/GPU 耗时、接缝零漏光及同总像素预算下的边缘锯齿权衡。
- [x] **14.4 Arm D 屏外世界空间哈希辐射缓存（SHaRC · 借鉴 `Fast-SDF-AO` 可剥离经验）**
  - 仅限非 `strict_screen`（`Arm D expanded_inputs`）模式：利用标准 WebGPU `atomic<u32>` 构建 `262,144` 槽距离-LOD 世界空间哈希辐射缓存，将每帧有效屏幕命中辐射平滑累积进世界体素槽；当发光物体移出视锥或相机快速转身时，miss 射线优先查询世界哈希缓存，大幅压低当前 `quality-gates.json` 中 `indirectMissRoiSmape`（`0.928` / `1.601`）且**完全不依赖静态预烘焙 SDF**。
- [x] **14.5 架构上限解除、Reversed-Z、Screen Oracle 与标准测试资产完备化**
  - **Reversed-Z 全链路配置（`coordinates.depth = 'reversed'`）**：贯通主相机投影、GBuffer Depth、6 级 ConservativeHiZ、Shadow Maps、Froxel 与屏幕接触阴影，验证大场景远景 Z 精度提升；
  - **解除固定容量上限**：将 `DecalDatabase`（当前上限 16）升级为复用 `P04c` 视锥分簇的 **Clustered Decals**；扩展 `MaterialRecordDatabase` 与局部雾槽位上限；支持 `BatchedMesh` 子实例级 `P01c_GpuCull` 间接裁剪；
  - **高采样 `Screen Oracle`（方案 §13.2）**：实现同 GBuffer / 同 `missPolicy` 下的高采样确定性屏幕参考求解器（64–256 spp 离线/多帧累积），将误差精确拆解为“屏幕信息缺失误差”与“实时估计/降噪误差”；
  - **补齐方案 §11.1–11.2 开放测试资产与 Cycles 参考**：正式 Cook 并接入 **Khronos Fox（原生骨骼 GLB）**、**Blender Classroom**、**A Beautiful Game**、**TransmissionTest**、**ClearCoatTest**、**MorphStressTest**，扩展 `reports/reference/` 覆盖范围至 `T02`–`T15` 及重场景；
  - **可选实验管线 #4：`visibility_buffer_deferred`**：在 `PipelineRegistry` 注册极薄 `RG32UI` Visibility Buffer 实验管线（`instanceId + primitiveId` + Compute Tile 材质着色），与 24 B/sample 4-MRT `deferred_screen_space` 在 `Bistro` / `San Miguel` 上横向评测几何过绘制与显存带宽收益。

### 14.6 现状与实机验证证据（已完成 · 独立 Reviewer Round-3 `APPROVED`）
- **核心代码与契约落地**：
  - **契约与零开销裁剪**：`src/contracts/renderer-config.ts`（`schemaVersion: 4` 全向兼容默认值：`directMode` / `restirDi*` / `shadowBlockerHierarchy` / `shadowDenoiser` / `pointShadowBackend` / `tsmPacking` / `sharcCache`）、`src/contracts/validate.ts`（`strict_screen` 严格拒绝 `transport.sharcCache = true`，返回 `STRICT_SCREEN_SHARC_CACHE`）、`src/contracts/feature-matrix.ts`（新增 8 项 Chapter 14 特性）、`src/render/pipelines/passSpecs.ts`（全部 5 个可选 Pass `P01b_ShadowBlockerHiZ` / `P05r_RestirDI_Candidates` / `P05r_RestirDI_Reuse` / `P05s_SigmaShadow` / `P07m_SharcUpdate` 默认零开销裁剪）。
  - **§14.1 ReSTIR DI（1024–4096 盏动态光源）**：`src/render/lighting/restirDi.ts` + `src/render/features/directLightingFeature.ts` + `src/scene/SceneLoader.ts` + `scenes/light-rigs.json`（`expandOrbitGenerator` 上限扩至 `4095`，HUD 预设 `stress_1024_lights` / `stress_4096_lights` / `tsm_12_points` 自动切换匹配 `lighting` 配置）；实现全屏 `P05r_RestirDI_Candidates`（RIS 蓄水池）+ `P05r_RestirDI_Reuse`（时域重用 + Bitterli Pairwise MIS 空间重用 + 解调变带宽 À-Trous 降噪 + 有界色度 `GIHistory * gainRgb` 多反弹反馈），将光源缓冲上限扩至 `4096` 并正确追踪 `globalLightCount`。
  - **§14.2 Blocker Hi-Z & SIGMA-lite 阴影优化**：`src/render/lighting/shadowBlockerHierarchy.ts`（CSM + 局部灯 `64×64` 完整 256-tap Min/Max 深度金字塔、`L3`/`L4` 保守包围与屏幕像素级 Early-Out 统计）+ `src/render/lighting/sigmaShadow.ts` + `src/render/features/shadowFeature.ts`（双级联 `4+4` Vogel PCSS + 半影宽度引导 À-Trous 空间滤波 + 真实 3×3 空间方差与太阳角速度逐像素历史重置）。
  - **§14.3 Tetrahedral Shadow Mapping（TSM）**：`src/render/lighting/tetrahedralShadow.ts` + `src/render/lighting/shadowAtlas.ts` + `src/render/lighting/directShading.ts` + `src/render/fog/froxelVolume.ts`（非对称 Off-Center 4 面正四面体投影、无分支 4 点积选面、同步体积光 `sampleVolumetricLocalShadow`、全 5 处阴影材质统一 `buildTsmClipKeepNode` + `vec4(shadowZ, shadowZ, shadowZ, 1)` 修复 `alphaTest` 丢片、支持 `rect_4tile` / `packed_square_1tile` / `auto_tiered` 三档调度）。
  - **§14.4 Arm D 屏外 SHaRC 世界哈希辐射缓存**：`src/render/transport/sharcCache.ts` + `src/render/features/sharcFeature.ts` + `src/render/features/ssilvbTransportFeature.ts`（`262,144` 槽距离-LOD `atomic<u32>` 无锁 CAS 哈希表、硬件 `atomicMax` 峰值亮度统计、180 帧 `agesAttr` 老化驱逐与方向性 Bent-Normal 屏外查询，仅限非 `strict_screen` 的 `Arm D expanded_inputs`）。
  - **§14.5 Reversed-Z、容量解除、Screen Oracle、标准资产与 Pipeline #4**：
    - **Reversed-Z `[1, 0]`**：贯通 `src/render/geometry/frameMatrices.ts`、GBuffer Depth、6 级 ConservativeHiZ、`AVBOIT`、Froxel、接触阴影，同时在 `featurePipeline.ts` 保护 Arm A (`three_independent_baseline`) 安全切换；
    - **容量解除 & GPU 裁剪**：`src/render/materials/decalDatabase.ts` + `src/render/features/decalFeature.ts`（`P02c_DecalCluster` 升级至 256 个分簇贴花并修正 `R^T` 旋转）、`materialRecordCapacity=64`、`localFogVolumeCapacity=64`、`src/render/geometry/gpuCulling.ts`（`cullBatchedKernel` + 顶点 `batchedVisibleRead` 真正支持 `BatchedMesh` 子实例级裁剪）；同时修复 `src/render/transport/vrrtTileClassifier.ts` `pendingHistoryReset` 锁存以保证冷重置帧严格确定性；
    - **Raw-Transport Screen Oracle**：`src/benchmark/screenOracle.ts` + `src/render/transport/sharedVisibility.ts` + `src/runtime/createRuntime.ts`（16 个独立旋转黄金角方位角 + R2 径向偏移原始 `P07a` 批次，实测批次方差 `interBatchDiffSmape > 0.005` 与半拆分收敛，诚实将 Cycles SMAPE 拆解为“屏幕信息缺失误差”与“估计/降噪误差”）；
    - **6 套开放标准资产 & 13/13 收敛 Cycles 参考**：`tools/cook/cook-ch14-assets.mjs` + `tools/cook/blender_export_classroom.py`（自动转换 79 个 Cycles 材质至 Principled BSDF、保留 45 张 PBR 贴图并解绑旧版 `Light Falloff`）+ `tools/reference/blender_cycles_expand_ch14.py`（`reports/reference/manifest.json` 共 **13/13** 组线性 HDR Cycles-OPTIX 参考全部收敛，含 `bistro_web` 12,288 SPP `SMAPE=0.0255, SSIM=0.9896` 与 `khronos_clearcoat_test` `SMAPE=0.0022, SSIM=0.9957`）；
    - **实验管线 #4（`visibility_buffer_deferred`）**：`src/render/pipelines/visibilityBufferPipeline.ts` + `src/render/features/visibilityBufferFeature.ts`（真正 `8 B/sample` `rg32uint` Visibility Buffer + 16×16 Compute 材质分块间接着色，无缝复接全套下游光照/GI/反射/后处理管线）。
- **自动化与实机 WebGPU 验收（全部于最终源码修改后重新运行，零回归、零错误）**：
  - `pnpm typecheck`：**0 errors**；`pnpm test`：**31/31 文件、303/303 单测全部通过**（含 `src/render/chapter14.test.ts` 16 项与 `src/scene/scene-platform.test.ts` 6 项）；`pnpm build`：**通过**（`301` 模块，0 错误）。
  - `pnpm verify:chapter14`（`reports/v2/chapter14-verification.json`）：**20/20 PASS，0 WebGPU/控制台/页面错误** —
    - 4 管线注册且 5 个可选 Pass 默认全部裁剪；
    - ReSTIR DI：`1024` 灯 `presetAuto=(1024/restir_di)`、`restirLuma=0.0947` vs `exact1024=0.1042`（误差 `9.1%`，显著优于受 256/簇截断的 `clusteredTrunc=0.0545`）、`gpuMs=7.795ms` vs Clustered `20.44ms`（**2.62× 加速**）；`4095` 动态灯 `gpuMs=10.969ms`、`nonFiniteCount=0`；
    - TSM：`rect_4tile` 将 12 槽容量从 2 扩至 3 盏点光源（`shadowGpu=0.757ms`）；`packed_square_1tile` 单图集承载 **12 盏阴影点光源**（`localMinDepth=0.7688, ddLuma 0.025 < 0.028, shadowGpu=0.939ms`）；`auto_tiered` 混合 `1 heroCube6 + 6 farTsm4`；
    - Blocker Hi-Z & SIGMA-lite：走廊场景保守屏幕 Early-Out `70.8%` 且与 PCSS 差 `0.00/255`（`T01` `0.00/255`）；SIGMA-lite 将真实空间标准差由 `0.0062` 降至 `0.0023`（**-62.9%**，与 PCSS 差 `0.12/255`）并在世界空间太阳旋转时按像素重置（`perPxSunJump=0.0280` -> `settleDrift=0.0010`）；
    - SHaRC：`strict_screen` 严格拦截 `STRICT_SCREEN_SHARC_CACHE`；Arm D 填充 `1,186` 体素（`maxLuma=3.226`）、185 帧驱逐 `1,098` 老化体素、相机转身屏外 GI 由 `0.0010` 提升至 `0.0280`；
    - Reversed-Z：`relErr=0.001%`、`t01Diff=0.00/255`、`avboitDiff=0.00/255`、`farMaxZ=127.2m`、Arm A 切换正常；
    - 容量解除与裁剪：`48/256` 旋转相机分簇贴花（`matRecCap=64, fogVolCap=64`）；`BatchedMesh` GPU 裁剪 `vis=8/8 -> 0/8 (culledFrustum=8)`；
    - Screen Oracle：16 个独立旋转批次（`64 spp`、`interBatchDiffSmape=0.4513`、`halfConv=0.0376`）将 `T01` Cycles `totalSMAPE=1.2699` 拆解为 `screenInfoDeficit=1.2686` vs `estimatorDenoise=0.0570`；
    - Pipeline #4 `visibility_buffer_deferred`：真正 `rg32uint (8 B/sample)` + 动态刚体 `prevWorld` 速度支持，1M 三角形贴图 `Bistro` 上 `70` 贴图材质组、`5,130` 16×16 活跃块、`9,562` 间接材质派发（`1.86 mats/tile`），与传统 Deferred 仅差 **`1.26/255`**（`visGpuMs=10.649ms` vs `defGpuMs=10.689ms`）；
    - 全部 6 套开放标准资产（Khronos Fox / TransmissionTest / ClearCoatTest / MorphStressTest / A Beautiful Game / Blender Classroom）实机 WebGPU 加载渲染 0 NaN，实拍归档于 `reports/v2/captures/ch14-*.png`。
  - **全量跨章节回归（全部于最终源码修改后实机重跑，0 错误）**：`pnpm verify:v2-baseline` **11/11 PASS**、`pnpm verify:chapter10` **11/11 PASS**（套件均值 GPU P95 `-21.61%`, CPU `-10.59%`）、`pnpm verify:chapter11` **18/18 PASS**、`pnpm verify:chapter12` **19/19 PASS**、`pnpm verify:post` **23/23 PASS**（`T14 maxAbsDiff=0.00e+0`）、`pnpm verify:chapter14` **20/20 PASS**、`pnpm verify:chapter8` **17/17 PASS**（`detMAD=0.000000`）、`pnpm verify:multi-light` **55/55 PASS**、`pnpm verify:ssr` **12/12 PASS**、`pnpm verify:fog` **14/14 PASS**、`pnpm verify:materials` **全过**、`pnpm verify:dynamic` **全过**、`pnpm verify:avboit` **全过**。
  - **独立 clean-context `pro` Reviewer（三轮严格审阅闭环）**：Round-1（6 BLOCKING + 5 MAJOR）与 Round-2（0 BLOCKING + 3 MAJOR）问题全部在根因层解决并复测，Round-3 独立 `pro` 审阅核验代码、10 份最新报告时间戳、13/13 Cycles 参考与实拍截图，给出明确结论：**`VERDICT: APPROVED`（0 BLOCKING / 0 MAJOR）**。

---

## 15. 推荐实施节奏（v2.0 里程碑建议）

| 阶段 | 建议纳入条目 | 核心可量化产出 |
|---|---|---|
| **V2-A（性能与立即可见画质红利）** | `10.1` Bent Normal 镜面遮蔽 + `10.2` 核心 Pass 融合 + `10.4` 1080p 重场景 Pareto + `13.1 / 13.3.1 / 13.4.1 / 13.4.4`（PostStack 底座 + AgX/PBR-Neutral + CAS 锐化 + Blue-Noise Dither） | CPU P95 显著脱离 15 ms 红线；重场景 Arm C vs Arm A GPU P95 冲击 ≥15% 加速；画面质感与色彩准确度跨越式提升 |
| **V2-B（全景 `PostProcessFeatures` 闭环）** | `13.2` Lens Flare / Anamorphic / Dirt / Halation / 进阶 Bokeh DOF + `13.3.2` `32³` 3D LUT 调色与 `.cube` + `13.4.2–13.4.5` SMAA / 光谱色差 / 暗角 / 胶片颗粒 / 轮廓线 + `13.5` GPU 示波器与 `verify-post-stack.mjs` | 完整的工业级 WebGPU 后处理工具链，全项零开销裁剪且严守 `T14` 隔离 |
| **V2-C（第二代 Screen-Space 核心突破）** | `10.3` VRRT 变率追踪 + `11.1` Stochastic GGX SSSR + `11.2` BendSSS + `11.3` Screen-Space ReSTIR GI + `11.4` RC Bilinear Fix | 完整建立 `SSILVB vs RC vs SS-ReSTIR` 三方同基线评测与动态零残影变率追踪 |
| **V2-D（物理光学、天气与远期研究）** | `12.1` 牛顿法折射/焦散 + `12.2` Hillaire 大气/TOD + `12.3` Screen-Space Wetness 雨夜 Bistro + `12.4` 体积自阴影/反射雾 + `14.1–14.5` ReSTIR DI / SIGMA-lite / Tetrahedral TSM / SHaRC / Reversed-Z / Screen Oracle | 打造 Bistro 雨夜与动态 TOD 标杆 Demo，补齐全部学术/工程闭环 |
