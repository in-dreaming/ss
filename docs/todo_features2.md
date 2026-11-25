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
  - **单测**：[`src/render/graph/v2Guardrails.test.ts`](../src/render/graph/v2Guardrails.test.ts)（8/8 通过；全仓库 26/26 文件、239/239 用例通过，`tsc --noEmit` 0 错误）。
  - **实机 WebGPU 验收（`pnpm verify:v2-baseline`）**：**11/11 PASS**，0 WebGPU/控制台错误；三管线（`deferred_screen_space` 36 passes、`forward_pbr_baseline` 16 passes、`three_independent_baseline` 18 passes）全过图校验且 `outputTransformPassIds === ['P17_Present']`；一键 `applyScientificNeutralPost()` 将 `P16a`–`P16d` 全裁剪为 0 开销并直通 `FinalHDR`；实机 1280×720 线性 HDR GPU 回读证实开启 AutoExposure+Bloom 前后 `SourceRadiance` 差分严格为 **`maxAbsDiff = 0, meanAbsDiff = 0`**（满足 `T14`）。

---

## 10. 零成本画质红利、核心 Pass 融合与重场景 Pareto 性能打穿（M2 / M5 · 性能与画质主线）

> **目标**：把统一屏幕空间管线的整帧 CPU 编码耗时从 `15.5 ms` 显著压低，并在 1080p 重场景（`Bistro` / `Sponza` / `San Miguel`）上跑出同画质 **GPU P95 ≥ 15% 加速** 的 Pareto 曲线；同时零/低成本榨干已有 `bentNormal` 与 `P04f` 共享表示。

- [ ] **10.1 Bent Normal 镜面遮蔽（Reflection / Specular Occlusion）与 Jimenez Multi-Bounce AO（M2 · `T01` / `T04`）**
  - **Cone-Cone 镜面遮蔽**：在 `P10_OpaqueCompose` 中正式消费 `P04f_SharedVisibility`（及 `P04h` XeGTAO）已输出的 `bentNormal` 与开放圆锥角 $\theta_{\text{occ}} = \arccos(\text{AO})$，将反射方向与粗糙度映射为镜面圆锥（$\theta_{\text{spec}}(\alpha)$），求两球面圆锥相交面积比例调制环境/探针反射权重，彻底消除凹角、桌底、廊柱缝隙中的天空/探针“漏亮发光”。
  - **Multi-Bounce AO 彩色近似（Jimenez 2016）**：对单次几何标量 AO 施加基于表面线性 Albedo $\boldsymbol{\rho}$ 的三次多项式近似 $\text{AO}_{\text{mb}}(\text{AO}, \boldsymbol{\rho})$，消除白墙与高反射率材质凹角因单次遮挡导致的过暗偏灰，并保持不与已有 GI 传输重复相乘。
  - **验收判据**：CPU Oracle 单测验证圆锥相交边界（全开=1、全闭=0、随粗糙度单调变化）及白炉不增亮；GPU 回读与原始画布 A/B 验证阴角镜面漏光显著压低且开放平面零变暗。
- [ ] **10.2 核心 Pass 融合与全屏带宽瘦身（M5 · 攻克 CPU 15 ms 瓶颈）**
  - **融合 `P05a_DirectDiffuse` + `P05b_DirectSpecular` + `P06_Source` 为单 Pass 3-MRT**：一次 GBuffer 读取、一次 Clustered 光源循环、一次阴影与面光源 LTC 查表同时写出 `DirectDiffuseIrradiance`（#0）、`DirectSpecularRadiance`（#1）与 `SourceRadiance`（#2），直接砍掉 2 个全屏 Pass 及重复的光源/阴影读取带宽（保留逻辑分组计量与独立 Debug 信号输出）。
  - **融合 `P11_Medium` + `P12_FogCompose` 为单 Pass 2-MRT**：单次 3D Froxel 前缀与远距解析续接采样同时产出 `FoggedHDR` 与诊断所需的 `FogPrefix` / `fog:TransmittanceTauS`。
  - **合并深度准备读取**：将 `P04b_HiZ` 与 `P04g`（XeGTAO 深度预处理）的原始 `1x sceneDepth` 线性化读取合并为单次 Compute 入口；在开启 `enabledFeatures` 检测后，探索 `shader-f16` 与 `subgroups` 在 `P04f_SharedVisibility`、`P07b` À-Trous、`P11a_Froxel`、`P14c_OITIntegrate` 中的可选加速路径（基线保持 `f32` 可移植回退）。
  - **验收判据**：融合前后在 `deterministicCapture` 下逐像素误差在 FP16 容差内（`MAD < 0.05`）；4 臂 ABBA 实测 CPU P95 与 GPU P95 显著下降。
- [ ] **10.3 屏幕空间 Tile Classification + VRRT 变率追踪与 Temporal Gradients（M5 · SIGGRAPH 2026 CoD MW4 & 方案 §7.3）**
  - **`8×8` Temporal Gradients 预通道（`P04k_TemporalGradients`）**：每 `8×8` 块选取确定性/轮转探测像素，重投影并复放前帧完全相同的采样射线，比较当前与前帧辐亮度差分输出粗分辨率光照突变梯度图，提前捕捉动态阴影移动、开关灯与材质变化。
  - **GPU 驱动的 Tile 分类与变率调度（`P04l_TileClassify` + `dispatchWorkgroupsIndirect`）**：综合 Temporal Gradient、运动向量差 $\Delta\mathbf{V}$、显露掩码、历史年龄、Roughness 与 `post:ImportanceFeedback`，将屏幕 Tile 划分为：
    - **稳态低率区（<1 spp / 棋盘格降采样）**：长历史已收敛的平坦/模糊区域节省射线；
    - **常规区（1 spp）**：正常追踪；
    - **不稳定超采样区（2–4 spp）**：新显露区域、快速光照变化边缘主动加码采样消除拖影。
  - **帧级恒定预算负载均衡器（Load Balancer）**：在 GPU Compute 侧自适应调节超采样/降采样阈值，保证即便在剧烈转镜或大范围灯光突变时，整帧总射线数与 GPU 耗时保持平稳无尖峰。
  - **验收判据**：在快转/显露与动态开关灯回放中，同射线预算下显露区 SMAPE 与收敛帧数显著优于固定 1 spp；开启 VRRT 后整帧 GPU P95 波动收敛且稳定优于 Arm A。
- [ ] **10.4 重场景 1080p Pareto 基准体系与逐逻辑组 GPU 耗时归因（M5 · `§13`）**
  - **突破 `PER_PASS_GPU_TIMING_UNAVAILABLE`**：调研并封装轻量 WebGPU `timestampWrites` / 逻辑分组计时器（在支持 `timestamp-query` 的设备上报告 `Shadow / GBuffer / Direct / Transport / SSR / Fog+FSSS / AVBOIT / TAA+Post` 8 大逻辑组的真实 GPU P50/P95/P99，不可用时保持诚实 `null`）。
  - **重场景 1080p 四臂 Pareto 评测**：在 `bistro_web`、`sponza_intel_web`、`san_miguel_web` 上执行完整 1920×1080 ABBA Suite，自动导出“同等质量比整帧 GPU/CPU”与“同等 GPU 预算比 SMAPE/SSIM”双 Pareto 报告，正面验证 Arm C 相对 Arm A 的 ≥15% 整帧收益。

---

## 11. 第二代 Screen-Space 核心算法突破（M2 / M5 · `T01`–`T04`）

> **目标**：把当前一阶屏幕空间光照、反射与阴影模块升级到 2024–2026 业界标杆水准，并在统一 `RenderGraph` 与 Cycles 参考图下形成多后端横向对比实验平台。

- [ ] **11.1 Stochastic GGX VNDF Screen-Space Reflections（SSSR）+ 邻域射线复用 + 锥滤波 Mip 链（M2 / M4 · `T04`）**
  - **GGX VNDF 重要性采样（Heitz 2018 / Stachowiak 2015 / AMD SSSR）**：替代 `P08_Specular` 当前的确定性镜面反射向量，按材质粗糙度对可见微表面法线做 Blue-Noise / Halton 驱动的 GGX VNDF 随机采样（带粗糙度偏置截断 `bias` 避免采样到表面以下的无效射线），忠实再现中等粗糙度材质（`roughness = 0.15–0.5`）在掠射角下的**纵向拉长镜面高光**。
  - **`ReflectionSourceHDR` 高斯预过滤 Mip 链（Cone Filtering）**：为 `P07c_ReflectionSource` 构建 5 级可分离高斯 Mip 链，命中时依据 `hitDistance` 与 GGX 瓣张角自动计算采样 LOD，显著压低随机高频闪烁。
  - **BRDF 加权邻域射线复用（Local Ray Reuse）与 `P09` 升级**：在 `P09_SpecularResolve` 引入 `3×3` 邻域射线复用（按当前像素 GGX PDF 与邻居生成 PDF 之比加权，复用邻居命中点大幅提升有效 SPP），并结合命中距离虚拟重投影 + YCoCg 方差裁剪稳定时域。
  - **验收判据**：在 `t05_lighting_lab` 粗糙度梯度台与 `t01_mirror_sphere` 上提供 `deterministic` vs `stochastic_vndf` A/B 开关与分屏对比，验证 `roughness = 0.25–0.45` 掠射拉长反射形态及 Cycles 参考图 SMAPE/SSIM 改善。
- [ ] **11.2 Bend Studio Wave-Based Screen-Space Shadows（BendSSS · M2 · `T02`）**
  - 实现基于 [Bend Studio Screen-Space Shadows](https://www.bendstudio.com/blog/inside-bend-screen-space-shadows/)（Days Gone / SIGGRAPH 2023）的 Compute 光轴对齐 1D 扫描线阴影 Pass（`P04m_BendSSS`）：按主光源屏幕空间投影点划定射线族，每个 Compute Workgroup 沿同一光射线共享加载 1D 深度到 Workgroup Shared Memory，一次扫描计算整条扫描线的精确遮挡与厚度衰减。
  - 与现有短距 8-tap `contactShadows` 形成 A/B 对照，将屏幕精细阴影有效覆盖距离从 `0.6 m` 扩展至中远景（窗格、藤蔓叶片、细栏杆、远处地形微自阴影），并做好屏幕边缘平滑衰减与与 PCSS 半影的无硬边柔和混合。
- [ ] **11.3 Screen-Space ReSTIR GI 作为第三种可插拔 `TransportBackend`（M5 · `transport.backend = 'ss_restir'`）**
  - 实现纯屏幕空间的时空蓄水池重采样间接光照（`P07j`–`P07l`）：
    1. **候选追踪**：每像素沿余弦半球发射 1 条长距 7 级 Hi-Z 屏幕射线（命中 `SourceRadiance` / 表面位置与法线，未命中按 `missPolicy` 处理），构建紧凑 Reservoir 存储 `(hitPos, hitNormal, hitRadiance, weightSum, M, age)`；
    2. **时域重采样**：经精确 `VelocityBuffer` 重投影复用上帧 Reservoir，执行几何/法线/材质兼容性拒绝与动态光照失效衰减；
    3. **空间重采样与可见性重连**：在邻域随机采样 3–5 个邻居 Reservoir，计算目标函数与**立体角雅可比行列式**修正（防止高曲率/近距采样能量爆炸），对胜出样本补做 1 次快速 Hi-Z 屏幕可见性验证（可选结合 Tokuyoshi SIGGRAPH Talks 2024 的 WIS 可见性复用降低阴影边缘方差）。
  - **横向对比价值**：在同一套 GBuffer、`strict_screen` 契约与 Cycles 4096-SPP 参考图下，首次实现 **`ssilvb` vs `radiance_cascades` vs `ss_restir`** 三大主流屏幕空间 GI 路线的公平质量/耗时/收敛对比。
- [ ] **11.4 Screen-Space Radiance Cascades 进阶抗闪烁与 Bilinear Fix（M5 · `P07f`–`P07i` 演进）**
  - 引入 **Bilinear Fix**（在合并粗层前预先在各角点探针插值位置分别追踪对应区间，根除传统合并时跨薄墙与遮挡物边缘的严重漏光）；
  - 改进屏幕探针锚定稳定性（减少相机小幅平移时低层级联探针的周期性闪烁），并探索将粗层 RC 作为方向重要性先验引导随机屏幕射线追踪（借鉴 RCPG, ACM TOG 2026 思想）。

---

## 12. 牛顿法折射与实时焦散、物理大气/TOD 与屏幕空间天气（M4–M5 · 物理视觉拓展）

- [ ] **12.1 牛顿法超快屏幕空间折射升级与实时光空间焦散（Caustics · JCGT 2026 · 方案 §2 M5）**
  - **切平面牛顿迭代屏幕折射（升级 `P14f_TransmissionWater`）**：借鉴 *Ultrafast Screen-Space Refractions and Caustics via Newton's Method*（JCGT 2026），定义折射光线深度与 `1x sceneDepth` 差值函数，利用 GBuffer 局部切平面法线执行 2–4 次牛顿迭代快速求交（附深度不连续检测与安全回退），大幅提升厚玻璃球/复杂曲面水下的屏幕折射几何准确度。
  - **实时光空间屏幕焦散（`P14g_Caustics`）**：复用主太阳光视图生成接收面深度/法线图，将水面与折射玻璃表面按折射光线经牛顿法投射至水底/地面接收点，利用片元偏导数面积压缩比（`dFdx`/`dFdy` 计算原始微元面积与折射后微元面积之比）光栅化出能量守恒的 RGB 色散焦散图（支持 R/G/B 微小 IOR 差异产生真实彩虹色散），并在主相机 `P05` / `P14f` 中重投影叠加。
  - **验收判据**：在 `t13_materials_lab` 水池与玻璃球下验证焦散能量守恒（平静水面焦散均值 ≈ 1.0，波浪曲面出现明暗收敛亮纹，关闭时 Pass 零开销裁剪）。
- [ ] **12.2 Hillaire 2020 实时物理大气散射、空中透视与动态 TOD（方案 §2 / §9.4）**
  - 在独立 `atmosphereFeature.ts` 中实现 Sébastien Hillaire（EGSR 2020）标准四张轻量 LUT Compute 管线：
    1. `Transmittance LUT`（`256×64`，仅大气参数变更时更新）；
    2. `Multi-Scattering LUT`（`32×32`，全向各向同性多次散射近似）；
    3. `Sky-View LUT`（`192×108`，替代静态天球纹理驱动 `P17_Present` 动态天空背景）；
    4. `Aerial Perspective 3D Froxel LUT`（`32×32×32`，与 `P11` 局部体积雾无缝衔接远景大气衰减）。
  - 联动 **动态天空 IBL 实时重滤波**（每帧分片或太阳角变更时更新低分辨率天空漫反射 SH / 镜面 Prefilter Cubemap），支持 HUD 一键拖动太阳高度角（日出 / 正午 / 黄昏 / 蓝调时刻），同步驱动主太阳光色温、阴影方向、体积雾内散射色与天空反射。
- [ ] **12.3 Screen-Space Weather：动态湿润表面、积水与雨滴涟漪（方案 §2 / §9.4）**
  - 新增条件 Pass `P03b_Wetness`（位于 `P03_Decal` 之后、直接光之前，采用与贴花相同的 GBuffer Ping-Pong 契约）：
    - 利用 `worldN.y`（坡度）、`P04f` 产出的 `bentNormal.y` 与 `AO`（或顶视粗深度遮雨图）自动判别**露天淋雨区 vs 屋檐/廊下干燥区**；
    - 对多孔湿润表面按物理规律压暗线性 Albedo（模拟水膜内全反射增暗）、大幅压低 Roughness，并在水平低洼噪声区生成积水（法线抹平趋向世界 `+Y` + 叠加确定性动态同心圆雨滴涟漪法线扰动）。
  - 与 `11.1 SSSR` + `3.5 AVBOIT 雨雪粒子` + `P11 Froxel 雾` 联动，打造 `Bistro` 雨夜标杆展示模式。
- [ ] **12.4 体积雾进阶补齐：异构介质体积自遮蔽与反射路径雾积分（方案 §8.7–8.8）**
  - **体积自遮蔽（Volumetric Self-Shadowing）**：在 `P11a_Froxel` 注入阶段沿主光源方向叠加低频光空间介质消光累积（Deep Opacity / 轻量光空间密度积分），使浓密局部雾团/烟云内部产生真实的向阳亮面与背阳暗部自阴影。
  - **反射路径雾积分（`P08` / `P09` / `P10` 联动）**：利用 `refl:HitBuffer.b`（`hitDistance`）对“反射面 → 命中表面”段执行解析/Froxel 介质衰减，避免浓雾中远处高楼在近处镜面/水面里显得异常清晰穿帮。

---

## 13. 全景模块化 `PostProcessFeatures` 体系（`P16`–`P17` · 光学、色彩科学与成像显示）

> **设计目标**：把当前耦合在 `src/render/features/postProcessFeature.ts` 中的 4 项基础后处理，演进为一套**物理域严格分层、逐项可独立插拔、关闭即零 GPU 开销裁剪、严格遵守 `T14` 反馈隔离与唯一一次 Output Transform** 的工业级 WebGPU 后处理体系。

### 13.1 可扩展 `PostProcessStack` 架构重构与域契约（架构前置）
- [ ] **13.1.1 三域严格分层与声明式 Pass 编排**
  - 将后处理显式划分为三个不可越界的色域阶段（所有 Pass 均在 `RenderGraph` 中按独立 `config.post.*` 条件裁剪并支持 `passthrough` 零拷贝别名）：
    1. **Domain A · Scene-Linear HDR 物理光学域**（`P15_TemporalOutput` 之后，唯一 Tone Mapping 之前）：
       `AutoExposure` → `MotionBlur` → `DepthOfField` → `Bloom` → `LensFlare & Anamorphic Glare` → `Halation` → `LocalToneMapping`；
    2. **Domain B · Color Science & Output Transform 色彩域**（唯一一次 HDR→Display 变换，支持烘焙进 3D LUT 融合执行）：
       `ColorGrading (CDL / WhiteBalance / SplitToning / Curves)` + `3D LUT (.cube)` + `Selectable ToneMapper (ACES / AgX / PBR Neutral / GT)`；
    3. **Domain C · Display-Referred 成像质感与显示增强域**（Tone Mapping 之后、UI 之前）：
       `CAS Sharpening` → `SMAA / FXAA` → `LensDistortion & Spectral Chromatic Aberration` → `Physical Vignette` → `Film Grain` → `NPR/Outline (可选实验)` → `Blue-Noise Dithering` → `GPU Color Scopes (只读分析)`。
  - **严格 `T14` 回归与科学模式门禁**：在 `config.post` 中提供 `scientificNeutral` 快捷开关（确保 Benchmark/质量门禁期间一键冻结所有风格化后处理，且自动化回归断言开启全部 `PostProcessFeatures` 时 `SourceRadiance` 差异严格为 `0.00e+0`）。

### 13.2 Domain A：Scene-Linear HDR 物理光学后处理扩展
- [ ] **13.2.1 屏幕空间物理镜头光晕、变形拉丝与星芒（`P16e_LensFlare`）**
  - **多边形 Ghosts 与光学 Halo**：直接复用 `P16d` 已构建的 Bloom 预过滤亮源 Mip（避免重复全屏降采样），沿画面中心对称轴生成带色散的多阶镜头鬼影（Ghosts）与径向光环（Halo），结合距离屏幕边缘的自然衰减避免突兀闪烁；
  - **变形宽银幕水平拉丝（Anamorphic Streak）**：在半/四分之一分辨率执行各向异性水平宽核模糊，模拟电影变形镜头对强点光源/霓虹灯的横向冷色光带；
  - **光圈衍射星芒（Aperture Starburst / Glare）**：支持按光圈叶片数（6/8 叶片）做多方向可分离 1D 衍射光束拖尾（与镜头光圈参数联动）。
- [ ] **13.2.2 镜头脏污光晕（Lens Dirt）与胶片红边晕染（Film Halation · `P16f_Halation`）**
  - **Lens Dirt**：引入程序化微尘/指印/水渍遮罩（或外部纹理），在 Bloom 合成阶段按高亮 Bloom 能量调制脏污显影强度（暗部完全不可见，强光直射镜头时自然浮现微尘散射）；
  - **Film Halation（胶片背层红边晕染）**：针对极高亮度光源边缘（`luma > threshold`），对红通道施加宽半径、绿通道施加中半径、蓝通道近零半径的物理非对称扩散，还原经典 35mm 胶片在霓虹与强窗光边缘的标志性暖橙红晕染。
- [ ] **13.2.3 现有物理后处理高阶画质升级（Bloom / DOF / Motion Blur / Auto Exposure）**
  - **Bloom 进阶**：补充能量守恒 `lerp(base, bloom, scatter)` 混合模式（替代纯加法过曝）、可调 Mip 层级权重曲线与可切换 Dual-Kawase 快速档；
  - **DOF 进阶（电影级散景）**：升级现有 13-tap Vogel 为**半分辨率分离前景/背景 + Dilated Near-Field CoC 扩张**（解决近景虚化边缘被锐利轮廓截断的问题）、支持**多边形光圈叶片（6/7/8 边形 Bokeh）**、**边缘猫眼渐晕（Cat's-Eye Optical Vignetting）** 及高亮像素聚散保护；
  - **Motion Blur 进阶**：补充旋转/可变快门角（Shutter Angle `90°/180°/360°`）、中心静态物体防渗漏优化与相机平移/物体高速运动混合权重修正；
  - **Auto Exposure 进阶**：补充**中心高斯加权测光（Center-Weighted Metering）**、手动曝光锁（AE Lock）与直方图百分位上下限 HUD 实时调节。
- [ ] **13.2.4 局部色调映射（Local Tone Mapping · `P16g_LocalToneMap`）**
  - 实现轻量级 **曝光融合（Mertens Exposure Fusion，短/中/长三档虚拟曝光经拉普拉斯金字塔融合）** 或 **双边网格局部对比度压缩（Bilateral Grid LTM）**，解决 `Bistro` / `Classroom` 室内暗部与室外强烈日光同框时全局 Tone Mapping 顾此失彼的问题，同时不引入传统 HDR 光晕（Halo）伪影。

### 13.3 Domain B：电影级 Tone Mapping、色彩分级与 3D LUT 管线
- [ ] **13.3.1 多算法可切换 Tone Mapper（唯一一次 Output Transform）**
  - 在 `P17_Present`（及烘焙 LUT 通道）将硬编码 `acesGamma` 升级为可配置枚举 `post.toneMapper`，严格保持 `outputTransformCount === 1`：
    - `aces_fitted`：当前默认基线（与 Cycles 参考门禁对齐）；
    - `agx`（含 `AgX Base / Punchy`）：Troy Sobotka / Blender 4–5 标准曲线，彻底根除高饱和红/蓝霓虹（如 `t05_lighting_lab`、`t12_volumetric_lab`）在 ACES 下高亮偏黄/偏粉的色相偏移；
    - `pbr_neutral`：Khronos 官方 PBR Neutral Tone Mapper，高保真还原中低亮度材质原色（最适合材质实验室 `t13_materials_lab` 与 glTF 资产检视）；
    - `gt_uchimura`：Gran Turismo 电影感高光平滑滚落曲线；
    - `reinhard_extended` / `linear_clamp`：纯教学与参考对照基线。
- [ ] **13.3.2 全功能色彩分级（Color Grading）与 GPU 烘焙 `32³` 3D LUT（`P16h_ColorLutBake`）**
  - **参数化色彩分级（ACEScct / Scene-Linear 工作空间）**：
    - 白平衡（色温 Kelvin Temperature + 绿紫 Tint，基于 CIE Bradford 色适应矩阵）；
    - 曝光微调、对比度（带可调轴心 Pivot）、饱和度（Saturation）与自然饱和度（Vibrance，保护肤色不过饱和）；
    - **ASC CDL / Lift-Gamma-Gain 三轮调色** + **Shadows / Midtones / Highlights 分区着色** + **Split Toning** + **RGB Channel Mixer**。
  - **按需 GPU Compute 烘焙 `32³` `RGBA16F` 3D LUT**：将上述所有调色参数 + 所选 Tone Mapper 一次性烘焙入 `32×32×32` 对数编码（LogC / ACEScct 域采样，暗部精度极高）3D 纹理（仅参数变动时派发 1 次 Compute，稳态运行零烘焙开销）；在最终合成 Pass 中仅需 **1 次硬件 3D 三线性纹理查找**即可同时完成全部复杂调色与 Tone Mapping！
  - **外部标准 `.cube` 3D LUT 导入**：支持加载行业标准 Adobe/Resolve `.cube` 文件（`17³ / 32³ / 33³ / 65³`）并在运行时与参数化分级叠加或替换。

### 13.4 Domain C：Display-Referred 成像质感、锐化、空间 AA 与去色带
- [ ] **13.4.1 对比度自适应锐化（AMD FidelityFX CAS / RCAS · `P17a_Sharpen`）**
  - 实现经典的 5-tap 局部动态对比度自适应锐化（`CAS` / `FSR RCAS`），仅对低对比度软边做可控锐化而对已锐利的高对比边界自动收敛增益（零黑白振铃 Halo），专门用于挽回 `TAA` / `TAAU`（0.75× 动态分辨率升采）带来的纹理微糊感。
- [ ] **13.4.2 增强型形态学抗锯齿（SMAA 1x · `P17b_Smaa`）**
  - 在现有 `FXAA`（5-tap）与 `TAA` 之外，实现完整的 3-pass **SMAA 1x**（亮度/颜色 + 深度边缘检测 → 结合预计算 `AreaTex` / `SearchTex` 的对角线/拐角混合权重计算 → 邻域混合），在关闭 TAA（如零拖影静态对比模式）时提供远超 FXAA 的文字与细线边缘质量。
- [ ] **13.4.3 光学镜头畸变与光谱级色差（`P17c_LensOptics`）**
  - **径向桶形/枕形畸变（Brown-Conrady 径向模型）**：带自动缩放保护杜绝四角黑边；
  - **连续光谱色差（Spectral Chromatic Aberration）**：沿径向偏移执行 3–5 阶光谱权重采样（Red→Yellow→Green→Cyan→Blue 平滑过渡），彻底告别廉价的红蓝双影硬撕裂。
- [ ] **13.4.4 物理暗角（Vignette）、程序化胶片颗粒（Film Grain）与 Blue-Noise 去色带抖动（Dithering）**
  - **物理暗角**：支持基于真实镜头视场角的自然光衰减 $\cos^4\theta$ 模型与可调圆度/羽化/染色艺术暗角；
  - **电影胶片颗粒（Animated Film Grain）**：结合单色/彩色胶片银盐响应曲线（中灰/暗部颗粒细腻可见、纯黑与高光平滑收敛），受 `deterministicCapture` 确定性帧种子控制；
  - **Triangular-PDF Blue-Noise Dithering（强烈推荐常驻末端）**：在量化输出 8-bit sRGB 画布前叠加 `±0.5 LSB` 三角分布蓝噪声抖动，彻底消灭柔和天空渐变、大片体积雾与暗部光晕中肉眼可见的 8-bit 色彩断层（Color Banding）！
- [ ] **13.4.5 风格化 / 技术可视化屏幕后处理（可选实验集 · `P17d_Stylized`）**
  - **几何轮廓线（Depth + OctNormal + MaterialId Sobel/Roberts Outline）**：复用精确 `1x sceneDepth`、`G1` 八面体法线与 `materialId` 生成抗锯齿建筑线稿 / 卡通描边叠加，可用于建筑线框审查或 NPR 渲染模式；
  - **油画感保边滤镜（Anisotropic Kuwahara Filter）与复古成像滤镜（Ordered Dither / CRT Scanlines）**：作为独立可裁剪插件验证 `PostProcessStack` 扩展性。

### 13.5 后处理计量示波器、预设编排与专项验收（`verify-post-stack.mjs`）
- [ ] **13.5.1 实时 GPU 专业色彩示波器与曝光伪彩（`P18b_ColorScopes`）**
  - WebGPU Compute 实时统计并渲染专业调色监控叠加层（按需开关，关闭时零开销）：
    - **RGB Parade / Luminance Waveform 波形示波器**（按屏幕列统计亮度分布）；
    - **Exposure Histogram 线性/显示双域直方图**（标示 Auto Exposure `[10%, 95%]` 裁剪区间）；
    - **False Color 曝光伪彩视图**（类似电影监视器 IRE 分级着色：死黑紫、18% 中灰绿、肤色粉、高光过曝红，直观检查全场景曝光与动态范围）。
- [ ] **13.5.2 后处理预设系统与专属验收套件**
  - 在 HUD 中提供一键切换的后处理预设（`Scientific Neutral` / `Cinematic Filmic (AgX + Halation + Grain)` / `Anamorphic Neon` / `Clean HDR Showcase` / `Architectural Outline`）；
  - 新建 `tools/p2/verify-post-stack.mjs`（`pnpm verify:post`）与 `src/render/post/postStack.test.ts`：逐项提供 CPU Oracle + 有符号 GPU 回读 + 原始画布 A/B（验证 `AgX vs ACES` 高饱和色相保持、`32³` LUT 恒等与偏色映射、`CAS` 高频方差提升且无越界、`Blue-Noise Dither` 消除 8-bit 阶梯、全开所有 Post 特效下 `T14 SourceRadiance === 0.00e+0`、全关时全部新增 Pass 零开销裁剪）。

---

## 14. 多光源/阴影前沿扩展、Arm D 屏外世界缓存与架构完备化（M4–M5 · 远期研究）

- [ ] **14.1 Tile-Level Stochastic Direct Lighting / ReSTIR DI（方案 §6.4 `[S11]` · HypeHype SIGGRAPH 2025）**
  - 突破当前 `256` 盏确定性光源遍历瓶颈，支持 `1024–4096` 盏动态点/聚/面光源：在 `P05` 引入 Tile/像素级加权蓄水池重要度采样（RIS + 时空 ReSTIR DI），每个像素仅对 1–2 个胜出光源执行阴影与 LTC 评估，复接 `P07b` / `P09` 降噪器并与确定性 Clustered 路径做正面方差/耗时对比。
- [ ] **14.2 光空间 Blocker Hierarchy + SIGMA-lite 屏幕空间阴影降噪（`docs/补充.md` §6.2–6.3）**
  - 为主太阳 CSM 与重点局部灯建立轻量 **光空间 Min/Max 深度金字塔**，对完全受光或完全遮蔽区域直接 Early-Out 跳过 32-tap PCSS 循环；
  - 将 PCSS 采样压降至 `4+4` 旋转 Vogel + **屏幕空间半影宽度引导的时空降噪（SIGMA-lite）**，大幅降低宽半影软阴影的每像素带宽开销。
- [ ] **14.3 Arm D 屏外世界空间哈希辐射缓存（SHaRC · 借鉴 `Fast-SDF-AO` 可剥离经验）**
  - 仅限非 `strict_screen`（`Arm D expanded_inputs`）模式：利用标准 WebGPU `atomic<u32>` 构建 `262,144` 槽距离-LOD 世界空间哈希辐射缓存，将每帧有效屏幕命中辐射平滑累积进世界体素槽；当发光物体移出视锥或相机快速转身时，miss 射线优先查询世界哈希缓存，大幅压低当前 `quality-gates.json` 中 `indirectMissRoiSmape`（`0.928` / `1.601`）且**完全不依赖静态预烘焙 SDF**。
- [ ] **14.4 架构上限解除、Reversed-Z、Screen Oracle 与标准测试资产完备化**
  - **Reversed-Z 全链路配置（`coordinates.depth = 'reversed'`）**：贯通主相机投影、GBuffer Depth、6 级 ConservativeHiZ、Shadow Maps、Froxel 与屏幕接触阴影，验证大场景远景 Z 精度提升；
  - **解除固定容量上限**：将 `DecalDatabase`（当前上限 16）升级为复用 `P04c` 视锥分簇的 **Clustered Decals**；扩展 `MaterialRecordDatabase` 与局部雾槽位上限；支持 `BatchedMesh` 子实例级 `P01c_GpuCull` 间接裁剪；
  - **高采样 `Screen Oracle`（方案 §13.2）**：实现同 GBuffer / 同 `missPolicy` 下的高采样确定性屏幕参考求解器（64–256 spp 离线/多帧累积），将误差精确拆解为“屏幕信息缺失误差”与“实时估计/降噪误差”；
  - **补齐方案 §11.1–11.2 开放测试资产与 Cycles 参考**：正式 Cook 并接入 **Khronos Fox（原生骨骼 GLB）**、**Blender Classroom**、**A Beautiful Game**、**TransmissionTest**、**ClearCoatTest**、**MorphStressTest**，扩展 `reports/reference/` 覆盖范围至 `T02`–`T15` 及重场景；
  - **可选实验管线 #4：`visibility_buffer_deferred`**：在 `PipelineRegistry` 注册极薄 `RG32UI` Visibility Buffer 实验管线（`instanceId + primitiveId` + Compute Tile 材质着色），与 24 B/sample 4-MRT `deferred_screen_space` 在 `Bistro` / `San Miguel` 上横向评测几何过绘制与显存带宽收益。

---

## 15. 推荐实施节奏（v2.0 里程碑建议）

| 阶段 | 建议纳入条目 | 核心可量化产出 |
|---|---|---|
| **V2-A（性能与立即可见画质红利）** | `10.1` Bent Normal 镜面遮蔽 + `10.2` 核心 Pass 融合 + `10.4` 1080p 重场景 Pareto + `13.1 / 13.3.1 / 13.4.1 / 13.4.4`（PostStack 底座 + AgX/PBR-Neutral + CAS 锐化 + Blue-Noise Dither） | CPU P95 显著脱离 15 ms 红线；重场景 Arm C vs Arm A GPU P95 冲击 ≥15% 加速；画面质感与色彩准确度跨越式提升 |
| **V2-B（全景 `PostProcessFeatures` 闭环）** | `13.2` Lens Flare / Anamorphic / Dirt / Halation / 进阶 Bokeh DOF + `13.3.2` `32³` 3D LUT 调色与 `.cube` + `13.4.2–13.4.5` SMAA / 光谱色差 / 暗角 / 胶片颗粒 / 轮廓线 + `13.5` GPU 示波器与 `verify-post-stack.mjs` | 完整的工业级 WebGPU 后处理工具链，全项零开销裁剪且严守 `T14` 隔离 |
| **V2-C（第二代 Screen-Space 核心突破）** | `10.3` VRRT 变率追踪 + `11.1` Stochastic GGX SSSR + `11.2` BendSSS + `11.3` Screen-Space ReSTIR GI + `11.4` RC Bilinear Fix | 完整建立 `SSILVB vs RC vs SS-ReSTIR` 三方同基线评测与动态零残影变率追踪 |
| **V2-D（物理光学、天气与远期研究）** | `12.1` 牛顿法折射/焦散 + `12.2` Hillaire 大气/TOD + `12.3` Screen-Space Wetness 雨夜 Bistro + `12.4` 体积自阴影/反射雾 + `14.1–14.4` ReSTIR DI / SIGMA-lite / SHaRC / Reversed-Z / Screen Oracle | 打造 Bistro 雨夜与动态 TOD 标杆 Demo，补齐全部学术/工程闭环 |
