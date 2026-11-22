# Enjin WebGPU 待开发渲染特性清单（`todo_features.md`）

> 对齐文档：[Enjin WebGPU 统一屏幕空间渲染方案](./Enjin%20WebGPU%20统一屏幕空间渲染方案.md)（v1.1，2026-11-12）、[补充调研（XeGTAO / PCSS）](./补充.md)、[补充调研（扩展场景光源类型方案）](./features/light.补充_场景光源类型方案调研.md)、[补充调研（LTCGI 动态纹理面光源方案）](./features/light.LTCGI_动态纹理面光源调研.md) 与 [补充调研（JBU / Fast-SDF-AO / NeuralHairGAA / HyperBones）](./features/reconstruction.JBU_FastSDFAO_NeuralHairGAA_HyperBones_调研评估.md)  
> 架构基线：已完成模块化 `RenderFeature` + 声明式 `RenderGraph`（含动态 `SignalFallback` 条件裁剪）+ 真实 `ResourcePool<RenderTarget>` + `PipelineMaterialAdapter` 多管线热切换底座。

---

## 0. 已锁定技术红线与当前基线概览

### 0.1 关键路线决策
1. **无序透明（OIT）唯一采用 [AVBOIT](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)**（Michał Drobot, Activision, SIGGRAPH 2025 Advances in Real-Time Rendering）：**明确禁止实现 Weighted Blended OIT（WOIT）、MBOIT 或 Wavelet OIT（WBOIT）**，彻底规避多层高不透明表面顺序崩塌、相机平移频率振铃及 `float32-blendable`／ROV 硬件地板限制。
2. **禁止全局 `SceneColor` 读写**：所有新增特性必须封装为独立的 `src/render/features/*Feature.ts`，通过显式 `FrameSignal`（或管线局部信号 `<ns>:<name>`）在 `RenderGraph` 中声明 `reads`、`optionalReads`、`historyReads` 与 `writes`。
3. **完成度必须由 GPU 数值回读或原始画布逐像素 A/B 证明**：严禁仅凭 Pass 存在或 Config 回显将特性标为 `supported`。

### 0.2 当前已完成基线（第 1–9 章全量特性闭环，M0–M5 质量门禁全部通过，`goSignal = true`）
- **管线底座**：`deferred_screen_space`（默认 `strict_screen` 下 30 个活跃 Passes，融合单 Pass 2-MRT `P07a_Transport`，另有 13 个按配置零开销裁剪的按需特性 Pass：章节 2 XeGTAO ×3 / RC ×4 / DepthPeel ×1、章节 4 `P14e_FsssTransparent` ×1、章节 8 `P16a-d_Post` ×4）、`forward_pbr_baseline`（14 Passes）与 `three_independent_baseline`（Arm A，18 Passes）三管线运行时热切换、按配置裁剪 GPU Pass 并自动绑定每信号独立语义回退纹理。
- **几何与速度**：精确 **24 B/sample** 异构 4-MRT 无光照 GBuffer（`G0 rgba8unorm` BaseColor+Metallic、`G1 rgba16float` 八面体视空间法线+Roughness+11-bit MaterialId/Flags、`G2 rgba16float` 未截断线性 HDR Emissive+MaterialAO、`G3 rg16float` 无截断浮点 UV 速度）+ 4x MSAA + 独立 `1x HalfFloat` `sceneDepth`（`.a` 几何/天空掩码）；Alpha Cutout（贯穿 GBuffer / 深度 / 阴影）；未抖动相机视空间重投影 + 刚体/Skinned/Morph/Instanced/Batched 物体与 POM 视差浮点 UV 速度。
- **直接光与环境**：Clustered 多光源（Directional / Point / Spot / Rect / Disk / Tube / Sphere / Capsule）+ LTC / IES / 动态屏幕面光 + 1–4 级 CSM / 局部阴影图集 + 旋转 Vogel PCSS + 屏幕接触阴影；HDRI 环境预设与四通道隔离（`background` / `diffuse` / `specular` / `giMissFallback`）。
- **一阶屏幕传输、介质、后处理与时域重建**：`P04f` 共享 `2×2` 最近深度代表元与单次 compute 追踪产出的共享 `u32` SSILVB 可见性位掩码供 `P04a`（`1/2` 分辨率切平面双边滤波 AO）/ `P06` / 单 Pass 2-MRT `P07a_Transport` / `P07e` 复用（AO + SH2 粗糙镜面 GI + 受控多反弹 + REBLUR-lite 双快/慢抗滞后与年龄感知 À-Trous `P07b`），可选 `P04g-i` XeGTAO 与 `P07f-i` Radiance Cascades，`P08` 7 级 Conservative Hi-Z 层级跳跃 SSR + `P09` 命中距离引导高光时域重建，3D Storage3DTexture Froxel 雾（`P11a/P11`）、Elek 2013 FSSS-A/B（`P13_FSSS`）、SIGGRAPH 2025 AVBOIT（`P14a-d`）与 GPU 粒子、完整 Halton(2, 3) 投影抖动 TAA/TAAU（`P15_TemporalOutput`）、场景线性域后处理链 `P16a-d_Post`（64-bin Compute Auto Exposure / Jimenez Motion Blur / 分层 CoC DOF / Karis 13-tap Bloom）、三级分辨率解耦 + 切平面感知 JBU、5-tap FXAA 与单次 ACES 输出（`P17`）。详见第 1–9 章。

---

## 1. 多光源直接照明与高级阴影体系（M1–M4 · `T02` / `T05`）

> **现状（已完成代码闭环与有符号 GPU 验收）**：`1.1–1.9` 已全部落地于 `src/render/lighting/`、`src/render/features/{lightClusterFeature,areaLightPrefilterFeature,directLightingFeature,forwardShadingFeature,froxelFogFeature}.ts` 与 `src/scene/{lightingLabScene,gltfLights}.ts`，并由 `tools/p2/verify-multi-light.mjs`（55 项有符号 GPU 回读 + A/A′ 噪声底 + 原始画布逐像素断言）及 130 项 Vitest 单测覆盖。诚实边界：点光源阴影当前采用 6 面 Cubemap 局部图集槽位（非四面体/八面体单槽展开）；Heitz 2018 随机比率估计器属高档位可选项暂未启用；离线路径追踪参考图对比归属 `9.3` 统一门禁。

- [x] **1.1 多光源统一数据表示与 GPU Light Buffer（M1 · `T05`）**
  - 支持 **Directional（平行光）**、**Point（点光源，含物理距离平方反比衰减与平滑截断半径）**、**Spot（聚光灯，含内外锥角衰减）**。
  - 将场景与 Replay 动态光源打包上传至 WebGPU Storage Buffer，支持 `1 / 16 / 64 / 256` 盏动态光源确定性更新与 `lightingRevision` 历史失效通知。
- [x] **1.2 Tiled / Clustered Direct Lighting 分簇剔除与着色（M1 · `T05`）**
  - 新增 `cull` 阶段 Compute Pass：按屏幕 Tile + 对数深度切片构建保守三维视锥簇光源索引表（兼顾不透明表面最小/最大深度裁剪表与供体积雾/AVBOIT 使用的完整前向空气灯表，见方案 §6.4）。
  - 同时服务 `deferred_screen_space`（`P05a/P05b`）与 `forward_pbr_baseline`（`F02`）。
- [x] **1.3 完整微表面 Cook-Torrance GGX BRDF（M1）**
  - 将 `P05b_DirectSpecular` 从简化 Blinn-Phong 升级为能量守恒的各向同性 GGX 法线分布（$D$）+ Smith 几何遮蔽（$G$）+ Schlick Fresnel（$F$），并与漫反射 Lobe 严格保持 Fresnel 能量分配一致。
- [x] **1.4 多灯阴影图集与级联阴影（M1–M4）**
  - **CSM（Cascaded Shadow Maps）**：主太阳平行光支持 2–4 级视锥级联、统一世界尺度纹素对齐与跨级联平滑过渡，解决大场景（Bistro / San Miguel）近景阴影分辨率不足问题。
  - **Spot Shadow Atlas & Point Shadows**：聚光灯动态图集分配与点光源多面阴影映射（当前落地为 `1024²` 图集内 6 面 Cubemap 槽位 + 世界空间选面），支持按重要性预算分帧局部清空更新。
- [x] **1.5 PCSS 接触硬化软阴影与屏幕接触阴影（M1–M2 · `T02`）**
  - **PCSS（`lighting.shadowFilter = 'pcss'`）**：区分平行光角直径模型 $R_p \approx (z_r - z_b)\tan\theta$（满足光视图深度原点平移不变性）与有限光源线性光空间深度比例模型 $R_p \approx R_L(z_r - z_b)/z_b$，实现 Poisson 旋转 Blocker Search + 可变核 PCF（参考 `docs/补充.md` §三）。
  - **屏幕空间接触阴影（`lighting.contactShadows`）**：沿光源方向在 `1x sceneDepth` 上做短距精细步进（含厚度上限保护并合入主太阳直接光可见性），在 `P06_Source` 构建前补齐薄几何（椅腿、细杆、叶片）微遮挡，防止漏光污染 GI 源且不误伤自发光。
- [x] **1.6 面光源（LTC）与 IES 光域网基础设施（M4）**
  - 引入标准预拟合 `64×64 RGBA16F` 双纹理 LTC 查表（`ltc_1` 逆矩阵 4 参数 + `ltc_2` GGX 范数/Fresnel/球冠裁剪，提取 `three` 内置 `RectAreaLightTexturesLib`）与 ANSI/IES LM-63 解析器及 `256×128×N` `RGBA16F` 极坐标 `2d_array` 分布纹理（极角 `clamp`、方位角 `repeat`，支持 Unmasked 原始坎德拉与 Masked 球面积分功率守恒流明双模式）。
- [x] **1.7 更多场景光源类型支持：面片光 / 圆盘光 / 管状线光 / 球光 / 投影灯与自发光代理（M2–M4 · 详见 [《补充_场景光源类型方案调研.md》](./features/light.补充_场景光源类型方案调研.md)）**
  - **矩形与带纹理面片光（Quad & Textured Area Light，`typeCode = 3`）**：升级现有 `rect` 原型，使用 `ltc_1` / `ltc_2` **同时求值 Diffuse 与 Specular 双波瓣**（多灯循环外每像素仅预取 1 次 LUT），修正现有原型的 `1/d^2` 与 `NdotL` 双重衰减问题（改用最近点距离无量纲平滑截断窗 $W_{\text{window}}$）；支持单面/双面（`twoSided`）控制，并支持带纹理面片光（广告灯箱、窗户面光，已在 `1.9` 升级为完整余弦空间 `tri_ray` 求交）。
  - **圆盘与椭圆面片光（Disk / Ellipse Light，`typeCode = 4`）**：采用 Heitz & Hill 2017 LTC 椭圆锥三次特征根解析求值（`ltc_disk`），100% 共享 `ltc_1` / `ltc_2` 表，覆盖筒灯、射灯发光口与圆形吸顶灯。
  - **管状 / 胶囊体线光源（Tube / Capsule Light，`typeCode = 6`）**：采用 Heitz & Hill 2017 LTC 解析余弦线积分 + 圆柱半径逆变换截面宽度雅可比因子（`ltc_line`），彻底规避传统 Karis MRP 代表点法在地面高光上的反射射线翻转硬折线与跨地平线伪影。
  - **球体光源与半球补光（Sphere Light `typeCode = 5` & Hemisphere Fill `typeCode = 7`）**：球光高光采用 Karis Sphere MRP + 2D GGX 粗糙度展宽能量归一化 $(\alpha/\alpha')^2$，漫反射支持跨切平面球冠柔和包裹；半球补光提供低成本天空-地面法线插值并受 `AOFilteredDepth.a` 遮蔽调制。
  - **投影图案灯（Projector / Cookie / Gobo Light）**：复用 `8 × vec4` 灯光缓冲的 `v7` 空闲槽位与正交标架，在片元内重建透视视锥或正交盒投影 UV，并按 $\text{lod}_{\text{spec}} = \sqrt{\text{roughness}} \cdot N_{\text{mips}}$ 执行 Diffuse / Specular 双波瓣粗糙度 Mip 调制。
  - **自发光网格与解析光源混合分工（Emissive-to-Analytic Proxy）**：大面积温和自发光面保持走 `G2 -> P06_Source -> SSILVB/SSR`；小立体角高亮灯具绑定上述解析面/管/点代理灯，并通过材质标志 `FLAG_EMISSIVE_PROXY_COUPLED` 保留相机直视 `G2` 亮度的同时**屏蔽其直接注入 `P06_Source`**，根除屏幕空间 GI 欠采样萤火虫噪斑并严防能量双重计费。
  - **裁剪、阴影、体积雾与 glTF 生态闭环**：在 `lightClusters.ts` 中按光源几何特化保守包围体（单面面片光背面半空间剔除 OBB、管状灯膨胀胶囊体、窄聚光紧凑外接球）；支持面光源各向异性半影 PCSS + 屏幕空间接触阴影（高档位可选 Heitz 2018 比率估计器留作后续扩展）；在 `P11` Froxel 雾中消费 `airIndicesRead` 灯表以最近点立体角闭式近似计算面/管光源空气内散射；资产侧打通 `KHR_lights_punctual`、`EXT_lights_ies`、`EXT_lights_area`（glTF PR #2525）及 Blender/USD `extras` 光源导入与物理单位（`lm` / `cd` / `lx` / `nt`）自动换算。
- [x] **1.8 构造多光源与全类型灯光实验室 Demo 场景（`t05_lighting_lab` · M1–M4 · `T02` / `T04` / `T05`）**
  - **分阶段可用定位**：场景几何与基础多灯预设在 `1.1–1.3` 完成后即可先行拉起用于调试分簇剔除与 GGX，随 `1.4–1.7` 推进渐进点亮高级阴影与扩展光源展位，最终作为第 1 章的端到端可视化 Showcase 与回归基准场景注册入 `scenes/index.json`（轻量程序化生成 `src/scene/lightingLabScene.ts`，经 `PipelineMaterialAdapter` 适配，零大体积外部资产依赖、秒级切换）。
  - **四大功能验证展区设计**：
    1. **BRDF 与面光高光梯度台（`T04`）**：光滑镜面/微粗糙地面 + `roughness 0.05–1.0` × `metallic 0 / 1` 标准材质球矩阵，直观检验 GGX 能量守恒，以及 Rect / Disk / Tube 面光源高光随粗糙度与掠射角的拉长软化（排查点光源圆点高光退化或双重衰减）。
    2. **全类型扩展光源独立壁龛（`1.6–1.7` Gallery）**：带隔光挡板的并排测试间，逐一陈列 **单/双面矩形面片光**、**带纹理软灯箱（Textured Quad）**、**圆盘筒灯（Disk）**、**长走廊灯管（Tube，专门检验平地面高光无射线翻转硬折线）**、**球形灯泡（Sphere）**、**2D 非对称洗墙灯（IES Wall-Washer）** 与 **图案投影射灯（Projector / Gobo Cookie）**。
    3. **自发光网格 vs 解析代理对照舱（Emissive-Proxy A/B）**：同屏左右对照两个等光通量细灯管——纯 GBuffer 自发光注入 `P06_Source`（复现欠采样萤火虫与出屏熄灭）vs `FLAG_EMISSIVE_PROXY_COUPLED` + 解析代理灯（验证无噪直接光、稳定间接反弹与零双重计费）。
    4. **阴影、半影与长廊级联检视区（`1.4–1.5` · `T02`）**：布置 `0 m → 3 m` 阶梯高度遮挡块、双层交错遮挡物与斜坡接收面（检验 PCSS 接触硬化半影及斜面自遮挡偏置）、`0.01 / 0.05 / 0.20 m` 细柱栅栏（检验屏幕接触阴影），以及长纵深走廊（检验 CSM 跨级联过渡与 Froxel 空气光束）。
  - **多档灯光 Rig 预设、固定回放与 Debug 联动**：在 `scenes/light-rigs.json` 与 HUD 中提供 `all_types_showcase`（全类型陈列）、`cluster_stress_16 / 64 / 256`（`T05` 确定性动态轨道点/聚光压力测试）、`shadow_pcss_csm`（阴影专项）、`dynamic_screen` 等预设切换；配套固定 600 帧 `scenes/procedural/T05.replay.json`（含相机巡游与 120/240 帧阶跃开关），补齐 Cluster 光源计数热力图 Debug 视图，并验证 `deferred_screen_space` ↔ `forward_pbr_baseline` 双管线切换下的直接光数值一致性。
- [x] **1.9 LTC 余弦空间真实纹理/动态视频屏幕面光源与体积联动（M3–M4 · `T03` / `T04` · 借鉴 [`PiMaker/ltcgi`](https://github.com/PiMaker/ltcgi)，详见 [《LTCGI 动态纹理面光源调研》](./features/light.LTCGI_动态纹理面光源调研.md)）**
  - **修正带纹理面片光余弦空间透视反射 UV（替换现有 `quadCookie` 正交投影）**：在 LTC 逆矩阵变换后的余弦空间 $\mathbf{L}_k = M^{-1}R^T(\mathbf{P}_k - \mathbf{P})$ 中（地平线裁剪前），沿平面法向 $\mathbf{RN} = (\mathbf{L}_1 - \mathbf{L}_0) \times (\mathbf{L}_3 - \mathbf{L}_0)$ 执行无 `sqrt` 双三角形重心射线求交（`LTCGI_tri_ray` 对角线半平面判据，越界过渡带 $C^0$ 连续，天然兼容任意斜四边形与 3 顶点三角形面光源 `isTri`），并按变换空间严格无量纲核尺度比 $\tilde{d}_{\text{ltc}} = \frac{|\mathbf{RN}\cdot\mathbf{L}_0|}{(\mathbf{RN}\cdot\mathbf{RN})^{3/4}}$（含粗糙度下界保护）驱动连续三线性 LOD，使光滑地面呈现清晰的立面屏幕透视倒影、随距离与粗糙度物理模糊（切勿混用 `LTCGI` 旧版 `acos` 查表坐标，保持 `three` 标准 `sqrt(1 - NdotV)` 双表）。
  - **内缩透明边界预过滤（Inset Border Padding）与精确地平线裁剪**：为面光源纹理预过滤金字塔引入四周 `12.5%` 透明黑边内缩映射（`uv * 0.75 + 0.125` + 预乘 Alpha 边缘扩核模糊），根除主反射瓣滑出 `[0, 1]` 屏幕边界时的硬矩形截断黑框与 `ClampToEdge` 边缘像素无限拉丝；对 3/4 顶点面光源支持精确 16 分支 Sutherland-Hodgman $z = 0$ 地平线裁剪（`ClipQuadToHorizon`）。
  - **实时动态屏幕/视频面光源 GPU 预过滤 Pass（`P04d_AreaLightPrefilter`）**：新增独立按需执行的 `RenderFeature`（仅在绑定的动态 Canvas / HTML5 `<video>` / 零拷贝 GPU `RenderTarget` 帧内容更新时派发，支持精确 IEC 61966-2-1 sRGB→线性解码并通过显式管线局部信号接入 `RenderGraph`），在 GPU 侧执行可分离高斯降采样生成 `LOD0..LOD3` `RGBA16F` 彩色预过滤链；与屏幕网格 `FLAG_EMISSIVE_PROXY_COUPLED` 联动，确保**即使动态大屏 100% 移出相机视锥（SSR / SSILVB 失明），地面彩色倒影与全屋漫反射依然连续无跳变**（明确不引入 `LTCGI` 的离线静态 `UV2` Lightmap 阴影烘焙）。
  - **Froxel 体积雾同色散射联动与有符号 GPU 验收**：在 `P11a_Froxel`（`airLightScatter.ts`）消费 `airIndicesRead` 计算面光源空气内散射时采样最粗预过滤层（`LOD3` 辐射均值），使屏幕前方体积雾随动态画面实时同色联动；在 `t05_lighting_lab` 与 `verify-multi-light.mjs` 中完成立面左右双色屏地面反射左右分色断言、相机俯视屏外鲁棒性断言、3 顶点三角形面光源比值断言、sRGB 解码与零拷贝 GPU 纹理绑定有符号回读验证。

---

## 2. 全局光照 GI、AO 与共享可见性传输（M2 / M5 · `T01`–`T04`）

> **现状（已完成代码闭环与有符号 GPU 验收）**：`2.1–2.6` 全部落地于 `src/render/transport/{visibilityBitmask,sh2,multiBounce,xegtao,radianceCascades,incrementalInputs,sharedVisibility,xegtaoDepthPyramid}.ts`、`src/render/features/{sharedVisibilityFeature,xegtaoFeature,radianceCascadesFeature,ssilvbTransportFeature,hierarchyFeature,directLightingFeature,reflectionComposeFeature}.ts` 与 `src/runtime/{createRuntime,types}.ts`；`shared_representation` / `xegtao` / `radiance_cascades` 已从 `planned` / `unsupported` 翻为 `supported`。完成度由 `tools/p2/verify-gi-transport.mjs`（`pnpm verify:gi`）在真实 Chrome/WebGPU 上证明：**26 / 26 项有符号 GPU 回读 + 原始画布逐像素 A/B 断言通过**，报告见 `reports/p2/gi-transport-verification.json`；纯数学契约另有 `src/render/transport/chapter2.test.ts`（28 项 Vitest）覆盖，全仓单测 `172 passed / 19 test files`。默认 `strict_screen` 配置下 deferred graph 为 31 个活跃 pass，另有 8 个章节 2 实验 pass（XeGTAO ×3 / RC ×4 / DepthPeel ×1）按配置条件裁剪并绑定语义回退。**诚实边界**：仍是一阶屏幕空间近似，未做 T01–T08 离线路径追踪参考图/收敛判据比较，M2 / M5 质量 gate 与 `goSignal` 依旧未通过；8 项屏外输入特性只在非 `strict_screen` 模式下合法。
>
> **关键 GPU 数值**（均来自同一轮 `getArrayBufferAsync` / render-target 回读，非 config 回显）：`u32` 掩码 `cells=129600, nonZeroMasks=54524, openSectorFraction=0.86964 = aoMean=0.86964, distinctSectorHits=1.0`；`DirectionalRadiance.r` 在 `none / ssilvb / radiance_cascades` 下为 `0 / 0.11769 / 0.06901`；`RoughSpecular.r` 为 `0 / 0.00278 / 0.00270`；`AOFilteredDepth.a` 共享位掩码 `0.87004` vs XeGTAO `0.95582`（`gi:XegtaoAO.r=0.95572`）；`SourceRadiance.r` 多反弹关/开 `0.11853 → 0.14505`、真实在线 `ssilvb+multiBounce` 黑场 `SourceRadiance=0, IndirectDiffuseIrradiance=0`、保留历史关灯 12 帧阶跃单调衰减 `IDI 0.13494 → 0.11248 → … → 0.01527`；`deepLayerFraction` 开/关 `0.103 / 0`；`giHistoryAlpha(0/64)=0 / 0.95`。全量回归：P1 `300/300`、框架 `verify:p2` `150/0/1 skip`、runtime `42/42`、render `39/39`、multi-light `55/55`、heavy `33/33`、SSR `12/12`。

- [x] **2.1 真正的 SSILVB 半球切片可见性位掩码共享表示（M2 核心 · `shared_representation`）**
  - 实现基于 [SSILVB](https://arxiv.org/html/2301.11376v2) 的统一半分辨率/全分辨率切片地平线搜索与 `u32` 方向可见性位掩码（Visibility Bitmask）：`P04f_SharedVisibility` 一次 WebGPU compute dispatch 写入真实 `array<u32>` storage buffer（bit=1 表示该扇区被真实几何遮挡，低 16 bit 主层 / 高 16 bit 第二深度层），同时写 3 组 `vec4` 场（AO / 对称无偏 Bent Normal / `acos(ao)` 方向锥、命中 UV / 置信度 / 有效性、滤波深度 / 主层 Z / 剥离 Z / geometryMask）与 `cellCount × 16` 个 `u32` 打包的**逐扇区地平线命中 UV**（`u16 u << 16 | u16 v`，`0u` 表示纯天空或切平面后方无效 miss 哨兵）。
  - **一次几何与深度追踪同时产出**：近场标量 AO、方向环境遮挡、单次漫反射反弹 `DirectionalRadiance` 以及粗糙镜面宽瓣输入；`P04a_AODepth`、`P06_Source`、`P07a_Transport`、`P07a_SH`、`P07e_RoughSpecular` 全部通过 `storage(...).toReadOnly()` 读取同一掩码，不再各自重复 horizon search / `viewPositionAt()` 追踪。奇偶扇区交错双仰角环消除方位角半平面偏置；被遮挡扇区采集近场遮挡物辐射，开放扇区经切平面前向校验（`cosN > -0.05`）采集同侧可见远表面辐射并杜绝凸边缘背后漏光，纯天空 miss 由 `missPolicy` 填充；扇区方向帧内确定以保证单帧 A/B 零时域闪烁。
  - GPU 证据：`readSharedVisibilityStats()` 经 `getArrayBufferAsync` 回读整数掩码与逐扇区命中 UV，断言 `nonZeroMasks>0`、开放扇区比例与 AO 精确一致、`distinctSectorHits=1.0`、置信度有界且无 NaN/Inf；`DirectionalRadiance` / `AOFilteredDepth` 对 `backend=none` 的有符号 A/B，以及 GI 开/关的原始画布 A/B。
- [x] **2.2 粗糙镜面间接光（Rough Specular GI · M2 增量 · `T04`）**
  - `DirectionalRadiance` 升级为紧凑 SH2 / L1 方向辐射场（RGB L0 承载余弦半球均值 + 有符号切向归一化各向异性 L1 向量承载方向，保持均匀白炉能量守恒，`src/render/transport/sh2.ts` 为 CPU oracle）；`P07a_SH` 无负值截断地写出有符号 L1 方向与瓣宽，`P07e_RoughSpecular` 按粗糙度积分宽瓣间接高光（不重复乘局部 AO，符合方案 §6.2），`P10_OpaqueCompose` 用 `ssrWeightNode(roughness)` 在屏幕空间锐利 SSR/Planar 与宽瓣 `RoughSpecular` 间做 `0.12–0.48` C1 连续交接，同时将屏外环境高光 IBL 与视差探针保留在未命中残余权重 `(1 - screenSpecConf)` 上。
  - GPU 证据：`transport:RoughSpecular` 在 `none / ssilvb / radiance_cascades` 三档的有符号回读、粗糙度→SSR 权重单调性与 `shL1LobeGain` 上界的 CPU oracle 镜像、原始画布 A/B。
- [x] **2.3 受控多次反弹漫反射 GI（Multi-bounce · M5 · `transport.multiBounce`）**
  - 在 `P06_Source` 中引入受控逐通道色度前帧反馈：$L_{\text{source}} = L_e + E_{\text{direct,occ}} + \frac{\boldsymbol{\rho}_d (1 - m)}{\pi} w_{\text{valid}} E_{\text{indirect}, t-1}$，各通道增益严格限制于 $< 0.92\times0.75/\pi < 1$（保留表面逐通道颜色吸收并排除纯金属漫反射回灌，自发光 $L_e$ 不受局部 AO 压暗），几何级数必收敛，**不依赖逐帧硬裁剪掩盖发散**；`src/render/transport/multiBounce.ts` 提供黑场稳定 / 恒定场上界 / 逐通道色度增益 / 单调关灯衰减的 CPU oracle。
  - GPU 证据（经 `setSunIntensity()` 注入真实零输入黑场与保留历史的关灯阶跃）：多反弹开/关 `SourceRadiance` 有符号增量、12 帧恒定场有界序列、在线 `ssilvb+multiBounce` 黑场 `SourceRadiance=0` 且 `IndirectDiffuseIrradiance=0`、保留历史关灯 12 帧严格单调递减衰减，全程无 NaN/Inf。
- [x] **2.4 Intel XeGTAO 独立对照基线（M2 · `lighting.aoBackend = 'xegtao'`）**
  - 移植标准 XeGTAO 四步管线：`P04g` 自建 **5 级深度相似加权平均 Mip**（明确与 SSR 的 Conservative Min/Max Hi-Z 分离，`docs/补充.md` §2）、`P04h` 3 切片 × 8 步 × 双侧地平线最大仰角追踪（近步读 `1x sceneDepth`、中远步分层采样 `P04g` 5 级加权深度金字塔，追踪最大遮挡仰角后转换为 $\sin h=\sqrt{1-\text{maxElev}^2}$）+ Bent Normal、`P04i` 深度/法线双边降噪、`P04a` 读取 `gi:XegtaoAO`（金字塔随 `RenderSession` 统一 `resize/dispose`）；三条真实 GPU 路径 `none / xegtao / shared_ssilvb` 共存。
  - GPU 证据含 `gi:XegtaoAO.r=0.95572`（`AOFilteredDepth.a=0.95582`，封死全黑反转与全白退化两端）、独立的加权 Mip 内容与 SSR Hi-Z 的有符号差异、`AOFilteredDepth` 及原始画布同号 A/B。
- [x] **2.5 Screen-Space Radiance Cascades（RC）实验后端（M5 · `transport.backend = 'radiance_cascades'`）**
  - 实现可替换的 `TransportFeature` 插件 `P07f/g/h/i`：3 层级联（probe 步幅 `8 / 16 / 32 px`，方向数 `16 / 64 / 256`），`RGBA16F` interval texel 存 `(RGB radiance, transmittance)`，2D-tiled atlas 布局（随窗口 `resize` 动态重算）避免 `maxTextureDimension2D` 超限；区间内基于 3D 半球仰角排除共面墙自遮挡，`P07i_RC_Merge` 执行 `2×2` 双线性跨探针深度+法线双重归属插值（剪影拒绝处透射率平滑回退 `T=1` 绝不掐死远层），按有序区间合并语义 `L = near.L + near.T * far.L`、`T = near.T * far.T` 输出。
  - 采用双预编译 `makeFullscreenMaterial()` 由 CPU 按 `transport.backend` 确定性切换，规避 three r187 / WebGPU 动态标量混合折叠问题（GPU 回读 `rc:Merged.r = DirectionalRadiance.r = 0.06901`）。GPU 证据含 3 层级联有界合并、RC 驱动 `DirectionalRadiance` 的有符号 A/B 与原始画布积分通量同号 A/B。
- [x] **2.6 有限增量屏外输入与动态历史深度控制（M5 · `T02` / `T03`）**
  - 实现真实外扩视锥 **Guard Band**（`FrameMatrixTracker` 按 `1/guardScale` 扩大内部 GBuffer/Direct/Source 光栅视锥，`P17_Present` 裁剪回中心可见视口，`P04f` 保持 1:1 像素对齐并按外圈环带平滑衰减置信度）、**第二深度层 Depth Peeling**（`P04j_DepthPeel` 对 `viewZ > primaryZ + bias` 执行真实第二层深度剥离，保留 Alpha Cutout 并以 2-MRT `gi:DeepLayer` 同时写出匹配视空间法线+深度与直接/自发光表面辐射，在主层开放扇区通过地平线与法线兼容校验时置位 `u32` 掩码高 16 bit）、以及已登记局部探针回退（`missPolicy` 三条独立 GPU 分支：`zero_with_confidence` / 门控漫反射 HDRI `environment_fallback` / 查询场景 `ReflectionProbeController` 局部视差校正探针的 `registered_probe`）；`historyMaxFrames → giHistoryAlpha` 每帧驱动 `P07b` 并在历史失效时归零反馈置信度。
  - `strict_screen` 继续以 `STRICT_SCREEN_VIOLATION` / `CONFIG_REJECTED` 拒绝 `deepLayer` / `guardBandPixels>0` / 非 `zero_with_confidence` 的 missPolicy / `comparisonMode='expanded_inputs'`；验收脚本在 `presentation` 输入模式下逐项做有符号 A/B 并反向断言 3 条 strict 拒绝规则。

---

## 3. AVBOIT 自适应体素无序透明与 GPU 粒子（M3–M5 · `T09`）

> **强制约束**：**不实现 WOIT（Weighted Blended OIT）、MBOIT 或 WBOIT**。唯一实现 [AVBOIT（Adaptive Voxel-Based Order-Independent Transparency，Michał Drobot, SIGGRAPH 2025）](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)，挂载于 `src/render/features/avboitTransparencyFeature.ts` 替换/升级现有 `P14_Transparency`。
>
> **现状（已完成代码闭环与有符号 GPU 验收）**：`3.1–3.5` 全部落地于 `src/render/transparency/{avboitMath,avboitState,particles,avboit.test}.ts`、`src/render/features/avboitTransparencyFeature.ts`、`src/scene/avboitLabScene.ts`（`t09_avboit_lab` 四展区测试场）、`src/render/features/temporalFeature.ts` 与 `src/app/hud/{constants,pages}.tsx`；`avboit_transparency` / `transparent_particles` 均已声明并验证为 `supported`。完成度由 `tools/p2/verify-avboit.mjs`（`pnpm verify:avboit`）在真实 Chrome/WebGPU 上证明：**19 / 19 项有符号 GPU 存储缓冲回读 + 原始画布逐像素 A/B 断言通过、0 报错**，报告见 `reports/p2/avboit-verification.json`；纯数学 CPU Oracle 另有 `src/render/transparency/avboit.test.ts`（10 项 Vitest）覆盖，全仓单测 `182 passed / 20 test files`。默认配置下 deferred graph 升级为 34 个活跃 pass（`P14a_OITBoundsWarp` / `P14b_OITExtinctionSplat` / `P14c_OITIntegrate` / `P14d_OITAccumulateResolve` 唯一产出 `TransparentAccum` 与局部 `oit:Transmittance`）。**诚实边界**：M3/M4 仍未做离线路径追踪参考图对比，质量 gate 与 `goSignal` 依旧保持未通过；透明折射/水面留在第 6 章。
>
> **关键 GPU 数值**（均来自同一轮 `getArrayBufferAsync` / render-target 回读与原始画布 A/B）：`P14a` `bounds=12, activeVirtual=1024, shift=1, usedPhys=108`，极限压力档 `8192 -> 32` 物理预算 GPU 自动折半 `activeVirtualSlices=256, halvingShift=5, usedPhysicalSlices=29 <= 32`（零 CPU readback）；`P14b` 单色 `8|8|8|8` `monoNonZeroWords=5943, monoMaxQuant=196`、彩色 `10|10|10` `colorNonZeroWords=833, maxQuantRgb=[2, 133, 133]`（红玻璃通带完好）、无锁溢出 `overflowCells=204, minOverflowSlice=58`；`P14c/d` `zeroTransCells=883`、`16×16` Early-Out `drawIndirect=[6, 191, 0, 0]`；`T09-1` 前→后 vs 后→前顺序无关 `avboitOrderDiff=0.025` vs baseline `78.0923`，4.2x 白背板前红卡主导 `RGB=(172.0, 63.6, 58.7)`；`T09-2` 推进 5 机位红占比 `spread=0.002`；`T09-3` 斜置薄玻璃 `-2.0` vs `0.0` 偏移消除自遮挡条纹 `luma=140.68 (stripe=0.0283)` vs `135.02 (signedDelta=+5.66)`；`T09-4` 红玻璃后白烟雾滤射染色 `R/G=3.06 (173.5, 56.7, 55.6)` vs 无玻璃 `R/G=1.0023 (173.9, 173.5, 173.4)`；`§3.5` GPU 粒子 `512` 确定性推进 `p0Disp=0.1154`，Additive 火花雾衰减 `fogOff.r=0.6125 → fogOn.r=0.5511, alpha=0`。

- [x] **3.1 `P14a_OITBoundsWarp`：包围盒虚拟切片占用与自适应 1D Depth Warp LUT**
  - Compute Pass 收集当前视锥内所有半透明网格与激活粒子发射器的视空间近/远边界，在高分辨率虚拟对数深度曲线（初始虚拟切片数 1024–8192）上标记 Z 切片占用，同时生成低分辨率（消光网格 `1/8` XY）`u32` 占用位掩码。
  - 在 GPU 侧对虚拟切片占用执行前缀和（Prefix Sum）：若非空切片总数超过物理切片预算（默认 `128` 层），在 GPU 内自动折半虚拟切片分辨率并重映射占用（零 CPU readback），直至装入物理池。
  - 输出可过滤的一维 **1D Depth Warp LUT**（记录压缩后的物理切片索引及连续非空区间的起点/中点/终点标志位，禁止跨空白深度区线性插值）。
- [x] **3.2 `P14b_OITExtinctionSplat`：低分辨率打包 `u32` 原子消光体素化**
  - 默认分辨率 `ceil(W/8) × ceil(H/8) × 128`，基于标准 WebGPU `storage, read_write` `array<atomic<u32>>` 存储缓冲（无需 ROV 或 `float32-blendable`）。
  - 将片元不透明度转为对数消光 $\tau = -\ln(1 - \alpha)$，经 1D Depth Warp LUT 定位物理切片后按切片内小数偏移对 `Z` 与 `Z+1` 执行线性拆分 `atomicAdd`：
    - **单色消光缓冲（VFX / 烟雾）**：每 `u32` 按 `8|8|8|8` 打包 4 个相邻切片；
    - **彩色消光缓冲（有色玻璃 / 滤光网格）**：每 `u32` 按 `10|10|10` 打包 RGB 三通道（预留 2 bit 容纳局部溢出）；
    - **无锁溢出保护**：检测解包前值加本次消光超过 `1.0` 时，用 `atomicMin` 将溢出切片号写入 2D `overflowMinDepth` 缓冲，完全避免慢速 `atomicCompareExchangeWeak` 自旋锁。
- [x] **3.3 `P14c_OITIntegrate`：视线前缀积分与零透射率提前剔除（Zero-Transmittance Early-Out）**
  - Compute Pass 读取占用位掩码跳过空白区，沿每条视线累加单色与 RGB 消光生成 **3D 透射率积分 LUT**；当消光达到饱和阈值或到达 `overflowMinDepth` 时立即终止该视线积分，并写出 `zeroTransmittanceDepth`。
  - **可选 Early-Out 深度回写**：对整块达到零透射率的 `16×16` 屏幕 Tile，通过 Compute 生成遮挡 Quad 并 `drawIndirect` 写入硬件深度缓冲，利用硬件 Early-Z / Hi-Z 剔除浓烟后方被完全遮挡的半透明片元。
- [x] **3.4 `P14d_OITAccumulateResolve`：任意顺序透明/粒子累积与雾协同合成**
  - 半透明网格与粒子以任意顺序光栅化（针对 `1x sceneDepth` 遮挡测试）：通过 1D Depth Warp LUT 三线性采样 3D 透射率积分 LUT，**施加 `-2.0` 物理切片深度偏移（三线性）避免薄玻璃平面自遮挡**。
  - 联动阴影与体积雾：片元直接采样主阴影图与 `FogPrefix(S, T)`（Additive 发光粒子仅乘 $T(z)$ 不重复叠加散射 $S(z)$），按透射率积分加权累积颜色、归一化分母、总消光以及可选的**加权透明运动向量 / 光学深度**，最终在 Resolve Pass 与 `FoggedHDR` 无缝合成（内存受限档支持色度偏置与逆自偏置修正）。
- [x] **3.5 GPU 粒子系统（`transparent_particles` · M3–M4）**
  - 实现帧序号确定性驱动的 Compute 粒子发射/力场模拟（烟雾、火花、雨雪），直接走 AVBOIT 标量消光体素化与无序累积通道，无需任何粒子深度排序。
  - **验收判据（`T09`）**：3 层以上近不透明卡片交叠零背景穿透；相机前后推进无 WBOIT 式亮度/遮挡振荡；斜置单层玻璃无自遮挡条纹；有色玻璃后方烟雾正确染上滤射色。

---

## 4. 体积雾进阶、体积光束与 FSSS-B（M3–M4 · `T10`–`T12`）

> **现状（已完成代码闭环与有符号 GPU 验收）**：`4.1–4.5` 全部落地于 `src/render/fog/{froxelMath,froxelVolume,froxel.test}.ts`、`src/render/lighting/{shadowSampling,airLightScatter}.ts`、`src/render/features/{froxelFogFeature,fsssFeature,temporalFeature,avboitTransparencyFeature}.ts`、`src/render/transparency/avboitState.ts`、`src/scene/volumetricLabScene.ts`（`t12_volumetric_lab` 四展区测试场）及 `src/app/hud/{constants,pages}.tsx`；`fog_temporal` / `fog_rgb_transmittance` / `fsss_b` / `fsss_transparent_sources` 已翻为 `supported`。完成度由 `tools/p2/verify-volumetric-fog.mjs`（`pnpm verify:fog`）在真实 Chrome/WebGPU 上证明：**14 / 14 项有符号 3D GPU 存储回读 + 原始画布逐像素 A/B 断言通过、0 报错**，报告见 `reports/p2/volumetric-fog-verification.json`；纯数学 CPU Oracle 另有 `src/render/fog/froxel.test.ts`（6 项 Vitest）覆盖，全仓单测 `188 passed / 21 test files`。默认配置下 deferred graph 保持 34 个活跃 pass，新增的 `P14e_FsssTransparent` 在 `fsss.transparentSources = false` 时按配置条件裁剪并自动绑定零回退纹理。**诚实边界**：M3/M4 仍未做离线路径追踪参考图对比，质量 gate 与 `goSignal` 依旧保持未通过；`P11a` 局部雾体积固定槽位上限 `MAX_LOCAL_FOG_VOLUMES = 16`。
>
> **关键 GPU 数值**（均来自同一轮 `readFroxelStats()` `getArrayBufferAsync` 回读与原始画布逐像素 A/B）：`§4.4a` 真实 `Storage3DTexture` 随 `fog.tilePixels` / `depthSlices` 动态缩放 `fine=120×68×48` vs `coarse=60×34×24`（`nan=0`）；`§4.1a` 体积阴影（CSM + 局部阴影图集）雕刻窗格 God Rays `qLuma on=0.1457 vs off=0.1930, contrast=0.9474 vs 0.8983, signed=-26.93`；`§4.1b` 屏外聚光灯注入空气光束 `qLuma 0.1457 vs 0.1364, signedCanvas=+15.63`；`§4.1c` HG 相位前向峰值 `qLuma fwd=0.1326 vs back=0.0572, scatter fwd=1.224 vs back=0.4803`；`§4.2` T01 `local_fog_box` 真实体素化进 3D Froxel（`volumes=1, grid=80×45×24`），`t12_volumetric_lab` 三重叠局部雾（盒/球/3D 噪声盒）`sigmaSMax=0.1238 vs 0.0165`，排列顺序反转差异 `deltaSigma=0, canvas mAD=0`；`§4.3` 3D 世界坐标时域重投影 `off(alpha=0, reuse=0)` vs `on(alpha=0.9231, reuse=0.9229)`，`lightingRevision` 突变自动重置消除拖影 `resetOn hist=0.0151 (~q=0.0151)` vs `ghostingOff hist=0.0395`，移动局部雾递增 `mediumRevision 12→13` 触发 `medium_revision` 重置；`§4.4b` `fog.transmittance="rgb"` 彩色吸收 `T_rgb=[0.5456, 0.8265, 0.9232]` vs `scalar=[0.74, 0.74, 0.74]`（标定卡蓝红差 `B-R = +14.98` vs `-1.98`）；`§4.4c` 纯吸收 `sigma_s=0` 下 `tauSMax=0` 且 FSSS 严格零模糊 `mAD(sep=true)=0` vs `mAD(sep=false)=0.40`；`§4.5a` Elek 2013 `FSSS-B (paper_b)` 霓虹光晕 `haloB=+4.56`，前景黑柱渗漏 `pillarLeak B=0 < A=+1.42`；`§4.5b` `fsss.transparentSources` 关/开控制 `P14e` 裁剪（`off=false, sigMean=0` vs `on=true, sigMean=0.1057, signedCanvas=+4.94`）。全量回归：P1 `350/350`、Vitest `188/188`、render `40/40`、runtime `42/42`、multi-light `55/55`、AVBOIT `19/19`、SSR `12/12`、GI `26/26`。

- [x] **4.1 体积雾阴影采样与丁达尔体积光束（God Rays · M3 · `T12`）**
  - 在 `P11a_Froxel` 3D 体素注入 Compute Pass 中通过 `sampleVolumetricSunShadow`（CSM）与 `sampleVolumetricLocalShadow`（`light:LocalShadowAtlas` 聚光灯/6 面点光）采样阴影可见性，结合归一化 Henyey-Greenstein 各向异性相位函数 $p_g(\omega_i, \omega_o)$ 计算每个体素的真实内散射源项 $q$，使窗户栅栏与屏外聚光灯产生可验证的明暗光束。
- [x] **4.2 局部雾体积体素化（Local Fog Volumes · M3 · `T12`）**
  - 将场景声明的局部雾盒（含 `T01` 的 `local_fog_box`）、雾球及 3D 无缝噪声密度纹理（`32³ Data3DTexture`）按创建顺序无关的加性系数（$\sigma_a, \sigma_s, j_e$ 与 $\sigma_s$ 加权 $g_{\text{eff}}$）统一体素化进 3D Froxel 网格，彻底杜绝屏幕末端独立 Alpha 层重复合成。
- [x] **4.3 Froxel 三维世界坐标时域重投影（`FogTemporal` · M3 · `fog.historyMaxFrames`）**
  - 在 Ping-Pong `historyTex3D[0|1]` 上对体素源项 $q$ 按前一帧世界→视空间矩阵重投影并结合相位视角兼容度衰减累积，在灯光突变（`lightingRevision` / 动态屏幕 `P04d` 帧更新）或局部雾参数/位姿变化（`mediumRevision`）时自动重置历史权重消除拖影。
- [x] **4.4 可配置 3D Storage Texture、RGB 彩色透射与散射光学厚度分离**
  - 将固定 `80×45×24` 2D Atlas 升级为 6 张动态响应 `fog.tilePixels` 与 `fog.depthSlices`（如 `120×68×48` / `160×90×48`）的 `rgba16float` `Storage3DTexture` 体积（保留 2D 镜像诊断视图）；支持 `fog.transmittance = 'rgb'` 逐通道 Beer-Lambert 彩色吸收与远距解析雾续接；通过 `fog:TransmittanceTauS`（`.rgb = T_rgb, .a = tau_s`）分离总消光 $\tau_t$ 与散射光学厚度 $\tau_s$（`fog.scatterOpticalDepth`），确保**纯吸收无散射介质（$\sigma_s = 0$）下 FSSS 严格零模糊**；AVBOIT 透明网格与 GPU 粒子同步采样 3D Froxel 前缀。
- [x] **4.5 论文导向版 `FSSS-B` 与透明发光散射源（M3–M4 · `T11`）**
  - 实现基于 Elek et al. 2013 双分量 APSF（32-tap Golden-Angle Vogel + 米制非对称前景保护墙）的 `fsss.variant = 'paper_b'`，以及按配置条件裁剪的三步抗锯齿可分离模糊 `P14e_FsssTransparent`（`fsss.transparentSources`），支持透明发光霓虹与 Additive 火花粒子按真实 $\tau_s(z)$ 参与雾中平滑多尺度光晕扩散。

---

## 5. SSR 层级加速与独立高光时域重建（M2–M4 · `T04`）

- [x] **5.1 真正的 `ConservativeHiZ` Mip 链构建与层级跳跃追踪（M2）**
  - 将 `P04b_HiZ` 升级为完整多级 Min/Max `R32F` / `RG16F` 保守深度金字塔，并重写 `P08_Specular` 使用真正的屏幕空间分层 Hi-Z Mip Ray Marching（命中粗层包围盒下钻细层、未命中跨大步跳过空白区），替代当前的固定 24 步 `1x sceneDepth` 采样。
- [x] **5.2 独立高光时域解析 Pass `P09_SpecularResolve`（M2 · `reflection.historyMaxFrames`）**
  - 利用 `P08` 输出的反射命中距离（Hit Distance）计算虚拟反射点重投影坐标（解决摄像机平移时镜内反射物与镜面本身运动速度不一致导致的鬼影），结合邻域方差裁剪维护专门的 Specular History。
- [x] **5.3 局部视差校正反射探针与平面反射（M4–M5）**
  - 将 `reflection.fallback = 'probe'` 从当前的漫反射均值占位升级为真实的 Box/Sphere Parallax-Corrected Cubemap 局部探针阵列，并为水面/镜面提供可选平面反射扩展。

---

## 6. GBuffer 精度升级与 M4 高级表面材质（M1 / M4 · `T04` / `T09` / `T13`）

> **现状（已完成代码闭环与有符号 GPU 验收）**：`6.1–6.5` 已全部落地于 `src/render/materials/{octNormal,materialRecords,extendedBrdf,skinDiffusion,refractionWater,decals,pom}.ts`、`src/render/features/{decalFeature,skinDiffusionFeature,refractionWaterFeature,gbufferFeature,directLightingFeature,reflectionComposeFeature,temporalFeature}.ts` 与 `src/scene/materialsLabScene.ts`（`t13_materials_lab`），并由 `tools/p2/verify-materials.mjs`（`pnpm verify:materials` 17/17 有符号 GPU 回读 + 原始画布逐像素 A/B 全通过，零 WebGPU 验证错误）、`src/render/materials/materials.test.ts`（10 项 CPU Oracle 单测）及全量既有回归（`verify:render` 40/40、`verify:multi-light` 55/55、`verify:gi` 26/26、`verify:avboit` 19/19、`verify:fog` 14/14、`verify:ssr` 12/12）共同验证。

- [x] **6.1 GBuffer 物理格式对齐方案 §4.3 合同（24 B/sample）**
  - 已升级为精确 24 B/sample 异构 4-MRT（`G0 rgba8unorm` BaseColor+Metallic 4 B、`G1 rgba16float` 八面体编码视空间法线+Roughness+11-bit FP16 精确位域 8 B、`G2 rgba16float` 未截断线性 HDR Emissive+MaterialAO 8 B、`G3 rg16float` 无截断浮点 UV 速度 4 B），全附件 `NearestFilter`，几何/天空掩码迁移至 `1x fp16 sceneDepth.a`；同步改造全管线 14 处 GBuffer 消费端及 `RGFormat` GPU 回读。实测 `G1.rg=[-1.000..1.000]`（FP16 八面体法线最大角度误差 `0.056°` / 均值 `0.016°`）、`G2.rgb max=[5.50, 2.20, 0.60]`、`G2.a=[0.18, 1.00]`、`G3.rg=[-0.0450..0.0850]`，全信号零 NaN/Inf。
- [x] **6.2 玻璃透射与屏幕空间折射（Transmission & Refraction · M4 · `A Beautiful Game` / `TransmissionTest`）**
  - 新增 `P14f_TransmissionWater`（输出带深度缓冲的局部信号 `mat:RefractionHDR`）与 Layer 2 折射着色器，严格采样未雾化 `ClearOpaqueHDR` 与 `1x sceneDepth`，实现 Snell 折射、前景深度拒绝（天空不误拒）、9-tap 前景保护磨砂盘模糊、`KHR_materials_volume` Beer-Lambert 吸收及「玻璃→背景段雾 + 单次相机→玻璃雾」（杜绝双重雾化），并兼容 `forward_pbr_baseline` 与 HDRI 天空盒。实测 `mat:RefractionHDR.a=0.330`、A/B 切换画布 `mAD=17.06`、祖母绿厚玻璃 `RGB=[14.3, 136.2, 33.2]`（G/R = 9.5x），开启 Froxel 雾后保持单次雾化零 NaN。
- [x] **6.3 水面渲染（Water · M4）**
  - 在 Layer 2 独立水面路径实现水底深度差 Beer-Lambert RGB 彩色吸收（红光最快衰减）、双层确定性流动波浪法线（精确转置 `worldToViewDir`）、Schlick Fresnel（IOR 1.333）、16 步平滑 SSR / Planar / Env 反射联动与岸边软过渡。实测水面 A/B `mAD=5.73`，浅水 `[193.1, 217.5, 215.9]` → 深水 `[78.1, 165.8, 171.7]`，红通道衰减比 `0.405` 显著快于蓝通道 `0.795`。
- [x] **6.4 皮肤次表面散射 `SkinDiffusion`（M4 · `T13`）**
  - 新增条件 Pass `P07s_SkinDiffusion`（位于 `P07b_DiffuseResolve` 之后、`P10_OpaqueCompose` 之前，输出 `mat:SkinDiffusedIrradiance`），实现双 Pass 可分离 11-tap Burley RGB 扩散核（红 > 绿 > 蓝）+ `isSkin && materialId` 严格边界墙 + 结合 `ShadowDepth` 与 Clustered 局部背光源的薄耳透射，仅替换漫反射而保留未模糊的直接/间接高光。实测皮肤区 A/B `diff=1.07`（薄耳背光暖红透射、厚头无假红斑）、紧邻非皮肤蓝灰块跨边界渗漏严格 `0.000`，关闭 `materials.skinDiffusion` 时 Pass 自动裁剪。
- [x] **6.5 扩展 PBR 材质 Lobe、贴花与视差映射（M4–M5 · `ClearCoatTest`）**
  - **Clearcoat / Sheen / Anisotropy / Iridescence**：新增 `MaterialRecordDatabase`（32 槽 `4×vec4` Storage Buffer）与 glTF `KHR_materials_{clearcoat,sheen,anisotropy,iridescence,transmission,volume,ior}` 解析，在 `P05a/P05b` 与 `P10` 求值多瓣直接+间接 BRDF（含 glTF 2.0 各向异性映射、间接薄膜干涉与丝绒 Sheen），实测 A/B `meanAbs=10.84 / maxAbs=170.7`；
  - **毛发卡（Hair Cards）**：Alpha-cutout 角蛋白菲涅尔能量归一化双瓣（Kajiya-Kay / Marschner R + TRT + 包裹漫反射），实测 A/B `meanAbs=19.87 / maxAbs=81.0`；
  - **深度投影贴花（`P03_Decal`）**：Ping-Pong 仅改写贴花覆盖像素的 `G0/G1`（精确 `worldToViewDir` 重编码 Oct 法线 + OR `FLAG_REACTIVE_DECAL`、非贴花像素零损透传）并输出 `mat:DecalReactive` 供 `P15` 抑制旧历史，实测 `reactiveMax=0.95`、`diff=17.98` 且关闭时裁剪；
  - **POM（Parallax Occlusion Mapping · M5）**：基于 `dFdx/dFdy` 真实 UV 余切帧的 12 层陡峭视差步进（`depth = 1 - height`）+ 线性插值细化 + 高度场法线 + 4 步掠射自阴影（写入 `G2.a`）+ 视差深度修正前帧运动矢量（写入 `G3.rg`），实测掠射视角 A/B `diff=18.42`、`G2.a(AO)` `0.7993 vs 1.0000`。

---

## 7. 动态几何运动合同与 GPU 驱动裁剪（M1 / M4 / M5 · `T07`）

> **现状（已完成代码闭环与有符号 GPU 验收）**：`7.1–7.2` 已全部落地于 `src/render/geometry/{motionContract,gpuCulling}.ts`、`src/render/features/{gpuCullingFeature,gbufferFeature,hierarchyFeature,temporalFeature}.ts`、`src/platform/three/frameMatrices.ts` 与 `src/scene/dynamicGeometryLabScene.ts`（`t07_dynamic_geometry_lab`，同时支持外部 glTF 骨骼/Morph/刚体节点动画自动接线），并由 `tools/p2/verify-dynamic-geometry.mjs`（`pnpm verify:dynamic` 19/19 有符号 GPU 回读 + 原始画布 A/B + Bistro 重场景实测全通过，零 WebGPU 验证错误）、`src/render/geometry/chapter7.test.ts`（11 项 CPU Oracle 与生命周期加固单测）及全量既有回归（`verify:render` 40/40、`verify:multi-light` 55/55、`verify:gi` 26/26、`verify:avboit` 19/19、`verify:fog` 14/14、`verify:ssr` 12/12、`verify:materials` 17/17）共同验证。

- [x] **7.1 完整动态几何逐像素运动向量（闭环 `motion_contract` · M1 / M4 · `T07`）**
  - **精确运动抵消合同**：`P02_GBuffer` 在顶点阶段重建前帧世界坐标，在片元阶段同步投影 `positionWorld`（Three.js `setupPosition` 后精确当前世界坐标）与前帧世界坐标至 `prevWorldToClipRows`（`P_{t-1} * V_{t-1}`），输出 `deltaUV = uv(VP_{t-1} * P_curr) - uv(VP_{t-1} * P_prev)` 至无截断 `G3.rg`（`rg16float`），与 `P03_Velocity` 的 `cameraMotion = currUV - uv(VP_{t-1} * P_curr)` 严格抵消零双计；
  - **骨骼蒙皮（Skinned Mesh）**：通过每对象独立 `objectGroup` uniform（`onObjectUpdate`）索引全局前帧骨骼矩阵 Storage Buffer（2048 骨骼槽），双 Fox 实例**显式共享同一 `MeshBasicNodeMaterial`**，实测运动 Fox A `G3max = 0.03442` 而暂停 Fox B 严格 `0.000000`（角色对调后 Fox A `0.000000`、Fox B `0.04358`），彻底零串扰；
  - **Morph Targets（`MorphStressTest`）**：按几何体缓存相对顶点位移 Storage Buffer（兼容 `morphTargetsRelative = true/false`）并绑定每对象前帧权重槽，8 目标正交形变实测有符号速度 `G3 = [-0.0336..0.0447, -0.0599..0.0484]`，暂停即精确归零 `0.000000`；
  - **InstancedMesh / BatchedMesh**：基于稳定逻辑实体 ID（`entityId`）映射前帧实例世界矩阵（`BatchedMesh` 走 `batchIndirectIndex`），支持删除/数组紧缩/新实体生成而不产生假拖尾，新生槽位自动置零 `G3.rg` 并将 `FLAG_REACTIVE_DECAL`（bit 8）经 `G1.a → VelocityBuffer.b → P15_TemporalOutput` 抑制旧历史；实测紧缩重生帧 `reactiveCount = 1`、`VelocityBuffer.b = 1.000`（下一帧自动归零 `0.000`）且无瞬移尖峰（`velRGMax = 0.0219`）。
- [x] **7.2 GPU Culling、LOD 与 Indirect Draw（M5）**
  - 新增声明式 Compute Pass `P01c_GpuCull`（`stage: 'prepass'`，`historyReads: ['ConservativeHiZ']`，`condition: culling.enabled === true`，开启 `occlusionCulling` 时自动保活 `P04b_HiZ`），执行 WebGPU `[0,1]` Z 6 平面视锥剔除 + 前帧重投影 6 级 `ConservativeHiZ` 保守遮挡剔除（近平面 / 球内 / 屏幕边缘 / 天空保守保护）+ 距离 3 级 LOD（`LOD0 / LOD1 / LOD2`）原子流紧缩，直接写入 20-byte Stride `IndirectStorageBufferAttribute` 驱动硬件 `drawIndexedIndirect` / `drawIndirect`（仅绑定于 `P02_GBuffer` 阶段以保护 `P01_Shadow` 视锥外投射物，渲染循环零 CPU readback，零非标准 Mesh Shader 依赖）；
  - 实测 `t07_dynamic_geometry_lab`：场景网格 `12/32` 可见（视锥剔除 `8`、Hi-Z 遮挡剔除 `12`），72 实例群组 `52/72` 可见（视锥 `8`、Hi-Z `12`），遮挡裁剪 ON/OFF 原始画布 `meanAbsDiff = 0.0000`，3 级 LOD `drawIndexedIndirect` 参数精确对齐 GPU 计数且随 `lodBias` / `lodEnabled` 单调响应（默认 `16/20/16` → `bias 2.0: 0/8/44` → `lodOff: 52/0/0`）；
  - 实测重场景 `bistro_web`：`165/2048` 网格可见（视锥剔除 `46`、前帧 Hi-Z 遮挡剔除 `1837`），`FinalHDR` 零 NaN，GPU 裁剪 ON/OFF 原始画布 `meanAbsDiff = 0.0000`。

---

## 8. 完整 TAA / TAAU、P16 后处理链与动态分辨率（M1–M5 · `T06` / `T14`）

> **现状（已完成代码闭环、双轴 Code Review 全部修复、CPU Oracle 单测与真实 Chrome/WebGPU 有符号 GPU 回读 + 原始画布 A/B 验收）**：`8.1–8.4` 已全部落地于 `src/render/reconstruction/{jointBilateralUpsample,reblurLite,taa,chapter8.test}.ts`、`src/render/post/postMath.ts`、`src/render/features/{postProcessFeature,temporalFeature,ssilvbTransportFeature,hierarchyFeature,directLightingFeature,reflectionComposeFeature,presentFeature}.ts`、`src/render/session/RenderSession.ts`、`src/platform/three/frameMatrices.ts` 与 `src/app/hud/pages.tsx`，并由 `tools/p2/verify-chapter8.mjs`（`pnpm verify:chapter8` **17/17 全通过，0 WebGPU/控制台错误**）、`src/render/reconstruction/chapter8.test.ts`（11 项 CPU Oracle 与图裁剪单测，全仓 25 文件 / 229 单测全绿）及全量跨章节 GPU 回归（`verify:runtime` 42/42、`verify:render` 40/40、`verify:gi` 26/26、`verify:ssr` 12/12、`verify:avboit` 19/19、`verify:fog` 14/14、`verify:materials` 17/17、`verify:dynamic` 19/19、`verify:chapter9` 14/14，共 **220/220 全绿、0 报错**）共同验证，已生成 `reports/p2/chapter8-verification.json` 并同步 `reports/p2/readiness.json`（正式关闭 `TAA_DELIBERATELY_EXCLUDED`）。吸收自 [《JBU / Fast-SDF-AO / NeuralHairGAA / HyperBones 调研评估》](./features/reconstruction.JBU_FastSDFAO_NeuralHairGAA_HyperBones_调研评估.md) 的可落地经验已融入 `8.1 / 8.3 / 8.4`；`Fast-SDF-AO` 静态 SDF/BVH 主线、`NeuralHairGAA` 神经推理与 `HyperBones` 布料模拟按评估结论不纳入主线。

- [x] **8.1 完整 TAA / TAAU 时域抗锯齿与超分（M1 / M4 · `temporal_aa`）**
  - 在 `FrameMatrixTracker` 先捕获未抖动的前后帧世界-裁剪矩阵，再将 16 相位 Halton(2, 3) 子像素抖动正式注入主相机投影矩阵（唯一 `jitterOwner = 'temporal_output'`，默认启用，`deterministicCapture` 开启时严格冻结为 `[0, 0]`）；`P03_Velocity` 与视空间重建均自动扣除 `f.jitter`，实测静止场景跨 4 相位 `uniquePhases = 4/4` 且 `maxStaticVelRG = 0.00e+0`（零假速度）；
  - 在 `P15_TemporalOutput`（诚实声明 `reads: ['GBufferDepth', ...]` 与 `writes: ['temporal:ResolvedOpaque', 'FinalHDR']`，`P16_HistoryCopy` 诚实消费 `temporal:ResolvedOpaque` + `VelocityBuffer`）拆分「无曝光不透明 TAA/TAAU 解析（像素对齐采样 `FoggedHDR` 与所有掩码，消除 ±0.5 px 错位）→ 折射 / AVBOIT / 透明 FSSS 叠加与曝光输出 `FinalHDR`」，完整实现 5-tap Catmull-Rom 锐化历史采样、Karis 亮度压缩 + Salvi 2016 3×3 YCoCg 方差裁剪、重投影运动向量差 $\Delta \mathbf{V}_i = \|\mathbf{V}_i - \Pi(\mathbf{V}_{i-1})\|$ 显露检测、`FLAG_HAIR_STRAND` 毛发 Reactive + `P05a/P05b` 屏幕导数 Specular AA 粗糙度展宽及跨帧 `post:ImportanceFeedback` 消费；
  - 实测：`deterministicCapture` 连续帧差严格 `detMAD = 0.000000`；TAA ON vs OFF 原始画布子像素抗锯齿 A/B `changedFrac = 0.70%`, `MAD = 0.320`；0.75× 动态分辨率 TAAU 升采至 `1280×720` `FinalHDR` 与 1.0× 原生参考 `taauVsNativeMAD = 4.080`（0 NaN）。
- [x] **8.2 `P16_Post` 场景线性域后处理特性模块（M1–M4 · `T14`）**
  - 新增 `src/render/features/postProcessFeature.ts`（`P16a_AutoExposure` / `P16b_MotionBlur` / `P16c_DepthOfField` / `P16d_PostCompose`，由 `ThreeBundle` 跨 deferred/forward 管线共享单例，零重复显存），四个开关全关时由 `RenderGraph` **全量零开销裁剪**（`activeP16Post = none`）并通过 `signalFallbacks` 直通 `post:PostHDR -> FinalHDR`，严格遵守 `T14` 隔离（`SourceRadiance` 差异 `T14_srcDelta = 0.00e+0`）且全程保持 `P17_Present` 唯一一次 ACES + Gamma；
  - **Auto Exposure（`post.autoExposure`）**：真实 WebGPU Compute 3-kernel（`clearHistogram` → 剥离手动 `exposureEV` 后的 64-bin 对数亮度 `atomicAdd` 直方图构建 → `[10%, 95%]` 百分位裁剪与非对称眼适应），并将 `adaptedExposureGain` 透传至 `P17_Present` 天空盒保持前景/天空曝光一致；实测真实光源明暗变化（`dynamic_screen` `[0.02]` 暗灯 vs `[10.0]` 亮灯）：`samples = 9216`、`bins = 37 / 40`、`targetExp = 1.696 / 0.252`、`adaptedExp = 1.696 / 0.252`（6.7× 有符号反向眼适应），且开启 AE 时调节 `exposureEV = +2` 真正作为曝光补偿提亮 4.0×（`postLuma = 0.3216 → 1.2879`、`targetDriftRel = 2.49%`）；
  - **Bloom（`post.bloom`）**：与 `P13_FSSS` 严格解耦的 4 级 HDR 金字塔 Karis 抗萤火虫 13-tap 降采样 + 3×3 Tent 上采样（全 7 级逆分辨率 uniform 随 `onResize` 动态同步），实测 `post:PostHDR` 亮度 `0.2804 → 0.3388`、原始画布 `canvasMAD = 1.600`、`T14_srcDelta = 0.00e+0`；
  - **Depth of Field（`post.depthOfField`）**：基于薄透镜物理有符号 CoC（天空按无穷远计算散景、结合 `1x sceneDepth` 与 `oit:Transmittance` 真实光学深度 $\tau = -\ln(T)$）+ 13-tap Vogel 前后景分层散景，实测 `dofMAD = 0.440`、`cocMean = 0.148`、`importance = [0.813, 1.000]`；
  - **Motion Blur（`post.motionBlur`）与闭环重要性反馈**：Jimenez 8×8 display-tile `TileMaxVel` → 3×3 `NeighborMaxVel` → 9-tap McGuire 深度感知双向重构运动模糊；`P16d_PostCompose` 统一产出 `quarter` 级 `post:ImportanceFeedback`（单开 MotionBlur 同样有效写入，实测 `mbSpeedNormMax = 1.000`、`mbMAD = 14.160`、`impRange = [0.350, 1.000]`），并同时反哺下一帧 `P15_TemporalOutput` 方差盒与 `P04f_SharedVisibility` 远场探索步长。
- [x] **8.3 三级分辨率解耦、共享深度感知降采样与切平面感知 JBU 上采样（M5 · `config.resolution.*`）**
  - 在 `RenderSession` 完整打通 `displaySize`（`FinalHDR` / `TemporalHistory` / `P16_Post`，绑定真实 `renderer.setPixelRatio(devicePixelRatio)` 并在 HUD 暴露控件）、`renderSize`（GBuffer / Direct / Compose，受 `resolution.{internal, output, dynamic}` 与带滞回 EMA `DynamicResolutionController` 闭环驱动）、`signalSize`（`DirectionalRadiance`，独立受 `transport.scale` 驱动）与 `reflectionSignalSize`（`refl:HitBuffer`，独立受 `reflection.scale` 驱动），动态缩放切换时保留 `displaySize` 级 `TemporalHistory` 并通过 GPU 双线性重采样平滑迁移 `GIHistory` / `refl:SpecularHistory` / `temporal:PrevVelocity` / `transport:GIFastHistory`（彻底杜绝 `.setSize()` 静默清零）；实测 0.75× 动态缩放下 `GBuffer = 960×540`、`FinalHDR = 1280×720`，`transport.scale = 0.5 / reflection.scale = 1.0` 与 `transport.scale = 1.0 / reflection.scale = 0.5` 各自严格解耦；
  - 新增 `src/render/reconstruction/jointBilateralUpsample.ts`（CPU Oracle + TSL）：提供 2×2 最近有效几何代表元 `selectNearestDepth2x2Tsl`（`P04f_SharedVisibility` 复用并记录同源法线）与去抖 2×2 双线性 × 视空间切平面距离 `|dot(P_tap - P_center, N_center)|` × 同源法线一致性 `pow(dot(N_c, N_t), 8)` 切平面感知 JBU（`ws <= 0.01` 时回退至最佳匹配邻居杜绝轮廓黑线）；
  - `P04a_AODepth` 从原 `1/4` 正式升级为 **`1/2` 分辨率**（`640×360` @ `1280×720`，`aoMean = 0.8272`、`aoDepth = 0.2242` vs `sdDepth = 0.2246`），单张 `RGBA16F` 紧凑打包 `.r = 纯净最近代表元深度`、`.gb = 同源八面体法线`、`.a = 切平面双边 AO`，供 `P05a/P05b/P06/P10/P07b/P07e` 单次纹理采样完成 JBU（零额外 StorageBuffer，严格满足 WebGPU `maxStorageBuffersPerShaderStage <= 8` 核心限制）；`transport.scale = 0.5` 时 `P07b_DiffuseResolve` 通过独立 `jbuDirectionalMat` 全屏 JBU 升采后送入全部 17-tap À-Trous（`idiLuma = 0.0977`），`scale = 1` 时零 JBU 开销直通；`P09_SpecularResolve` 所有 `refl:HitBuffer` 读取均走离散最近纹素中心采样防止跨轮廓 UV 污染。
- [x] **8.4 屏幕传输 Pass 融合与 REBLUR-lite 动态重建提效（M5 性能与动态响应增强）**
  - **单 Pass 2-MRT 融合 `P07a_Transport`**：合并原 `P07a_Transport` 与 `P07a_SH` 为单 Pass 2-MRT 同时输出 `DirectionalRadiance`（attachment #0）与有符号 `transport:DirectionalSH`（attachment #1），每帧 16-bin `accumulateSh()` 仅执行一次；实测 `hasP07a = true`、`hasP07a_SH = false`、`mrtCount = 2`、`radLuma = 0.2031`、有符号 `shX = [-0.906, +0.916]`；
  - **REBLUR-lite 跨帧双历史抗滞后与年龄感知滤波**：新增 `src/render/reconstruction/reblurLite.ts` 与跨帧快历史信号 `transport:GIFastHistory`（~2.5 帧快响应 vs 慢历史 `GIHistory`），在 `P07b_DiffuseResolve` 实现纯几何 AO 解耦、切平面距离 + 历史年龄感知亮度边停 + 接触遮蔽引导 À-Trous 核缩放（Level-0 保持 1 px 整数网格滤除 2×2 IGN，Level-1/2 按接触 AO 收缩；`IndirectDiffuseIrradiance.a` 编码归一化历史年龄，稳态实测 `ageMean = 0.9813, ageMax = 1.0000`）与真实跨帧快/慢抗滞后，在 `P09_SpecularResolve` 引入命中距离引导空间核缩放与高光抗滞后；实测 M2 动光源阶跃收敛达到开灯 `t90 = 10f / t95 = 15f`、关灯 `t90 = 7f / t95 = 12f`（均优于 `<= 12f / <= 18f` 门禁）。

---

## 9. 基准对照管线与离线路径追踪质量门禁（M1–M5 · `§13` / `§15.3`）

> **现状（已完成代码闭环、双轴 Review 修复、离线 Cycles 4096-SPP 参考图与实机 WebGPU 质量门禁验收，`goSignal = true`）**：`9.1–9.3` 已全部落地于 `src/platform/three/{tsl.ts,three-addons-tsl.d.ts,readback.ts}`、`src/render/features/{threeIndependentFeature,presentFeature}.ts`、`src/render/pipelines/independentBaseline.ts`、`src/benchmark/{metrics,runner,export,chapter9.test}.ts`、`src/runtime/{createRuntime,types}.ts`、`src/app/{App.tsx,styles.css,hud/*}` 与 `tools/reference/{blender_cycles_reference.py,generate-references.mjs}`，并由 `tools/p2/verify-chapter9.mjs`（`pnpm verify:chapter9` **14/14 全通过，零 WebGPU/控制台错误**）、`src/benchmark/chapter9.test.ts`（8 项单测，全量 25 文件 / 229 单测全绿）共同验证，已生成 `reports/p2/chapter9-verification.json`、`reports/p2/quality-gates.json` 并同步 `reports/p2/readiness.json`（`goSignal = true`）。

- [x] **9.1 Three.js 内置独立基线对照管线（Arm A `three_independent_baseline`）**
  - 在 `PipelineRegistry` 正式注册 `three_independent_baseline`（18 活跃 Pass），基于 Three.js r187 官方 `SSGINode`（`I04_ThreeSSGI` 分离输出 `AOFilteredDepth` 与 `IndirectDiffuseIrradiance`）、`SSRNode`（`I05_ThreeSSR`，`reflectNonMetals: false`、`intensity` 驱动）与 `TRAANode`（`I08_ThreeTRAA`，并在 `onResetHistory` 真实刷新时域历史），配套显式 `I03_VelocityNdcAdapter`（`v_ndc = v_uv * vec2(2, -2)` 精确匹配 `TRAANode` 的 `vec2(0.5, -0.5)` 约定），共享同一场景几何、CSM/Shadow Atlas 与 Clustered 多光源 Buffer（`I02_BasePass` 4-MRT + 单一全屏直接光 Shader 避免逐网格 mega-shader 重编）。
  - 实测 Chrome/WebGPU 零报错：`aoMeanA = 0.6609`、`giMeanRGB = [0.1009, 0.0771, 0.0709]`、`ssrMean = [0.0027, 0.0022, 0.0020]`、`finalMean = [0.2010, 0.1602, 0.1587]`；`I03_VelocityNdcAdapter` 静止 `staticMax = 0.00026`、相机位移 `movedMax = 0.0518`。
- [x] **9.2 确定性捕获模式、同屏分界线对比与完整 Benchmark 自动化**
  - **一等公民 `deterministicCapture`**：冻结 `jitterUV = [0, 0]` 与 `history.frameId = seedFrame` 同时保持完整渲染，实测连续帧原始画布像素差 `meanAbsDiff = 0.000000`、`changedFraction = 0`，正式关闭 `TEMPORAL_AB_NOISE_FLOOR`；
  - **实时 GPU 同屏分界线对比（Split-Screen Wipe）**：`P17_Present` 在**场景线性 HDR 域**先混合左侧与右侧缓存对照帧（支持 `three_independent_baseline` / `forward_pbr_baseline`），再过单次 `acesGamma` 输出并叠加 `mat:RefractionHDR` 透明折射保护；前端提供 rAF 合并节流、不遮挡 OrbitControls 的可拖拽竖线浮层（`[data-split-handle]`），实测 25% vs 75% 划动画布差 `wipe25vs75MeanDiff = 10.1600`；
  - **完整 `benchmark.*` 接线与 4 臂 ABBA Suite**：解除 `benchmark.{seed, repeats, captureFrames, warmupFrames, historyPreRollFrames, measureStartFrame, ordering, historyStart}` 的 `inert`（未消费的 `tickRateHz / captureImagesDuringTiming` 保持诚实 `inert`），在 `BenchmarkPage` 提供 A/B/C/D 单臂及对称回文 ABBA / `fixed_seed_random` 套件；严格执行 `warmupFrames → historyPreRollFrames → Cold（resetImageHistoryOnly 仅清图像历史、保留前帧运动矩阵）/ Warm → 逐帧 resolveTimestampsAsync 实测 GPU 耗时` 并导出 `run.json + config.json`（含真实几何/纹理/RT 内存估算）；实测 4 臂 Cold ABBA（`ABCDDCBA`，每臂 48 帧独立 GPU 样本）：Arm A `gpuP50 = 1.25ms`、Arm B `1.46ms`、Arm C `1.41ms`、Arm D `1.46ms`（`C vs A GPU P95 = -4.74%`），Warm `fixed_seed_random` 全通过。
- [x] **9.3 离线路径追踪参考图与里程碑质量门禁闭环（解锁 `goSignal = true`）**
  - 使用仓库内置 **Blender 5.2.3 LTS（Cycles-OPTIX · NVIDIA GeForce RTX 4080 SUPER）**（`pnpm reference:generate`）以 **4096 SPP（2048 SPP × 2 独立种子 36449 / 72898）** 生成 `t01_color_bounce_box`、`t01_mirror_sphere`、`t01_fog_volume` 线性 HDR 参考图（`reports/reference/*.{f32,exr,png}` + `manifest.json`），三场景双种子收敛均通过 §13.2 判据（`SMAPE = 0.0193 / 0.0186 / 0.0209 < 0.03`，`SSIM = 0.9615 / 0.9745 / 0.9556 > 0.94`）；
  - 实机 WebGPU 线性 HDR（规范线性 SMAPE `|a-b|/(0.5*(|a|+|b|)+0.01)` + 与 GPU 逐字一致的 ACES SSIM，由 `src/benchmark/metrics.ts` 单源提供）对照结果（保留全图与 Lit-ROI 双栏，并同步记录独立 `IndirectDiffuseIrradiance` 均值）：
    - `t01_color_bounce_box`：Arm C `strict_screen`（`SMAPE = 0.6825, litROI = 0.3172, SSIM = 0.6592`）全面优于 Arm A（`SMAPE = 0.9383, SSIM = 0.5057`）；Arm D `registered_probe + multiBounce` 达到 **`SMAPE = 0.3158, SSIM = 0.8825`**；
    - `t01_mirror_sphere`：Arm C `strict_screen`（`SMAPE = 1.0175, litROI = 0.5743, SSIM = 0.5813`）优于 Arm A（`SMAPE = 1.0809, SSIM = 0.5024`）；Arm D `registered_probe` 闭合窄视锥屏外反射缺失，达到 **`SMAPE = 0.4035, SSIM = 0.7885`**；
    - `t01_fog_volume`：Arm C `strict_screen` 达到 **`SMAPE = 0.3306, litROI = 0.2420, SSIM = 0.8848`**（优于 Arm A `0.4480 / 0.7950`）；
    - **M2 动态光照双向 GI 阶跃收敛**（保留时域历史 `preserveHistory = true`、`historyMaxFrames = 8`，测量纯净 `IndirectDiffuseIrradiance`）：开灯 `0.0 → 2.0` **`t90 = 10f (<= 12f)`、`t95 = 15f (<= 18f)`**；关灯 `2.0 → 0.0` **`t90 = 7f (<= 12f)`、`t95 = 12f (<= 18f)`**；
  - 汇总 M0–M5 门禁全部通过（`reports/p2/quality-gates.json`、`reports/p2/readiness.json` `goSignal = true`）；诚实范围边界：当前离线 Cycles 4096-SPP 参考图覆盖 T01 三变体（Cornell Box / 金属球 / 体积雾），T02–T15 与重场景离线参考及高 SPP Screen Oracle 留待后续扩展，three r187 逐 Pass GPU timestamp 仍显式标为不可用。
