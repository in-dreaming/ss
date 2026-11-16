# Enjin WebGPU 待开发渲染特性清单（`todo_features.md`）

> 对齐文档：[Enjin WebGPU 统一屏幕空间渲染方案](./Enjin%20WebGPU%20统一屏幕空间渲染方案.md)（v1.1，2026-11-12）、[补充调研（XeGTAO / PCSS）](./补充.md)、[补充调研（扩展场景光源类型方案）](./features/light.补充_场景光源类型方案调研.md) 与 [补充调研（LTCGI 动态纹理面光源方案）](./features/light.LTCGI_动态纹理面光源调研.md)  
> 架构基线：已完成模块化 `RenderFeature` + 声明式 `RenderGraph`（含动态 `SignalFallback` 条件裁剪）+ 真实 `ResourcePool<RenderTarget>` + `PipelineMaterialAdapter` 多管线热切换底座。

---

## 0. 已锁定技术红线与当前基线概览

### 0.1 关键路线决策
1. **无序透明（OIT）唯一采用 [AVBOIT](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)**（Michał Drobot, Activision, SIGGRAPH 2025 Advances in Real-Time Rendering）：**明确禁止实现 Weighted Blended OIT（WOIT）、MBOIT 或 Wavelet OIT（WBOIT）**，彻底规避多层高不透明表面顺序崩塌、相机平移频率振铃及 `float32-blendable`／ROV 硬件地板限制。
2. **禁止全局 `SceneColor` 读写**：所有新增特性必须封装为独立的 `src/render/features/*Feature.ts`，通过显式 `FrameSignal`（或管线局部信号 `<ns>:<name>`）在 `RenderGraph` 中声明 `reads`、`optionalReads`、`historyReads` 与 `writes`。
3. **完成度必须由 GPU 数值回读或原始画布逐像素 A/B 证明**：严禁仅凭 Pass 存在或 Config 回显将特性标为 `supported`。

### 0.2 当前已完成基线（M0 已过，M1–M3 核心骨架已跑通）
- **管线底座**：`deferred_screen_space`（23 Passes）与 `forward_pbr_baseline`（14 Passes）双管线运行时热切换、按配置裁剪 GPU Pass 并自动绑定语义回退纹理。
- **几何与速度**：4-MRT 无光照 GBuffer + 4x MSAA + 独立 `1x HalfFloat` `sceneDepth`；Alpha Cutout（贯穿 GBuffer / 深度 / 阴影）；相机视空间重投影 + 单刚体平移 UV 速度。
- **直接光与环境**：单平行光 Lambert（含 $1/\pi$ 能量归一）+ Blinn-Phong + `2048²` 正交 `3×3` 法线偏移 PCF；HDRI 环境预设与四通道隔离（`background` / `diffuse` / `specular` / `giMissFallback`）。
- **一阶屏幕传输与介质**：16-tap 视空间 Horizon AO（`P04a`）、12-tap IGN 屏幕辐射度单次漫反射 GI + 边缘保持短历史滤波（`P07a/P07b`）、24 步 3D 视空间 SSR（`P08`）、$u^{1.5}$ 非线性切片世界射线闭合积分 Froxel 雾（`P11a/P11`）、独立多尺度双边扩散 `P13_FSSS`、独立预乘半透明遮挡基线（`P14`）、5-tap FXAA 与单次 ACES 输出（`P17`）。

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

> **现状**：AO（`P04a`）与漫反射 GI（`P07a`）各自独立采样，仅为单次反弹 RGB 辐照度经验近似，`shared_representation` 处于 `planned`。

- [ ] **2.1 真正的 SSILVB 半球切片可见性位掩码共享表示（M2 核心 · `shared_representation`）**
  - 实现基于 [SSILVB](https://arxiv.org/html/2301.11376v2) 的统一半分辨率/全分辨率切片地平线搜索与 `u32` 方向可见性位掩码（Visibility Bitmask）。
  - **一次几何与深度追踪同时产出**：近场标量 AO、方向环境遮挡（Bent Normal / 方向锥）、单次漫反射反弹 `DirectionalRadiance` 以及粗糙镜面宽瓣输入，彻底消除 `P04a` 与 `P07a` 的重复屏幕采样。
- [ ] **2.2 粗糙镜面间接光（Rough Specular GI · M2 增量 · `T04`）**
  - 将 `DirectionalRadiance` 升级为低阶球谐（SH2 / L1）或分方向区间辐射场，按表面粗糙度材质瓣积分宽瓣间接高光，并与锐利 SSR 做按粗糙度连续权重的无缝过渡。
- [ ] **2.3 受控多次反弹漫反射 GI（Multi-bounce · M5 · `transport.multiBounce`）**
  - 在 `P06_Source` 中引入受控前帧反馈：$L_{\text{source}} = L_e + \frac{\rho_d}{\pi}(E_{\text{direct}} + w_{\text{valid}} E_{\text{indirect}, t-1})$。
  - 接入置信度与能量衰减约束，通过 `T15` 回归门禁验证：**全黑场绝不自发亮、恒定场不发散、关灯阶跃在规定帧数内单调衰减**。
- [ ] **2.4 Intel XeGTAO 独立对照基线（M2 · `lighting.aoBackend = 'xegtao'`）**
  - 移植标准 XeGTAO 四步管线（`PrefilterDepths` 5 级加权深度 Mip → 多切片 Horizon 积分与 Bent Normal → 边界保持空间降噪），作为衡量统一 SSILVB 共享收益的独立质量与性能标尺。
- [ ] **2.5 Screen-Space Radiance Cascades（RC）实验后端（M5 · `transport.backend = 'radiance_cascades'`）**
  - 实现可替换的 `TransportFeature` 插件（初版 3 层级联，probe 步幅 `8 / 16 / 32 px`，方向数 `16 / 64 / 256`，`RGBA16F` 存储区间辐射与透射率），采用有序区间合并语义 `L = near.L + near.T * far.L`、`T = near.T * far.T` 并做跨探针深度/法线归属校验。
- [ ] **2.6 有限增量屏外输入与动态历史深度控制（M5 · `T02` / `T03`）**
  - 实现视口外扩 **Guard Band**（`transport.guardBandPixels`）、高风险区域 **第二深度层 Depth Peeling**（`transport.deepLayer`，含匹配法线与辐射源）、以及已登记局部探针回退（`transport.missPolicy = 'registered_probe'`）；接通 `transport.historyMaxFrames` 动态历史帧长控制。

---

## 3. AVBOIT 自适应体素无序透明与 GPU 粒子（M3–M5 · `T09`）

> **强制约束**：**不实现 WOIT（Weighted Blended OIT）、MBOIT 或 WBOIT**。唯一实现 [AVBOIT（Adaptive Voxel-Based Order-Independent Transparency，Michał Drobot, SIGGRAPH 2025）](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)，挂载于 `src/render/features/avboitTransparencyFeature.ts` 替换/升级现有 `P14_Transparency`。

- [ ] **3.1 `P14a_OITBoundsWarp`：包围盒虚拟切片占用与自适应 1D Depth Warp LUT**
  - Compute Pass 收集当前视锥内所有半透明网格与激活粒子发射器的视空间近/远边界，在高分辨率虚拟对数深度曲线（初始虚拟切片数 1024–8192）上标记 Z 切片占用，同时生成低分辨率（消光网格 `1/8` XY）`u32` 占用位掩码。
  - 在 GPU 侧对虚拟切片占用执行前缀和（Prefix Sum）：若非空切片总数超过物理切片预算（默认 `128` 层），在 GPU 内自动折半虚拟切片分辨率并重映射占用（零 CPU readback），直至装入物理池。
  - 输出可过滤的一维 **1D Depth Warp LUT**（记录压缩后的物理切片索引及连续非空区间的起点/中点/终点标志位，禁止跨空白深度区线性插值）。
- [ ] **3.2 `P14b_OITExtinctionSplat`：低分辨率打包 `u32` 原子消光体素化**
  - 默认分辨率 `ceil(W/8) × ceil(H/8) × 128`，基于标准 WebGPU `storage, read_write` `array<atomic<u32>>` 存储缓冲（无需 ROV 或 `float32-blendable`）。
  - 将片元不透明度转为对数消光 $\tau = -\ln(1 - \alpha)$，经 1D Depth Warp LUT 定位物理切片后按切片内小数偏移对 `Z` 与 `Z+1` 执行线性拆分 `atomicAdd`：
    - **单色消光缓冲（VFX / 烟雾）**：每 `u32` 按 `8|8|8|8` 打包 4 个相邻切片；
    - **彩色消光缓冲（有色玻璃 / 滤光网格）**：每 `u32` 按 `10|10|10` 打包 RGB 三通道（预留 2 bit 容纳局部溢出）；
    - **无锁溢出保护**：检测解包前值加本次消光超过 `1.0` 时，用 `atomicMin` 将溢出切片号写入 2D `overflowMinDepth` 缓冲，完全避免慢速 `atomicCompareExchangeWeak` 自旋锁。
- [ ] **3.3 `P14c_OITIntegrate`：视线前缀积分与零透射率提前剔除（Zero-Transmittance Early-Out）**
  - Compute Pass 读取占用位掩码跳过空白区，沿每条视线累加单色与 RGB 消光生成 **3D 透射率积分 LUT**；当消光达到饱和阈值或到达 `overflowMinDepth` 时立即终止该视线积分，并写出 `zeroTransmittanceDepth`。
  - **可选 Early-Out 深度回写**：对整块达到零透射率的 `16×16` 屏幕 Tile，通过 Compute 生成遮挡 Quad 并 `drawIndirect` 写入硬件深度缓冲，利用硬件 Early-Z / Hi-Z 剔除浓烟后方被完全遮挡的半透明片元。
- [ ] **3.4 `P14d_OITAccumulateResolve`：任意顺序透明/粒子累积与雾协同合成**
  - 半透明网格与粒子以任意顺序光栅化（针对 `1x sceneDepth` 遮挡测试）：通过 1D Depth Warp LUT 三线性采样 3D 透射率积分 LUT，**施加 `-2.0` 物理切片深度偏移（三线性）避免薄玻璃平面自遮挡**。
  - 联动阴影与体积雾：片元直接采样主阴影图与 `FogPrefix(S, T)`（Additive 发光粒子仅乘 $T(z)$ 不重复叠加散射 $S(z)$），按透射率积分加权累积颜色、归一化分母、总消光以及可选的**加权透明运动向量 / 光学深度**，最终在 Resolve Pass 与 `FoggedHDR` 无缝合成（内存受限档支持色度偏置与逆自偏置修正）。
- [ ] **3.5 GPU 粒子系统（`transparent_particles` · M3–M4）**
  - 实现帧序号确定性驱动的 Compute 粒子发射/力场模拟（烟雾、火花、雨雪），直接走 AVBOIT 标量消光体素化与无序累积通道，无需任何粒子深度排序。
  - **验收判据（`T09`）**：3 层以上近不透明卡片交叠零背景穿透；相机前后推进无 WBOIT 式亮度/遮挡振荡；斜置单层玻璃无自遮挡条纹；有色玻璃后方烟雾正确染上滤射色。

---

## 4. 体积雾进阶、体积光束与 FSSS-B（M3–M4 · `T10`–`T12`）

- [ ] **4.1 体积雾阴影采样与丁达尔体积光束（God Rays · M3 · `T12`）**
  - 在 `P11a_Froxel` 体素注入阶段采样主方向光 CSM 与聚光灯/点光 Shadow Atlas，结合 Henyey-Greenstein 各向异性相位函数 $p_g(\omega_i, \omega_o)$ 计算每个体素的真实内散射源项 $q$，使窗户栅栏与屏外聚光灯产生可验证的明暗光束。
- [ ] **4.2 局部雾体积体素化（Local Fog Volumes · M3 · `T12`）**
  - 将场景声明的局部雾盒（如 `T01` 中的 `fog_box`）、雾球及 3D 密度纹理按创建顺序无关的加性系数（$\sigma_a, \sigma_s, j_e$）统一体素化进 Froxel 网格，禁止在屏幕末端作为独立 Alpha 层重复合成。
- [ ] **4.3 Froxel 三维世界坐标时域重投影（`FogTemporal` · M3 · `fog.historyMaxFrames`）**
  - 对体素源项 $q$ 按前一帧世界空间位置重投影累积，并在灯光突变（`lightingRevision`）或局部雾移动（`mediumRevision`）时自动降低/重置历史权重以消除体积光束拖影。
- [ ] **4.4 可配置 3D Storage Texture、RGB 彩色透射与散射光学厚度分离**
  - 将当前固定 `80×45×24` 2D Atlas 升级为真正可响应 `fog.tilePixels` 与 `fog.depthSlices`（如 `160×90×48`）的 3D 纹理；支持 `fog.transmittance = 'rgb'` 彩色吸收介质；分离总消光 $\tau_t$ 与散射光学厚度 $\tau_s$（`fog.scatterOpticalDepth`），确保**纯吸收无散射介质（$\sigma_s = 0$）下 FSSS 严格零模糊**。
- [ ] **4.5 论文导向版 `FSSS-B` 与透明发光散射源（M3–M4 · `T11`）**
  - 实现基于 Elek et al. 2013 点扩散函数推导的 `fsss.variant = 'paper_b'`，以及支持霓虹灯/发光粒子参与雾中多尺度光晕扩散的 `fsss.transparentSources`。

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

- [ ] **6.1 GBuffer 物理格式对齐方案 §4.3 合同（24 B/sample）**
  - 将当前 `4 × RGBA8Unorm`（16 B/sample）升级为：`G0 rgba8unorm`（BaseColor + Metallic）、`G1 rgba16float`（八面体编码视空间法线 + Roughness + Material ID/Flags）、`G2 rgba16float`（**未截断的线性 HDR Emissive** + Material AO）、`G3 rg16float`（真实浮点 UV 速度，解除 `±0.02` 截断范围）。
- [ ] **6.2 玻璃透射与屏幕空间折射（Transmission & Refraction · M4 · `A Beautiful Game` / `TransmissionTest`）**
  - 保存未雾化的 `ClearOpaqueHDR` 与深度快照，根据薄玻璃/体积厚度、IOR 与吸收系数计算屏幕折射路径，按正确物理顺序执行介质吸收与单次相机→表面雾化（杜绝背景双重雾化）。
- [ ] **6.3 水面渲染（Water · M4）**
  - 基于水底深度差 Beer-Lambert 彩色吸收、动态双层流动法线、Schlick Fresnel、SSR 联动及岸边软过渡。
- [ ] **6.4 皮肤次表面散射 `SkinDiffusion`（M4 · `T13`）**
  - 在 `P07b_DiffuseResolve` 之后、`P10_OpaqueCompose` 之前，按材质 Profile 对漫反射辐照度执行可分离双边扩散（保留未模糊的直接与间接高光，严禁跨非皮肤材质边界漏色），支持薄耳透射厚度图。
- [ ] **6.5 扩展 PBR 材质 Lobe、贴花与视差映射（M4–M5 · `ClearCoatTest`）**
  - **Clearcoat / Sheen / Anisotropy / Iridescence**：接入 glTF 扩展材质解析与多瓣 BRDF 求值；
  - **毛发卡（Hair Cards）**：Alpha-mask 双瓣（Kajiya-Kay / Marschner 近似）材质并接入 AVBOIT；
  - **深度投影贴花（`P03_Decal`）**：基于 Ping-Pong 读写修改 GBuffer 反照率/法线/粗糙度并标记 Reactive Mask；
  - **POM（Parallax Occlusion Mapping · M5）**：视线高度图步进、近似自阴影与正确前帧位移速度。

---

## 7. 动态几何运动合同与 GPU 驱动裁剪（M1 / M4 / M5 · `T07`）

- [ ] **7.1 完整动态几何逐像素运动向量（闭环 `motion_contract` · M1 / M4 · `T07`）**
  - **骨骼蒙皮（Skinned Mesh）**：为每个角色实例维护独立的前帧骨骼矩阵缓冲（接入 `Fox` 场景，验证两只共享材质但动画相位不同的 Fox 零速度串扰）；
  - **Morph Targets（`MorphStressTest`）**：绑定前帧形变权重与目标顶点位移计算逐顶点前帧裁剪坐标；
  - **InstancedMesh / BatchedMesh**：维护稳定实例身份槽位与前帧实例世界矩阵，处理实例生成/销毁时的 Reactive 重置。
- [ ] **7.2 GPU Culling、LOD 与 Indirect Draw（M5）**
  - Compute 视锥剔除 + 前帧重投影 `ConservativeHiZ` 遮挡剔除 + 距离 LOD 选择，通过 `drawIndirect` 驱动大场景（Bistro / San Miguel / 多角色 Fox）绘制，不依赖非标准 Mesh Shader。

---

## 8. 完整 TAA / TAAU、P16 后处理链与动态分辨率（M1–M5 · `T06` / `T14`）

- [ ] **8.1 完整 TAA / TAAU 时域抗锯齿与超分（M1 / M4 · `temporal_aa`）**
  - 将 Halton 子像素抖动正式注入主相机投影矩阵（唯一 `jitterOwner = 'temporal_output'`），在 `P15_TemporalOutput` 实现 Catmull-Rom 5-tap 历史锐化采样、YCoCg 色彩空间 3×3 方差裁剪（Variance Clipping）、Reactive / Disocclusion 掩码与子像素上采样（TAAU）。
- [ ] **8.2 `P16_Post` 场景线性域后处理特性模块（M1–M4 · `T14`）**
  - **Auto Exposure（`post.autoExposure`）**：Compute 亮度对数直方图统计 + 时间平滑眼适应，与固定 EV 补偿统一纳入曝光重缩放合同；
  - **Bloom（`post.bloom`）**：Karis 抗萤火虫 13-tap 降采样链 + Tent 滤波上采样，与 `P13_FSSS` 严格分离开关与调参；
  - **Depth of Field（`post.depthOfField`）**：基于物理弥散圆（CoC）的前后景分层散景模糊，支持结合 AVBOIT 光学深度；
  - **Motion Blur（`post.motionBlur`）**：基于 Tile 最大速度扩张（Tile Velocity Dilate）的 Jimenez 重建运动模糊，并向下一帧采样调度反馈运动/散景重要性。
- [ ] **8.3 三级分辨率解耦与动态分辨率缩放（M5 · `config.resolution.*`）**
  - 彻底打通 `resolution.{internal, output, devicePixelRatio, dynamic}`，解耦内部光栅尺寸（`renderSize`）、屏幕传输信号尺寸（`signalSize`）与画布输出尺寸（`displaySize`），切换尺度时平滑重采样历史纹理。

---

## 9. 基准对照管线与离线路径追踪质量门禁（M1–M5 · `§13` / `§15.3`）

- [ ] **9.1 Three.js 内置独立基线对照管线（Arm A `independent`）**
  - 在 `PipelineRegistry` 中新增基于 Three.js 官方 `SSGINode`、`SSRNode`、`TRAANode`（配 NDC↔UV 速度适配器）的独立效果管线，实现与 `deferred_screen_space` 同输入、同资产的公平 A/B/C/D 四臂对照。
- [ ] **9.2 确定性捕获模式、同屏分界线对比与完整 Benchmark 自动化**
  - 新增一等公民 `deterministicCapture` 模式（冻结 `jitterUV` 与 `frame` 随机种子但正常渲染，消除 `TEMPORAL_AB_NOISE_FLOOR`）；
  - HUD 增加实时可拖拽分屏对比滑块（Split-screen Wipe）；
  - 完整接线 `benchmark.{warmupFrames, historyPreRollFrames, measureStartFrame, captureFrames, repeats, ordering}`（支持 Cold / Warm 历史双模式与 ABBA 交错测速）。
- [ ] **9.3 离线路径追踪参考图与里程碑质量门禁闭环（解锁 `goSignal = true`）**
  - 使用 Blender Cycles / Mitsuba 按统一 glTF 材质与灯光合同生成 `T01–T15` 线性 HDR 参考图（`tools/reference/`），自动计算线性 SMAPE、固定 Tone-map 后 SSIM 与动态阶跃 90%/95% 收敛帧数，正式通过方案 §15.3 的 M1–M5 质量门禁。
