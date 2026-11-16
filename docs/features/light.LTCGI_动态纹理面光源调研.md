# 补充调研：`PiMaker/ltcgi` 实时面光源方案剖析与本仓库落地评估

> **调研对象**：[`PiMaker/ltcgi`](https://github.com/PiMaker/ltcgi)（`at.pimaker.ltcgi` v1.7.4，[官方文档 `ltcgi.dev`](https://ltcgi.dev)）  
> **一手源码核查范围**：`Shaders/LTCGI.cginc`、`Shaders/LTCGI_functions.cginc`、`Shaders/LTCGI_structs.cginc`、`Shaders/LTCGI_config.cginc`、`Shaders/LTCGI_uniform.cginc`、`Shaders/LTCGI_shadowmap.cginc`、`Shaders/LTCGI_Lit_URP.shader`、`Prefilter Blur/BlurPrefilter.shader`、`LightVolumes/LV_Apply.shader`、`Editor/LTCGI_Controller.cs`、`Editor/LTCGI_ControllerLOD.cs`、`Editor/LTCGI_Screen.cs`、`Editor/LTCGI_Emitter.cs`  
> **本仓库对照基线**：`docs/todo_features.md`、`docs/features/light.补充_场景光源类型方案调研.md`、`src/render/lighting/{brdf,lightShapes,cookieAtlas,airLightScatter,directLightLoop,lightTypes}.ts`

---

## 一、核心评估结论：是否值得新增 TODO？

**结论：值得新增一条聚焦高增量价值的 TODO（建议作为 `1.9`），但绝不能照搬其整套架构。**

1. **名实辨析——`LTCGI` 并非多跳全局光照（GI）算法**：
   - 尽管项目名为 `LTCGI`，其核心数学依然是 Eric Heitz et al. 2016 的 **线性变换余弦（LTC）单次多边形直接光积分**（源自 [`selfshadow/ltc_code`](https://github.com/selfshadow/ltc_code)）。之所以在 Unity / VRChat 社区被称为“GI”，是因为它将**实时视频大屏（`LTCGI_Screen`）与静态发光面（`LTCGI_Emitter`）**的彩色漫反射洗墙、粗糙度镜面反射以及 `VRCLightVolumes` 三维球谐体素注入打包成了即插即用方案，在视觉上替代了动态屏幕无法参与静态烘焙 GI 的缺口。
2. **本仓库已有（甚至更优）的部分——无需重复造轮子**：
   - **多光源扩展性与裁剪**：`LTCGI` 受限于 VRChat Udon 制服数组限制，硬编码 `MAX_SOURCES = 16`（移动端为 `1`）且靠 CPU 材质级掩码 `_Udon_LTCGI_Mask` 剔除；本仓库已有 `256` 灯 WebGPU Storage Buffer + `P04c_LightCull` 保守三维视锥分簇剔除。
   - **LUT 参数化与 Fresnel 精度**：`LTCGI` 使用按 $\theta / (\pi/2)$ 线性参数化的旧版 `256×256` 表，且 `lut2` 仅取单标量 `t2.x`（在 `LTCGI_Lit_URP.shader` 中被迫额外手写 `Pow4(1 - NdotV)` 近似 Fresnel）；本仓库已接入 `three@0.187.0` 标准 `sqrt(1 - NdotV)` 参数化 `64×64 RGBA16F` 双表与完整的 Stephen Hill 双项 Fresnel（$\mathbf{F}_0 t_2.x + (1 - \mathbf{F}_0) t_2.y$）。
   - **线/管状光源**：`LTCGI` 的实验性 `LTCGI_CYLINDER` 仅支持锁定世界 Y 轴的竖直圆柱幕布切面近似；本仓库 `ltcTubeLight` 已实现任意朝向的 Heitz & Hill 2017 解析余弦线积分。
   - **阴影体系**：`LTCGI` 依赖离线烘焙静态光照贴图通道（`UV2` + RGB 3 通道打包），与本仓库动态 glTF 场景及 `RenderGraph` 动态阴影路线冲突，**不应引入**。
3. **`LTCGI` 真正切中本仓库当前痛点与空白的三大核心增量（建议立项为 `1.9`）**：
   - **增量 A（修补当前 `quadCookie` 物理缺陷）**：本仓库当前 `src/render/lighting/lightShapes.ts` 中的 `quadCookie()` 直接在观察空间对 `(P - centre)` 做正交平面点乘求 UV，**完全未经过 LTC 逆矩阵 $M^{-1}$ 与反射波瓣变换**——导致光滑地面上根本无法映出立面屏幕/窗户的透视倒影，而是与视角无关的正交贴花。`LTCGI` 给出了极精炼的**余弦变换空间双三角形重心射线求交（`LTCGI_tri_ray`）**方案（免 `sqrt`、免 Gram-Schmidt 正交化，天然兼容斜四边形与三角形面光源 `isTri`）。
   - **增量 B（解决粗糙反射边缘切黑与拉丝伪影）**：当主反射射线落在屏幕 `[0, 1]` UV 之外时，宽 GGX 波瓣仍有部分覆盖屏幕。当前 `quadCookie` 用 `step` 硬裁 `[0, 1]` 会在粗糙地面切出生硬的矩形框，而普通 `ClampToEdge` 又会把最外圈像素拉成无限长亮条。`LTCGI` 通过 **内缩透明边界预过滤（Inset Border Padding，`uv * 0.75 + 0.125` + 预乘 Alpha 高斯金字塔）** 优雅消除了这两类边缘伪影。
   - **增量 C（补齐屏幕空间管线的“屏外发光屏幕”短板）**：本仓库 `cookieAtlas.ts` 目前仅支持启动时 CPU 生成的 4 张静态 8-bit 灰度图案。引入 `LTCGI` 式的 **实时动态纹理/视频屏幕面光源（HTML5 `<video>` / 动态 Canvas / RenderTarget + 按需 GPU 可分离高斯预过滤链）**，配合已有的 `FLAG_EMISSIVE_PROXY_COUPLED` 与 `P11a_Froxel` 空气散射采样，可在**发光大屏移出相机视口（SSR 与 SSILVB 彻底失明）时**，依然维持 360° 全空间无噪、能量连续的彩色地面倒影、漫反射溢色与同色体积雾！

---

## 二、`PiMaker/ltcgi` 一手源码关键机制深度拆解

### 2.1 余弦变换空间无 `sqrt` 纹理 UV 求交（`LTCGI_calculateUV` + `LTCGI_tri_ray`）

在 [`Shaders/LTCGI.cginc`（L85–L126）](https://github.com/PiMaker/ltcgi/blob/main/Shaders/LTCGI.cginc) 与 [`Shaders/LTCGI_functions.cginc`（L277–L318）](https://github.com/PiMaker/ltcgi/blob/main/Shaders/LTCGI_functions.cginc) 中，`LTCGI` 对带纹理四边形（或退化三角形 `isTri`）的采样流程如下：

1. **先变换至余弦空间，并在地平线裁剪前求 UV**：
   - Diffuse 使用正交基旋转矩阵 $M_{\text{diff}}^{-1} = [\mathbf{T}_1, \mathbf{T}_2, \mathbf{N}]^T$；
   - Specular 使用拟合逆矩阵复合旋转 $M_{\text{spec}}^{-1} = M_{\text{ltc}}^{-1} [\mathbf{T}_1, \mathbf{T}_2, \mathbf{N}]^T$；
   - 四边形顶点变换为 $\mathbf{L}_k = M^{-1}(\mathbf{P}_k - \mathbf{P}),\; k \in \{0,1,2,3\}$（若为三角形面光则令 $\mathbf{L}_2 = \mathbf{L}_1$）。
2. **用 Möller–Trumbore 重心求交替代 Gram-Schmidt 正交化**：
   - 在余弦空间中，着色点位于原点 $\mathbf{0}$，余弦分布峰值沿多边形平面法向 $\mathbf{RN} = (\mathbf{L}_1 - \mathbf{L}_0) \times (\mathbf{L}_3 - \mathbf{L}_0)$ 投射到平面垂足。
   - `LTCGI_calculateUV` 直接从原点沿方向 $\mathbf{RN}$ 对 $(\mathbf{L}_0, \mathbf{L}_2, \mathbf{L}_3)$ 与 $(\mathbf{L}_0, \mathbf{L}_1, \mathbf{L}_2)$ 做无距离裁剪的射线-三角形求交：
     \[
     \mathbf{p}_{\text{vec}} = \mathbf{RN} \times \mathbf{e}_{02},\quad \det = \mathbf{e}_{01} \cdot \mathbf{p}_{\text{vec}},\quad
     u = \frac{(-\mathbf{L}_0) \cdot \mathbf{p}_{\text{vec}}}{\det},\quad
     v = \frac{\mathbf{RN} \cdot ((-\mathbf{L}_0) \times \mathbf{e}_{01})}{\det}
     \]
   - **数学优势**：
     - 分子与分母均对 $\mathbf{RN}$ 呈一次齐次关系，$\mathbf{RN}$ 的模长与正负号在除法中精确约消，**全程零 `sqrt` / `normalize`**（约 15 条乘加指令）；
     - 线性变换 $M^{-1}$ 严格保持仿射重心坐标不变，因此余弦空间求出的重心坐标直接对应原世界空间多边形上的精确插值 UV，不仅适用于标准矩形，还天然支持任意平行四边形、梯形（透视矫正后）及 **3 顶点三角形面光源**。

### 2.2 变换空间模糊距离度量（附源码量纲缺陷修正！）

在 [`Shaders/LTCGI.cginc`（L109–L121）](https://github.com/PiMaker/ltcgi/blob/main/Shaders/LTCGI.cginc) 中，`LTCGI` 在余弦变换空间 $\mathbf{L}$ 上计算高光纹理预过滤层级：

```hlsl
float planeAreaSquared = dot(RN, RN);
float planeDistxPlaneArea = dot(RN, L[0]);
float d = abs(planeDistxPlaneArea) / planeAreaSquared;
d *= LTCGI_UV_BLUR_DISTANCE; // 默认 333
d = log(d) / log(3.0);
d = clamp(d, saturate(roughness * 5.75), 1000);
```

- **核心亮点**：由于 $\mathbf{L}_k$ 已经乘过 $M_{\text{spec}}^{-1}$，当表面趋近镜面（`roughness -> 0`）时，$M_{\text{spec}}^{-1}$ 会将多边形张角剧烈放大，使余弦空间面积 $A_{\text{ltc}} = \|\mathbf{RN}\| \to \infty$，从而 $d \to 0$，**自动采样最清晰的 `LOD0` 呈现锐利镜面反射**；而随着距离拉远或粗糙度增大，$A_{\text{ltc}}$ 缩小，$d$ 增大，平滑过渡至高阶模糊层。此外通过 `max(d, roughness * k)` 兜底，防止未预过滤的原始贴图 `LOD0` 在粗糙表面产生高频闪烁。
- **源码级排坑（本仓库实现时必须修正）**：
  - 检查量纲可知：若将场景与屏幕尺寸同步缩放 $\lambda$ 倍，则 $\mathbf{L}_k \propto \lambda \implies \mathbf{RN} \propto \lambda^2$，分子 $|\mathbf{RN}\cdot\mathbf{L}_0| = A_{\text{ltc}} d_\perp \propto \lambda^3$，而 `LTCGI` 的分母 `dot(RN, RN)` $= A_{\text{ltc}}^2 \propto \lambda^4$，导致其比值 $d = d_\perp / A_{\text{ltc}} \propto \lambda^{-1}$ **并非尺度不变**（10 米巨幕在 10 米外的模糊度被算成 1 米屏幕在 1 米外的 $1/10$，迫使作者引入经验常数 `LTCGI_UV_BLUR_DISTANCE = 333`）。
  - **正确无量纲公式**（对齐 Heitz 2016 §5 原式）：分母应取 $\|\mathbf{RN}\|^{3/2} = (\mathbf{RN}\cdot\mathbf{RN})^{3/4}$，即：
    \[
    \tilde{d}_{\text{ltc}} = \frac{|\mathbf{RN} \cdot \mathbf{L}_0|}{(\mathbf{RN} \cdot \mathbf{RN})^{3/4}} = \frac{d_\perp}{\sqrt{A_{\text{ltc}}}} \propto \lambda^0
    \]
    该式既保留了 `LTCGI` 在余弦变换空间同时耦合**距离 + 倾角 + GGX 粗糙度**的全部优点，又具备严格的物理无量纲尺度不变性！

### 2.3 内缩边界高斯预过滤链（`LTCGI_inset_uv` + `BlurPrefilter.shader`）

在 [`Shaders/LTCGI_functions.cginc`（L129–L253）](https://github.com/PiMaker/ltcgi/blob/main/Shaders/LTCGI_functions.cginc)、[`Prefilter Blur/BlurPrefilter.shader`](https://github.com/PiMaker/ltcgi/blob/main/Prefilter%20Blur/BlurPrefilter.shader) 与 [`Editor/LTCGI_ControllerLOD.cs`](https://github.com/PiMaker/ltcgi/blob/main/Editor/LTCGI_ControllerLOD.cs) 中：

- **问题背景**：余弦空间垂足射线 $\mathbf{RN}$ 只代表波瓣中心方向。当着色点位于屏幕反射边缘外侧时，`uv` 会落在 $[0, 1]^2$ 之外（例如 $u = -0.15$），但此时多边形立体角积分 `intensity` 依然大于 $0$。
  - 若像本仓库现有 `quadCookie` 那样乘以 `inside = step(0, u) * step(u, 1)`，粗糙地面高光会被一刀切出锐利矩形边界；
  - 若直接对原图做 `ClampToEdge` 采样，屏幕最外侧 1 像素的颜色会被无限拉长成刺眼条纹。
- **`LTCGI` 解法**：
  1. 在生成 `LOD1..LOD3` 预过滤纹理时，通过 `_InsetSample` 将原图 `[0, 1]` 缩放到中心 `[0.125, 0.875]` 区域（四周留出 `12.5%` 透明黑边，采样时按预乘 Alpha `rgb * a` 混合，并在外圈增大高斯核标准差 `_OutsideMult`）；
  2. 着色器采样 `LOD >= 1` 时，通过 `ruv = uv * 0.75 + 0.125` 映射回内缩坐标；若 `lod == 0` 但 `uv` 越出 `[0, 1]`，强制跳到预过滤的 `LOD1` 采样。
  3. 这样当反射视线滑出屏幕边缘时，采样到的预过滤颜色会自然平滑地向周围辐射均值过渡，完美匹配 LTC 立体角能量的自然衰减。

### 2.4 精确 16 分支地平线裁剪（`LTCGI_ClipQuadToHorizon`）

在 [`Shaders/LTCGI_functions.cginc`（L21–L125）](https://github.com/PiMaker/ltcgi/blob/main/Shaders/LTCGI_functions.cginc) 中，`LTCGI` 保留了 Heitz 2016 原版的 4-bit 掩码（`config = 0..15`）Sutherland-Hodgman 精确多边形 $z = 0$ 地平线裁剪（产出 `0` 或 `3..5` 个顶点，全在下半球时 `n == 0` 直接提前退出）。
- 相比本仓库 `brdf.ts` 当前使用的球冠近似 `clippedSphereFormFactor`（`(l² + f.z)/(l + 1)`），精确地平线裁剪在**超宽灯带或贴地大屏幕跨切平面（grazing horizon）**时无球冠近似误差与微弱漏光；在 WGSL 中无旧版 D3D11 FXC `[forcecase]` 编译器 Bug，可专门用于 3/4 顶点面光源路径。

### 2.5 三维光体积注入（`LightVolumes/LV_Apply.shader`）与静态烘焙（`LTCGI_shadowmap.cginc`）

- **`LV_Apply.shader`（值得借鉴思想）**：遍历 3D 体素网格，在每个体素世界坐标 `worldPos` 处以朝向屏幕中心的法线基调用 `LTCGI_Evaluate(diffuse=true)`（固定采最粗预过滤纹理 `LOD3`），将动态屏幕辐射注入 3D 体积的 `L0` 与一阶方向 `L1`。对应到本仓库，正是 **`P11a_Froxel`（`airLightScatter.ts`）与局部探针采样动态屏幕最粗预过滤 LOD**，让浓雾与环境探针随视频/动态屏幕同步变色。
- **`LTCGI_shadowmap.cginc`（明确摒弃）**：利用 Unity / Bakery 离线将最多 3 块静态屏幕的阴影烘焙进单张 Lightmap 的 R/G/B 通道并在运行时做双三次插值（`LTCGI_SampleTexture2DBicubicFilter`）。这完全是 VRChat 无实时自定义阴影 Pass 的妥协产物，不适用于本项目的动态 WebGPU 渲染器。

---

## 三、与本仓库当前实现（`src/render/lighting/`）逐项对比表

| 维度 | `PiMaker/ltcgi`（Unity / VRChat） | 本仓库当前状态（`ss` 2026-11-13） | 差距诊断与行动建议 |
|---|---|---|---|
| **光源容量与裁剪** | 最多 16 盏，CPU 逐 Mesh 掩码 | 256 盏 Storage Buffer + `P04c_LightCull` GPU 分簇（Opaque/Air 双表） | **本仓库大幅领先**，保持现有架构 |
| **LTC 查表与 Fresnel** | `acos` 参数化 `256²` EXR + 单通道幅值 | `three` r187 `64² RGBA16F`（`sqrt(1-NdotV)`）+ Hill 双项 Fresnel，每像素循环外仅采 1 次 | **本仓库更标准、带宽更省**，切勿混用 `LTCGI` 的 `acos` UV 公式 |
| **带纹理面片光 UV 映射** | 余弦空间 `Minv * Lw` 后做 `LTCGI_tri_ray` 双三角形重心求交 | `lightShapes.ts` `quadCookie()` 在观察空间直接 `dot(P - centre, right/up)` 正交投影 | **本仓库存在物理 Bug**（立面屏幕在地面无透视反射倒影），**强烈建议采用 `LTCGI_tri_ray` 修复** |
| **纹理面光模糊 LOD** | 变换空间 `abs(dot(RN,L0)) / dot(RN,RN)` + 粗糙度下界 | Diffuse 用世界空间 `d_perp/sqrt(A)`，Specular 仅用 `sqrt(roughness)`（与距离无关） | **建议融合升级**：改用余弦变换空间无量纲比 $\tilde{d}_{\text{ltc}} = \frac{|\mathbf{RN}\cdot\mathbf{L}_0|}{(\mathbf{RN}\cdot\mathbf{RN})^{3/4}}$ |
| **屏外 UV 边缘处理** | `uv * 0.75 + 0.125` 内缩透明黑边预过滤，边缘自然消融 | `step(0, u) * step(u, 1)` 硬裁剪（粗糙面切出硬框） | **强烈建议引入 Inset Border 预过滤** |
| **动态视频 / RT 屏幕光** | 原生支持实时视频纹理 + GPU 双通道高斯预过滤链 | `cookieAtlas.ts` 仅支持启动时 CPU 烘焙的 4 张静态 8-bit 灰度图 | **核心新增能力**：可补齐 SSR/SSILVB 屏外动态大屏照明与反射空白 |
| **三角形面光源（`isTri`）** | 原生兼容 3 顶点三角形与斜四边形 | 仅支持中心对称矩形 `(centre, right*hw, up*hh)` | 可低成本顺带支持或用于自发光三角网格分解 |
| **体积介质同色联动** | `LV_Apply.shader` 采 `LOD3` 注入 3D Light Volumes | `airLightScatter.ts` 已算面光立体角，但未乘屏幕预过滤纹理色（仅用纯色 `v2.rgb`） | **低成本高收益闭环**：在 `airLightScatter.ts` 采样最粗 LOD 染亮彩色体积雾 |
| **阴影方案** | 离线烘焙静态 `UV2` 3 通道 Lightmap | 实时 Shadow Atlas + PCSS + 屏幕接触阴影 | **不采纳 `LTCGI` 烘焙方案**，坚持动态阴影管线 |

---

## 四、建议新增的 `todo_features.md` 条目草案（建议编号 `1.9`）

建议在 `docs/todo_features.md` 第 1 章末尾新增 **`1.9`**（同时在 `1.8` 的 `t05_lighting_lab` 中增设一个动态彩屏展位作为端到端验证）：

```markdown
- [ ] **1.9 LTC 余弦空间真实纹理/动态视频屏幕面光源与体积联动（M3–M4 · 借鉴 [`PiMaker/ltcgi`](https://github.com/PiMaker/ltcgi)，详见 [《LTCGI 动态纹理面光源调研》](./features/light.LTCGI_动态纹理面光源调研.md)）**
  - **修正带纹理面片光余弦空间透视反射 UV（替换现有 `quadCookie` 正交投影）**：在 LTC 逆矩阵变换后的余弦空间 $\mathbf{L}_k = M^{-1}R^T(\mathbf{P}_k - \mathbf{P})$ 中（地平线裁剪前），沿平面法向 $\mathbf{RN} = (\mathbf{L}_1 - \mathbf{L}_0) \times (\mathbf{L}_3 - \mathbf{L}_0)$ 执行无 `sqrt` 双三角形重心射线求交（`LTCGI_tri_ray`，天然兼容任意斜四边形与退化三角形面光源），并按变换空间严格无量纲核尺度比 $\tilde{d}_{\text{ltc}} = \frac{|\mathbf{RN}\cdot\mathbf{L}_0|}{(\mathbf{RN}\cdot\mathbf{RN})^{3/4}}$（含粗糙度下界保护）驱动连续三线性 LOD，使光滑地面呈现清晰的立面屏幕透视倒影、随距离与粗糙度物理模糊。
  - **内缩透明边界预过滤（Inset Border Padding）与精确地平线裁剪**：为面光源纹理预过滤金字塔引入四周 `12.5%` 透明黑边内缩映射（`uv * 0.75 + 0.125` + 预乘 Alpha 边缘扩核模糊），根除主反射瓣滑出 `[0, 1]` 屏幕边界时的硬矩形截断黑框与 `ClampToEdge` 边缘拉丝；对 3/4 顶点面光源支持精确 16 分支 Sutherland-Hodgman $z=0$ 地平线裁剪（`ClipQuadToHorizon`）。
  - **实时动态屏幕/视频面光源 GPU 预过滤 Pass（`P04d_AreaLightPrefilter`）**：新增独立按需执行的 `RenderFeature`（仅在绑定的动态 Canvas / HTML5 `<video>` / RenderTarget 内容更新时派发），在 GPU 侧执行可分离高斯降采样生成 `LOD0..LOD3` `RGBA16F` 彩色预过滤链；与屏幕网格 `FLAG_EMISSIVE_PROXY_COUPLED` 联动，确保**即使动态大屏完全移出相机视锥（SSR / SSILVB 失明），地面倒影与全屋彩色漫反射依然连续无闪烁**。
  - **Froxel 体积雾同色散射联动**：在 `P11a_Froxel`（`airLightScatter.ts`）消费 `airIndicesRead` 计算面光源空气内散射时，对绑定纹理的面光源采样最粗预过滤层（`LOD3` 辐射均值），使屏幕前方的体积雾随动态画面同步染上对应色彩。
```

---

## 五、验证判据设计（对齐项目 §0.1 第 3 条铁律）

若落地上述 `1.9`，在 `tools/p2/verify-multi-light.mjs` 中应通过以下**有符号 GPU 数值回读 + 原始画布逐像素 A/B** 验收（严禁仅测配置开关非零差分）：

1. **立面彩屏镜面透视倒影方向性验证**：在 `t05_lighting_lab` 光滑地面（`roughness = 0.06`）正前方竖立左红右蓝双色面片光，回读地面左半侧与右半侧 `DirectSpecularRadiance`，断言左红（`R > 3 * B`）、右蓝（`B > 3 * R`），且随 `roughness: 0.06 -> 0.6` 横向红蓝过渡梯度单调变宽（证明 `Minv` 余弦空间求交与变换空间 LOD 生效，而非旧版 `inside = 0` 或正交印章）。
2. **屏外视锥鲁棒性验证（Camera Pitch Down）**：将相机俯视地面使动态彩屏网格 100% 移出视锥（`G2` 屏幕内自发光像素数为 `0`，SSR 命中率为 `0`），断言地面 `DirectDiffuseIrradiance` 与 `DirectSpecularRadiance` 仍保持与屏幕同色的非零辐射，且切换动态屏幕纹理帧（红 $\to$ 青）时 `DirectSpecularRadiance` 与 `FroxelInject` 通道符号精确翻转。
3. **边缘无硬框 / 无拉丝验证**：在 `roughness = 0.5` 地面测量屏幕反射外扩过渡带像素一阶差分，断言无 `step` 硬跳变阶跃且无边界单像素恒定拉丝。

---

## 六、参考资料与版权合规说明

1. **[PiMaker/ltcgi]** _pi_ (`@PiMaker`), [*LTCGI — Realtime Area Lighting for Unity/VRChat*](https://github.com/PiMaker/ltcgi) (v1.7.4, MIT License; `Shaders/LTCGI.cginc`, `Shaders/LTCGI_functions.cginc`, `Prefilter Blur/BlurPrefilter.shader`, `LightVolumes/LV_Apply.shader`). **合规提示**：若直接移植其改编自 `selfshadow/ltc_code` 的裁剪/求交代码片段，需在对应源码文件头保留 Eric Heitz et al. (2017) BSD-3 论文引用声明及 `_pi_` MIT 版权头（切勿引入其禁止商用的 `Propaganda/*.png` 图片资产）。
2. **[Heitz et al. 2016]** Eric Heitz, Jonathan Dupuy, Stephen Hill, David Neubelt, [*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*](https://eheitzresearch.wordpress.com/415-2/), ACM SIGGRAPH 2016 & [`selfshadow/ltc_code`](https://github.com/selfshadow/ltc_code) (`webgl/shaders/ltc/ltc.fs`).
