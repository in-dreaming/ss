# 补充调研：扩展场景光源类型与面片光（Area / Tube / Disk / Projector / Emissive Proxy）技术方案

> 用途：支撑 [`docs/todo_features.md`](../todo_features.md) **§1.7 更多场景光源类型支持** 与 **§1.8 多光源与全类型灯光实验室 Demo 场景** 的架构选型、数学契约、GPU 缓冲布局与资产管线落地。  
> 对齐管线：`deferred_screen_space`（4-MRT GBuffer + `P05` 直接光 + `P06` GI 源 + `SSILVB` + `SSR` + `P11` Froxel 体积雾 + `AVBOIT`）与 `forward_pbr_baseline` 双管线共享照明内核。

---

## 一、调研结论与选型总表

在实时 WebGPU 延迟渲染与统一屏幕空间全局光照管线中，除基础三类针孔/方向光源（Directional / Point / Spot）外，实际室内外场景（如 Blender Classroom 灯管、Bistro 招牌与橱窗灯箱、舞台射灯、建筑洗墙灯）还需要覆盖 **面片光（Quad / Polygon）**、**圆盘/椭圆光（Disk / Ellipse）**、**管状/胶囊线光（Tube / Line）**、**球体光（Sphere）**、**投影图案灯（Projector / Cookie / Gobo）**、**IES 光域网灯** 以及 **自发光网格代理灯（Emissive Mesh Proxy）**。

结合一手文献与当前仓库已依赖的 `three@0.187.0` 内置资产，推荐采用 **“共享双纹理拟合 LTC 为核心、解析立体角服务体积雾、自发光按屏幕立体角双轨分流”** 的统一技术路线：

| 光源类型 | 推荐直接光算法（Diffuse + Specular） | 簇裁剪包围体（`lightClusters.ts`） | 阴影策略 | Froxel 体积雾策略（`airIndicesRead`） |
|---|---|---|---|---|
| **矩形 / 多边形面片光（Rect / Quad）** | **拟合双表 LTC**（Heitz et al. 2016，`ltc_1` + `ltc_2` 同时求值 Specular 与 Diffuse，支持单/双面与发射率贴图预过滤） | 带单面半空间剔除的膨胀 OBB | 代表性广角透视 Shadow Atlas + 各向异性 PCSS + 屏幕接触阴影 | 钳制最近点立体角近似 \(\Omega_{\text{approx}}\)（免 LTC 矩阵查表） |
| **圆盘 / 椭圆面片光（Disk / Ellipse）** | **LTC 椭圆锥三次特征根解析积分**（Heitz & Hill 2017 `ltc_disk`），共用同一套 `ltc_1` / `ltc_2` | 同上（半轴 \(a, b\) 膨胀 OBB） | 同上 | 同上（面积 \(A = \pi a b\)） |
| **管状 / 胶囊体线光（Tube / Capsule）** | **LTC 解析线积分 + 圆柱截面雅可比宽度因子**（Heitz & Hill 2017 `ltc_line`），彻底规避 Karis MRP 地面反射翻转折痕 | 膨胀胶囊体（Capsule：线段 \([P_0, P_1]\) + \(R_{\text{range}} + r\)） | 双抛物面 / Cubemap 或屏幕空间沿线段随机接触阴影 | 线段最近点反正切闭式积分（~20 ALU） |
| **球体光（Sphere Light）** | **Karis Sphere MRP 能量重归一化**（高光）+ 跨地平线球冠可见立体角修正（漫反射） | 球体（\(R_{\text{range}} + r_{\text{sphere}}\)） | 四面体 / 八面体点阴影 + 源半径 PCSS | 软化分母点散射 \(\frac{I}{d^2 + r^2}\) |
| **投影图案灯（Projector / Gobo / Cookie）** | 透视视锥 / 正交盒 UV 投影 + **粗糙度与传播距离双波瓣 Mip 调制** | 视锥六面体（Frustum）或紧凑外接 OBB | 复用同一视锥 Spot Shadow Atlas | 固定高 Mip（Mip 2–3）采样防体素摩尔纹 |
| **半球补光（Hemisphere Fill）** | 法线天顶插值 \(\operatorname{mix}(C_{\text{ground}}, C_{\text{sky}}, 0.5 N_w\cdot d + 0.5) \times \text{AO}\) | 全局无裁剪（与主平行光同级） | 仅乘 `AOFilteredDepth.a` | 全局高度雾环境散射基底 |
| **小尺寸高亮自发光网格（Emissive Proxy）** | 绑定上述解析面/管/点代理灯算无噪直接光；通过 GBuffer 标志抑制 `P06_Source` 直接自发光注入以防 GI 萤火虫与双重计费 | 随代理灯类型 | 随代理灯类型 | 随代理灯类型 |

---

## 二、仓库现有照明原型代码诊断（必须优先修正的物理与工程缺口）

审查仓库当前 `src/render/lighting/`（`lightTypes.ts`、`lightLuts.ts`、`brdf.ts`、`directLightLoop.ts`、`lightClusters.ts`）与 `node_modules/three`（r187）源码后，定位出进入 §1.7 开发前必须对齐的四处关键事实：

1. **现有 `rect` 面片光缺少 LTC 镜面高光，且存在距离与余弦双重衰减 bug**：
   - 在 `src/render/lighting/directLightLoop.ts:137-149` 中，`ltcRectLight` 仅替换了 `brdf.diffuse`，而 **`specular` 仍然直接累加针孔点光源的 `brdf.specular`**（导致宽大矩形灯板在光滑金属/地面上只产生一个针尖状圆点高光，而非拉长的矩形面高光）。
   - 更严重的是，多边形立体角余弦积分 `form` **本身在几何上已经精确包含了随距离的 \(1/d^2\) 衰减与接收面余弦投影 \(\langle N \cdot L \rangle\)**；但现有代码在传入 `ltcRadiance` 时先乘了一次 `attenuation`（含 `1/d^2`），又在 `brdf.ts:180` 末尾再乘了一次 `max(args.NdotL, 0)`，造成 **\(1/d^4\) 过快衰减与 \(\cos^2\theta\) 能量塌缩**（且当接收点位于大灯板边缘正下方而法线斜向灯板中心背侧时，会被中心点 `NdotL == 0` 错误整块切黑）。
2. **`three@0.187.0` 已内置完整的 Heitz 2016 官方拟合双表，无需手写近似 LUT**：
   - 当前 `src/render/lighting/lightLuts.ts` 使用手工拼凑的对角缩放公式生成 8-bit 单张纹理。
   - 实际上仓库已安装的 `three/examples/jsm/lights/RectAreaLightTexturesLib.js` 直接内置了 Heitz et al. 2016 预拟合的 `LTC_FLOAT_1`、`LTC_FLOAT_2`、`LTC_HALF_1`、`LTC_HALF_2`（64×64 双纹理数据），且 `three/src/nodes/functions/BSDF/LTC.js` 给出了无分支有理多项式边积分与解析球冠地平线裁剪公式，可直接提取接入自定义 Deferred / Forward 循环。
3. **现有 `lightClusters.ts` 对所有非平行光一律按以 `v0.xyz` 为球心、`range` 为半径的球体裁剪**：
   - 对于窄锥角聚光灯浪费了 4–16 倍簇槽位；对于单面发光大灯板未剔除灯背半空间（浪费 50% 簇）；对于长灯管（如 4 m 荧光灯管，`halfLength` 接近 `range`），若 `range` 从中心算则会截断灯管两端，若把 `range` 放大又会污染整层楼的簇列表。
4. **现有 `LIGHT_STRIDE = 8`（`8 × vec4 = 128 B/灯`）存储缓冲容量充裕，可零扩容承载全部新光源**：
   - `v0..v6` 已有完备的正交局部标架（`positionView`、`axisView`、`rightView`、`upView`），`v7` 完全空置，无需扩大 `LIGHT_STRIDE` 即可原位支持 Disk、Tube、Sphere、Projector Cookie 与 Textured Quad。

---

## 三、各类扩展场景光源核心算法与公式细节

### 3.1 矩形与多边形面片光（Quad / Polygonal Area Light）与带纹理面片光

**一手信源**：
- Eric Heitz, Jonathan Dupuy, Stephen Hill, David Neubelt, [*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*](https://eheitzresearch.wordpress.com/415-2/), ACM SIGGRAPH 2016；官方源码 [`selfshadow/ltc_code`](https://github.com/selfshadow/ltc_code)（重归一化提交 [`5c0770b`](https://github.com/selfshadow/ltc_code/commit/5c0770b74114b5dd38e9dae1b93f8486af7eac1b)）。
- Three.js r187 实现：`node_modules/three/src/nodes/functions/BSDF/LTC.js` 与 `PhysicalLightingModel.js`。

#### （1）标准 `64×64` 双纹理 `HalfFloat` 布局与矩阵重建
按 `selfshadow/ltc_code` 生产标准（\(M^{-1}_{11} = 1\) 归一化），两张 `64×64 RGBA16F` 纹理（总计仅 `64 KiB` VRAM，`LinearFilter` + `ClampToEdgeWrapping`）采用相同参数化：
\[
\mathbf{uv} = \begin{bmatrix} \text{roughness} \\ \sqrt{1 - \operatorname{saturate}(\mathbf{N}\cdot\mathbf{V})} \end{bmatrix} \cdot \frac{63}{64} + \frac{0.5}{64}
\]
（注：拟合表中横轴直接对应感知粗糙度 `roughness`，即 GGX \(\alpha = \text{roughness}^2\) 的平方根）：
- **`ltc_1`（逆变换矩阵 4 非零元）**：`t1 = sample(ltc_1, uv)`，在列主序 WGSL `mat3x3f(col0, col1, col2)` 中重建：
  \[
  M^{-1} = \begin{bmatrix} t_1.x & 0 & t_1.z \\ 0 & 1 & 0 \\ t_1.y & 0 & t_1.w \end{bmatrix}
  \]
- **`ltc_2`（GGX 范数、Fresnel 与球冠裁剪表）**：`t2 = sample(ltc_2, uv)`，`t2.x` 为微表面可见法线积分范数，`t2.y` 为 Schlick Fresnel 项。镜面反射率权重（Stephen Hill [SIGGRAPH 2016 LTC Fresnel](https://blog.selfshadow.com/publications/s2016-advances/s2016_ltc_fresnel.pdf)）：
  \[
  \mathbf{W}_{\text{spec}} = \mathbf{F}_0 \cdot t_2.x + (\mathbf{F}_{90} - \mathbf{F}_0) \cdot t_2.y
  \]
- **多灯循环预取优化**：`uv`、`M^{-1}` 与 \(\mathbf{W}_{\text{spec}}\) **仅依赖接收点表面（\(\mathbf{N}, \mathbf{V}, \text{roughness}, \mathbf{F}_0\)），与具体光源无关**！因此在 `directLightLoop.ts` 进入 `clusters.forEachLight(...)` 循环前**每像素只需采样 1 次 `ltc_1` 和 1 次 `ltc_2`**，循环内无论命中多少盏 Rect / Disk / Tube 面光源，Specular LUT 纹理带宽均为 **0 次额外采样**。

#### （2）无 `acos` 有理多项式边积分与地平线裁剪
围绕表面法线构建正交局部基 \(\mathbf{T}_1 = \operatorname{normalize}(\mathbf{V} - \mathbf{N}(\mathbf{V}\cdot\mathbf{N}))\)，\(\mathbf{T}_2 = \mathbf{N} \times \mathbf{T}_1\)（需与顶点绕序匹配），将矩形四角点 \(\mathbf{p}_0..\mathbf{p}_3\) 变换至余弦空间并投影至单位球面：\(\mathbf{v}_i = \operatorname{normalize}(M^{-1} R^T (\mathbf{p}_i - \mathbf{P}))\)（Diffuse 令 \(M^{-1} = I\)）。

对每条有向球面边 \((\mathbf{v}_1, \mathbf{v}_2)\)，用三次有理分式替代 `acos(x) / sin(acos(x)) / (2π)`（相对误差 \(< 10^{-3}\)，完全消除反三角函数与共线除零奇点）：
\[
x = \mathbf{v}_1 \cdot \mathbf{v}_2,\quad y = |x|,\quad v(y) = \frac{0.8543985 + (0.4965155 + 0.0145206\,y)y}{3.4175940 + (4.1616724 + y)y}
\]
\[
\mathbf{E}_{\text{edge}}(\mathbf{v}_1, \mathbf{v}_2) = (\mathbf{v}_1 \times \mathbf{v}_2) \cdot \begin{cases} v(y), & x > 0 \\ \frac{1}{2\sqrt{\max(1 - x^2, 10^{-7})}} - v(y), & x \le 0 \end{cases}
\]
累加四条边得向量形状因子 \(\mathbf{F} = \sum_{i=0}^3 \mathbf{E}_{\text{edge}}(\mathbf{v}_i, \mathbf{v}_{(i+1)\bmod 4})\)：
- **单/双面判定**：设灯面法向 \(\mathbf{n}_l = (\mathbf{p}_1 - \mathbf{p}_0) \times (\mathbf{p}_3 - \mathbf{p}_0)\)。若 `!twoSided && dot(P - p0, nl) <= 0` 直接跳过；若 `twoSided && dot(P - p0, nl) < 0` 则反转 \(\mathbf{F} \leftarrow -\mathbf{F}\)。
- **无分支球冠地平线裁剪**：采用 Stephen Hill 闭式近似（Three.js `LTC_ClippedSphereFormFactor` 同款）：
  \[
  \ell = \|\mathbf{F}\|,\qquad E_{\text{clipped}} = \max\!\left(\frac{\ell^2 + F_z}{\ell + 1},\; 0\right)
  \]
  或查 `ltc_2.a` 球冠表。最终辐射出射度为 \(\mathbf{L}_{\text{out}} = \mathbf{L}_{\text{emit}} \cdot W_{\text{window}}(d_{\text{closest}}, R_{\text{range}}) \cdot \big[\mathbf{k}_D E_{\text{diff}} + \mathbf{W}_{\text{spec}} E_{\text{spec}}\big]\)（**严禁再乘 `1/d^2` 或 `NdotL`**；注意 \(E_{\text{edge}}\) 已含 \(\frac{1}{2\pi}\)，对单位半球积分上限为 `1.0`，故漫反射项直接乘反照率 \(\boldsymbol{\rho}_d = \text{albedo}\cdot(1-\text{metallic})\cdot(1-\mathbf{F}_0)\)，无需再除 \(\pi\)！）。

#### （3）带纹理面片光（Textured Quad Area Light：LED 屏幕、软灯箱、百叶窗面光）
依据 Heitz et al. 2016 §5，在变换后的余弦空间（Diffuse 与 Specular 各自拥有不同的 \(M^{-1}\)，故高光会随粗糙度自动变模糊而近处漫反射自然柔和）：
1. 求主能量向量 \(\mathbf{F}\) 与变换后多边形平面（边 \(\mathbf{e}_1 = \mathbf{L}_1 - \mathbf{L}_0,\; \mathbf{e}_2 = \mathbf{L}_3 - \mathbf{L}_0,\; \mathbf{n}_p = \mathbf{e}_1 \times \mathbf{e}_2\)）的交点 \(\mathbf{p}_{\text{isec}}\)；
2. 经 Gram-Schmidt 正交化消除 \(M^{-1}\) 造成的切变，反解矩形面上的归一化 \((u, v) \in [0, 1]^2\)；
3. 按无量纲核尺度比 \(\tilde{d} = \frac{|\mathbf{L}_0 \cdot \mathbf{n}_p|}{\|\mathbf{n}_p\|^{3/2}} = \frac{d_\perp}{\sqrt{A}}\) 计算预过滤高斯 Mip 层级 \(\text{lod} = \max\big(0, \log_2(W_{\text{tex}} \cdot \tilde{d})\big)\)，采样带边缘 Clamp 的发射率贴图阵列乘入对应波瓣。

---

### 3.2 圆盘与椭圆面片光（Disk / Ellipse Light）

**一手信源**：Eric Heitz, Stephen Hill, [*Real-Time Line- and Disk-Light Shading with Linearly Transformed Cosines*](https://github.com/selfshadow/ltc_code/blob/master/webgl/shaders/ltc/ltc_disk.fs), ACM SIGGRAPH 2017 Courses。

天花板筒灯、车灯、聚光灯发光口在几何上是圆盘而非矩形。圆盘在余弦空间经 \(M^{-1} R^T\) 线性变换后成为三维空间中任意朝向的椭圆（中心 \(\mathbf{C}\)，共轭半轴 \(\mathbf{V}_1, \mathbf{V}_2\)）：
1. 通过 \(2\times 2\) Gram 矩阵解析特征分解将共轭半轴正交化为主轴单位向量 \(\hat{\mathbf{V}}_1, \hat{\mathbf{V}}_2\) 与法向 \(\hat{\mathbf{V}}_3 = \hat{\mathbf{V}}_1 \times \hat{\mathbf{V}}_2\)；
2. 构造以着色点原点为顶点的椭圆锥二次型，用数值稳健的 Blinn 三次多项式求根器解出三个实特征值 \(e_1 \le e_2 < 0 < e_3\)；
3. 等效正对椭圆半轴为 \(L_1 = \sqrt{-e_2/e_3},\; L_2 = \sqrt{-e_2/e_1}\)，未裁剪余弦形状因子具有精确闭式解：
   \[
   F_{\text{ellipse}} = \frac{L_1 L_2}{\sqrt{(1 + L_1^2)(1 + L_2^2)}}
   \]
4. 结合主能量方向套用球冠地平线裁剪公式，100% 复用 `ltc_1` / `ltc_2` 表，无需任何新增 LUT。

---

### 3.3 管状 / 胶囊体线光源（Tube / Capsule Light）与球体光源（Sphere Light）

**一手信源**：
- Eric Heitz, Stephen Hill, [*Linear-Light Shading with Linearly Transformed Cosines*](https://hal.science/hal-02155101), GPU Zen 2017（[`ltc_line.fs`](https://github.com/selfshadow/ltc_code/blob/master/webgl/shaders/ltc/ltc_line.fs)）。
- Brian Karis, [*Real Shading in Unreal Engine 4*](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf), ACM SIGGRAPH 2013 Course Notes。

#### （1）为什么管状灯选 Heitz 2017 LTC 解析线积分而非 Karis MRP？
UE4 早期使用的代表点法（Karis MRP）将反射半射线 \(\mathbf{R}\) 当作双向无限直线求与灯管线段最近点：当平面上 \(\mathbf{R}\) 从朝向灯管扫过平行临界角转为背离灯管时，最近点参数 \(t \in [0, 1]\) 会从一端瞬间跳变到另一端，在地面高光上留下刺眼的硬折线；且在高粗糙度与跨地平线时严重失真。

采用 **Heitz 2017 LTC 解析线积分** 可彻底根除上述伪影（仅约 55 ALU）：
1. 将线段两端变换至余弦空间 \(\mathbf{p}_{1o} = M^{-1}R^T(\mathbf{P}_1 - \mathbf{P}),\; \mathbf{p}_{2o} = M^{-1}R^T(\mathbf{P}_2 - \mathbf{P})\)，并对 \(z = 0\) 地平线做精确线性截断；
2. 设单位切向 \(\boldsymbol{\omega}_t = \operatorname{normalize}(\mathbf{p}_{2o} - \mathbf{p}_{1o})\)，\(l_1 = \mathbf{p}_{1o}\cdot\boldsymbol{\omega}_t,\; l_2 = \mathbf{p}_{2o}\cdot\boldsymbol{\omega}_t\)，原点到直线正交垂足 \(\mathbf{p}_o = \mathbf{p}_{1o} - l_1\boldsymbol{\omega}_t\)，垂距 \(d = \|\mathbf{p}_o\|\)，原函数闭式解为：
   \[
   F_{p_o}(d, l) = \frac{l}{d(d^2 + l^2)} + \frac{\arctan(l/d)}{d^2},\qquad
   F_{\omega_t}(d, l) = \frac{l^2}{d(d^2 + l^2)}
   \]
   \[
   I_{\text{line}}(\mathbf{p}_{1o}, \mathbf{p}_{2o}) = \frac{1}{\pi}\Big[\big(F_{p_o}(d, l_2) - F_{p_o}(d, l_1)\big)p_{o,z} + \big(F_{\omega_t}(d, l_2) - F_{\omega_t}(d, l_1)\big)\omega_{t,z}\Big]
   \]
3. 乘以有限灯管半径 \(r_{\text{tube}}\) 在逆变换下的截面宽度雅可比因子 \(w = \frac{1}{\|M^T \operatorname{normalize}(\mathbf{p}_1 \times \mathbf{p}_2)\|}\)，并用 \(\min(1.0, r_{\text{tube}} \cdot w \cdot I_{\text{line}})\) 钳制贴脸立体角上界（可选叠加两端小圆盘端盖）。

#### （2）球体光源（Sphere Light）
球体具有旋转对称性，不存在线段方向翻转问题：
- **Specular**：采用 Karis Sphere MRP，反射射线最近点 \(\mathbf{L}_{\text{MRP}} = \mathbf{L} + \big((\mathbf{L}\cdot\mathbf{R})\mathbf{R} - \mathbf{L}\big)\operatorname{saturate}\!\left(\frac{r}{\|\mathbf{c}_{\text{ray}}\|}\right)\)，配合 2D GGX 粗糙度展宽能量归一化 \(\alpha' = \operatorname{saturate}\!\left(\alpha + \frac{r}{2\|\mathbf{L}\|}\right)\)，将 GGX \(D\) 项乘以 \((\alpha / \alpha')^2\)；
- **Diffuse**：球完全位于切平面上方时辐照度与点光源严格一致（仅用 \(\max(d, r)\) 消除零距离奇点）；跨切平面时用球冠地平线包裹公式平滑过渡，消除点光源硬明暗界线。

---

### 3.4 投影图案灯（Projector / Cookie / Gobo）与升级版 2D IES

**一手信源**：
- Three.js r187 `ProjectorLightNode.js` 与 `IESSpotLightNode.js`。
- Google [Filament PBR §5.2.3 *Photometric lights*](https://google.github.io/filament/Filament.html)；Khronos [`EXT_lights_ies`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Vendor/EXT_lights_ies/README.md)。
- Unity HDRP [PR #3578 *Area & Spot Cookie Roughness Mip Filtering*](https://github.com/Unity-Technologies/Graphics/pull/3578)。

1. **Projector / Cookie 投影灯**：
   - 支持 **透视视锥投影**（舞台图案灯、车头灯、幻灯机、窗户百叶窗光束）与 **正交盒投影**（局部树冠斑驳光影、云影滚动）。
   - 无需在 `LightDatabase` 中额外存储 `4×4` 矩阵：直接利用 `PackedLightView` 已有的 `(positionView, axisView, rightView, upView, cosOuter, aspect)` 在片元内做 3 次视空间点乘即可重建投影平面 UV 与正前方判定（`z_local > 0`），并用有符号矩形距离 `sdBox`（参考 `ProjectorLightNode.js:9-15`）结合 `penumbra` 实现柔和视锥边框。
   - **双波瓣粗糙度 Mip 调制**：Cookie 纹理数组预生成高斯 Mip 链；Diffuse 采样低 Mip（仅随光源物理孔径 `sourceRadius / d` 轻微柔化），Specular 按 \(\text{lod}_{\text{spec}} = \sqrt{\text{roughness}} \cdot N_{\text{mips}}\) 采样对应模糊层级，保证高粗糙度地面反射的投影光斑符合物理微表面卷积且无闪烁。
2. **ANSI/IES LM-63 真实解析器与 `2d_array` 升级**：
   - 新增离线/运行时 LM-63（`LM-63-95/02/19` Type C 与 Type B）文本解析器，自动展开对称扇区（`0°` 轴对称、`[0°, 90°]` 四象限对称、`[0°, 180°]` 双面对称）。
   - 将当前水平拼接的 `512×64` 单张图集升级为 `256×128×N` `DataArrayTexture`（`HalfFloatType` 或归一化峰值 `UnsignedByteType` + 标量峰值乘子）：极角 \(u \in [0, 1]\) 设为 `ClampToEdgeWrapping`，方位角 \(v \in [0, 1)\) 设为 `RepeatWrapping`，根除水平拼接图集在方位角 \(0 / 2\pi\) 接缝处的跨槽位渗色问题。
   - 同时支持 **Unmasked（原始坎德拉峰值）** 与 **Masked（Filament 球面立体角积分 \(\Omega_{\text{IES}} = \iint \Psi\sin\theta\,d\theta d\phi\) 功率守恒流明归一化）** 两种模式，并允许在面片光最近代表方向上叠加 IES 作为挡光板（Barn Doors）方向包络。

---

### 3.5 自发光网格（Emissive Mesh）与解析光源的混合分工契约

在本项目的 `GBuffer -> P06_Source -> P07a_Transport (SSILVB) + P08_Specular (SSR)` 屏幕空间架构中，必须严格界定自发光几何体与解析面光源的边界：

1. **大立体角温和发光面**（如 `T01` 背墙大发光板、大面积天窗）：屏幕射线命中率高，直接走 `G2.rgb (FP16 HDR Emissive) -> P06_Source -> SSILVB` 与 `P07c -> SSR`，天然具备屏幕空间精细几何遮挡与纹理溢色。
2. **小立体角高亮发光体**（灯丝、LED 灯带、细灯管、射灯内壁，面积 \(A\) 极小而表面亮度 \(L_e = \Phi / (\pi A)\) 极高）：若直接放入 `P06_Source` 供 12-tap 屏幕采样，必将引发严重的蒙特卡洛方差爆炸（萤火虫噪斑）并在移出视口瞬间导致全屋熄灯。
3. **混合代理规则（防双重计费铁律）**：
   - 在场景 Cooking 或加载阶段，对此类灯具网格绑定对应的解析代理光源（`rect` / `disk` / `tube` / `sphere` / `spot`）；
   - 同时在该网格的材质 `flags`（写入 `G3.b` / `G1.w`）中置位 **`FLAG_EMISSIVE_PROXY_COUPLED`**：
     - **相机直视与最终合成（`P10_OpaqueCompose`）**：保留完整 `G2.rgb` 视觉自发光，使灯管本体依然明亮并可触发后续 Bloom；
     - **GI 源构建（`P06_Source`）**：**将 `G2.rgb` 乘 `0` 屏蔽**！该灯具的能量改由解析代理灯在 `P05_Direct` 无噪照亮周围墙面/地面后，通过周围表面的漫反射出射辐射 \(\frac{\rho_d}{\pi}E_{\text{direct}}\) 平滑进入 `P06_Source` 参与二次 GI 传输，实现 **零噪点直接光 + 稳定间接反弹 + 严格无双重计费**。

---

## 四、物理光度学单位、裁剪、阴影与体积雾端到端契约

### 4.1 统一物理单位换算表（CPU 侧折算为着色器线性 Nit / Lux / Candela）

参照 [Lagarde & de Rousiers (SIGGRAPH 2014)](https://seblagarde.wordpress.com/2015/07/14/siggraph-2014-moving-frostbite-to-physically-based-rendering/) 与 [Filament §5.1](https://google.github.io/filament/Filament.html)，支持场景按物理单位配置并在 `LightDatabase.update()` 统一折算：

- **Directional**：输入法向照度 \(E_\perp\;[\text{lx} = \text{lm/m}^2]\)，直接传入着色器。
- **Point**：输入光通量 \(\Phi\;[\text{lm}] \implies I = \frac{\Phi}{4\pi}\;[\text{cd}]\)（若来自 glTF `KHR_lights_punctual`，原值已是 \(\text{cd}\)，直传不除 \(4\pi\)）。
- **Spot**：默认遮光罩解耦模型 \(I = \frac{\Phi}{\pi}\)（调锥角不改变中心曝光），可选聚光反光杯守恒模型 \(I = \frac{\Phi}{2\pi(1 - \cos\theta_{\text{out}})}\)。
- **Rect（宽 \(w\) 高 \(h\)）**：输入光通量 \(\Phi\;[\text{lm}]\) 或表面亮度 \(L\;[\text{nt} = \text{cd/m}^2]\)，单面 \(L = \frac{\Phi}{\pi w h}\)，双面 \(L = \frac{\Phi}{2\pi w h}\)。
- **Disk / Ellipse（半轴 \(a, b\)）**：单面 \(L = \frac{\Phi}{\pi^2 a b}\)，双面 \(L = \frac{\Phi}{2\pi^2 a b}\)。
- **Tube（长 \(l\) 半径 \(r\)）**：圆柱侧面 \(L = \frac{\Phi}{2\pi^2 r l}\)（远场 \(d \gg l, r\) 自动连续退化为 \(\frac{\Phi}{4\pi d^2}\) 点光源）。
- **Sphere（半径 \(r\)）**：表面亮度 \(L = \frac{\Phi}{4\pi^2 r^2}\)，远场发光强度 \(I = \frac{\Phi}{4\pi}\)。
- **面光源距离截断窗**：统一使用着色点到光源几何体**最近点距离** \(d_{\text{closest}}\) 计算无量纲平滑窗 \(W_{\text{window}} = \operatorname{saturate}\big(1 - (d_{\text{closest}}/R_{\text{range}})^4\big)^2\)，绝不重复除 \(d^2\)。

### 4.2 `LightDatabase`（`8 × vec4 = 128 B/灯`）零扩容槽位分配

在不改动 `src/render/lighting/lightTypes.ts` 中 `LIGHT_STRIDE = 8` 的前提下，全部光源统一编码如下：

| 槽位 | `x` | `y` | `z` | `w` |
|---|---|---|---|---|
| **`v0`** | `positionView.x` | `positionView.y` | `positionView.z` | `typeCode`（`0` dir, `1` point, `2` spot, `3` rect, `4` disk, `5` sphere, `6` tube, `7` hemisphere） |
| **`v1`** | `axisView.x` | `axisView.y` | `axisView.z` | `range`（米） |
| **`v2`** | `color.r` | `color.g` | `color.b` | `effectiveIntensity`（已按物理单位折算为 `lx` / `cd` / `nt`） |
| **`v3`** | `cosOuter`（或半球地面色 R） | `cosInner`（或地面色 G） | `sourceRadius`（球/管半径或地面色 B） | `shadowSlot`（Atlas 槽号，无阴影 `-1`） |
| **`v4`** | `rightView.x`（管状灯存轴切向 `tangentView.x`） | `rightView.y` | `rightView.z` | `halfWidth`（Rect 半宽 / Disk 半长轴 \(a\) / Tube 半长 \(l/2\)） |
| **`v5`** | `upView.x` | `upView.y` | `upView.z` | `halfHeight`（Rect 半高 / Disk 半短轴 \(b\)） |
| **`v6`** | `iesProfileId`（无则 `-1`） | `iesScale` | `angularRadius` | `flags`（位域：`TWO_SIDED=1`, `HAS_COOKIE=2`, `COOKIE_ORTHO=4`） |
| **`v7`** | `cookieTexIndex`（无则 `-1`） | `cookieMaxMip` | `cookieAspect` | `penumbraSoftness` |

### 4.3 glTF 2.0 / Blender / OpenUSD 场景光源导入规范（2025–2026 生态对齐）

1. **[`KHR_lights_punctual`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md)**（Khronos 正式批准标准）：原生解析 `directional`（lx）、`point`（cd）、`spot`（cd，`innerConeAngle` / `outerConeAngle`），同时在 `tools/cook/blender-fbx-to-gltf.py` 中开启 `export_lights=True` 提取原始场景灯光。
2. **[`EXT_lights_ies`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Vendor/EXT_lights_ies/README.md)**（Khronos 正式多厂商扩展，[PR #2200](https://github.com/KhronosGroup/glTF/pull/2200)）：原生解析 `.ies` URI 或 GLB `bufferView`（`application/x-ies-lm-63`）及节点 `multiplier`、`color`。
3. **[`EXT_lights_area`](https://github.com/KhronosGroup/glTF/pull/2525)**（2025–2026 活跃多引擎草案，Babylon.js / luma.gl 已落地；取代已关闭的旧 PR #1948）：原生支持 `"type": "rect" | "disk"`、`intensity`（单位 Nits）、`size`（高度或直径）、`rect.aspect`（宽高比）与 `range`。
4. **Blender `AREA` / OpenUSD `UsdLux` 扩展桥接**：针对官方 `glTF-Blender-IO` 尚未导出的 `Tube / Sphere / Textured Rect / Projector` 属性，在 `tools/cook/` 转换脚本中通过节点 `extras.enjinLight`（兼容 `UsdLuxRectLight`、`UsdLuxDiskLight`、`UsdLuxCylinderLight`、`UsdLuxSphereLight` 字段语义）无损导出至 `scenes/<id>/lights.json` 或 `scenes/light-rigs.json`。

---

## 五、一手参考资料索引

1. **[LTC 2016]** Eric Heitz, Jonathan Dupuy, Stephen Hill, David Neubelt, [*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*](https://eheitzresearch.wordpress.com/415-2/), ACM SIGGRAPH 2016 & [`selfshadow/ltc_code`](https://github.com/selfshadow/ltc_code).
2. **[LTC Fresnel 2016]** Stephen Hill, [*Real-Time Area Lighting: a Journey from Research to Production*](https://blog.selfshadow.com/publications/s2016-advances/s2016_ltc_fresnel.pdf), SIGGRAPH 2016 Advances in Real-Time Rendering.
3. **[LTC Line & Disk 2017]** Eric Heitz, Stephen Hill, [*Linear-Light Shading with Linearly Transformed Cosines*](https://hal.science/hal-02155101), GPU Zen 2017 & SIGGRAPH 2017 Courses ([`ltc_line.fs`](https://github.com/selfshadow/ltc_code/blob/master/webgl/shaders/ltc/ltc_line.fs), [`ltc_disk.fs`](https://github.com/selfshadow/ltc_code/blob/master/webgl/shaders/ltc/ltc_disk.fs)).
4. **[Ratio Estimator 2018]** Eric Heitz, Stephen Hill, Morgan McGuire, [*Combining Analytic Direct Illumination and Stochastic Shadows*](https://eheitzresearch.wordpress.com/705-2/), ACM SIGGRAPH I3D 2018.
5. **[UE4 Area Lights 2013]** Brian Karis, [*Real Shading in Unreal Engine 4*](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf), ACM SIGGRAPH 2013 Course Notes.
6. **[Frostbite PBR 2014]** Sébastien Lagarde, Charles de Rousiers, [*Moving Frostbite to Physically Based Rendering 3.0*](https://seblagarde.wordpress.com/2015/07/14/siggraph-2014-moving-frostbite-to-physically-based-rendering/), ACM SIGGRAPH 2014 Course Notes.
7. **[Filament PBR]** Romain Guy, Mathias Agopian, [*Physically Based Rendering in Filament*](https://google.github.io/filament/Filament.html) (§5 Photometric Units & IES, §9.8 Froxel Light Culling).
8. **[glTF `KHR_lights_punctual`]** Khronos Group, [`KHR_lights_punctual` Specification](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md).
9. **[glTF `EXT_lights_ies`]** Khronos Group, [`EXT_lights_ies` Specification](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Vendor/EXT_lights_ies/README.md) ([PR #2200](https://github.com/KhronosGroup/glTF/pull/2200)).
10. **[glTF `EXT_lights_area`]** Khronos Group Draft PR, [`EXT_lights_area` Specification](https://github.com/KhronosGroup/glTF/pull/2525).
11. **[OpenUSD `UsdLux`]** Alliance for OpenUSD, [`UsdLux` Lighting Schema Documentation](https://openusd.org/release/api/usd_lux_page_front.html).
