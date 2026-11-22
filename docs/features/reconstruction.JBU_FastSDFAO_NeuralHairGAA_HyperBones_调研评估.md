# 补充调研：Joint Bilateral Upsampling / Fast-SDF-AO / NeuralHairGAA / HyperBones 评估与可吸收经验

> **调研日期**：2026-11-21  
> **调研对象（来自 `docs/未调研.md`）**：
> 1. **Joint Bilateral Upsampling & 共享深度感知降采样**：[`mrdoob/three.js#35602`](https://github.com/mrdoob/three.js/pull/35602)（`JointBilateralUpsample.js`）及关联 PR [`mrdoob/three.js#35641`](https://github.com/mrdoob/three.js/pull/35641)（`DepthAwareDownsampleNode`）
> 2. **Fast-SDF-AO（原 `DP-NNS-AO-for-threejs` 更名演进版）**：[`wrong-nebula/Fast-SDF-AO`](https://github.com/wrong-nebula/Fast-SDF-AO)（`README.md`、`benchmark/nextgen-log.md`、`src/webgpu*.js`）
> 3. **头发 AA（NeuralHairGAA）**：[*Real-Time Neural Hair G-Buffer Anti-Aliasing*](https://arxiv.org/abs/2605.17557)（Chenghao Wu et al., University of Manchester & Lightspeed, SIGGRAPH Asia 2026 / TOG，[项目页](https://theo-wu.github.io/NeuralHairGAA/)）
> 4. **布料模拟（HyperBones）**：[*HyperBones: Realtime Bone-driven Neural Garment Simulation with Hypernetwork Conditioning*](https://arxiv.org/abs/2605.20460)（Astitva Srivastava, Egor Larionov et al., IIIT Hyderabad & Meta, SIGGRAPH Asia 2026，[项目页](https://elrnv.com/projects/hyperbones/)）
>
> **本仓库对照基线**：`docs/Enjin WebGPU 统一屏幕空间渲染方案.md`（§1.2 / §4 / §6 / §7）、`docs/todo_features.md`（§2 / §5 / §6 / §7 / §8）、`docs/features/ao.DP_NNS_AO_调研评估.md`、`src/render/{session/RenderSession,transport/sharedVisibility,features/hierarchyFeature,features/ssilvbTransportFeature,features/reflectionComposeFeature,features/temporalFeature,materials/extendedBrdf}.ts`

---

## 一、总览判定矩阵

| 资料 | 本质定位 | 是否引入主线 | 吸收优先级 | 直接反哺目标 |
|---|---|---|---|---|
| **1. Joint Bilateral Upsampling**<br>`three.js#35602` + `#35641` | WebGPU TSL 2×2 联合双边上采样 + 统一深度感知降采样 | **强烈推荐立即吸收** | **P0** | 修复 `AOFilteredDepth` / `gi:XegtaoAO` 无 JBU 漏光；支撑 `§8.3` 真正的半分辨率 `signalSize` |
| **2. Fast-SDF-AO**<br>`wrong-nebula/Fast-SDF-AO` | `DP-NNS-AO` 演进版：WebGPU Compute SAH BVH2 + FP16 SDF + 3D 辐射体素 + SHaRC + REBLUR-lite | **SDF/BVH 主线仍不采纳；非 SDF 子技术剥离吸收** | **P0–P1** | 切平面双边核 & 剪影回退、`P07a` 单 Pass 2-MRT 合并、REBLUR-lite 双快/慢抗滞后、Arm D 远期 SHaRC 备选 |
| **3. NeuralHairGAA**<br>`arXiv:2605.17557` | 面向发丝几何（Strand Hair）的神经空间/时域 G-Buffer 重建 + 解析切线位置补全 | **神经管线不引入** | **P2（思路借鉴）** | `§8.1` TAA/TAAU：运动向量差 $\Delta \mathbf{V}_i$ 显露检测、`FLAG_HAIR_STRAND` Reactive 保护 |
| **4. HyperBones**<br>`arXiv:2605.20460` | 面向 SMPL 骨架的“128 虚拟骨骼 LBS + UV 空间 Conv-MLP”实时神经布料模拟 | **不引入（领域不匹配）** | **仅接口前瞻** | 未来外部动态布料资产接入时沿用 `§7.1 Motion Contract` 保留前帧顶点位移缓冲 |

---

## 二、逐项深度剖析与源码对照

### 1. Joint Bilateral Upsampling（`three.js#35602` & `#35641`）

#### 1.1 一手实现要点
- **`three.js#35602`（`examples/jsm/tsl/display/JointBilateralUpsample.js`，67 行 TSL）**：
  - 对低分辨率 `2×2` 最近 texel 的双线性权重乘以视空间相对深度高斯权重：
    $$w_i = w_{\text{bilinear}, i} \cdot \left(\exp\!\left(-\left(\frac{z_i - z}{\max(|z|\cdot\tau,\ 0.001)}\right)^2\right) + 10^{-4}\right)$$
    在单个 Pass 中将低分辨率 AO/SSGI/SSR 升采到全分辨率，彻底消除雕像胡须/发际与物体轮廓周围的亮边（light halos）及高光跨物体泄漏（Apple M3 1080p 实测相对双线性增量 `+0.42 ms`）。
  - **两条关键实现约束**：
    1. **引导深度必须同源（`gatherNearestDepth`）**：低分辨率效果若在 `2×2` 块内选取最近深度像素着色，上采样读取的低分辨率深度也必须使用同一选点结果；若用 texel 中心插值深度作为 guide，轮廓处仍会发生 AO/高光泄漏。
    2. **WGSL 采样顺序规避**：必须先把 4 个低分辨率深度 tap 全部读出，再做后续采样，规避 WGSL 中同一纹理在普通读取后再执行 `gather()` 报错的问题。
- **`three.js#35641`（`DepthAwareDownsampleNode`）**：
  - 把原先分散在 `GTAONode` / `SSGINode` / `SSAONode` / `SSRNode` / `SSSNode` 的降采样合并为单次前置深度感知降采样：每个 `2×2` cell 取最近深度，并**取该同一像素的法线与材质属性**（不跨剪影混合法线与粗糙度），所有效果及降噪器均在降采样网格运行，最后统一上采样。
  - **维护者 `Mugen87` 的工程警示**：过多的独立降/上采样全屏 Pass 会显著增加移动端/中端 GPU 带宽开销。在我们的 `deferred_screen_space` 管线中，应优先将 JBU 封装为可复用的 TSL helper，按需**内联进消费 Pass**（如 `P04a`、`P05a`、`P10_OpaqueCompose`），避免无谓的全屏 RT 往返，并在 `scale === 1` 时零开销跳过。

#### 1.2 对照本仓库真实代码的 4 个明确缺口
1. **`AOFilteredDepth` 分辨率过低且无 JBU**：
   - `src/render/session/RenderSession.ts`（L126–129, L314–318）将 `AOFilteredDepth` 分配为 `QUARTER_HDR_SIGNALS`（`ceil(W/4) × ceil(H/4)`，面积仅 `1/16`）；
   - `src/render/features/directLightingFeature.ts`（L266, L302）与 `src/render/features/reflectionComposeFeature.ts`（L304, L329）在全分辨率直接双线性采样 `AOFilteredDepth.a`，在细柱、角色剪影处会产生明显的 `4×4` 块状 Halo。
2. **`P04a_AODepth` 的 XeGTAO 路径无双边上采样**：
   - `src/render/features/hierarchyFeature.ts`（L125）直接双线性读取 `half` 分辨率 `gi:XegtaoAO` 并写入 `1/4` 边长的 `AOFilteredDepth`，再被全分辨率双线性放大，二次无边停插值损失微接触遮挡细节。
3. **`P04f_SharedVisibility` 尚未输出公共 `2×2` 最近深度代表元 Guide**：
   - `src/render/transport/sharedVisibility.ts`（L230–231）当前把半分辨率 cell 中心 snap 到单个 `1x` 像素，尚未统一记录 `2×2` 最近深度 + 同源法线作为下游共享引导。
4. **当前 `transport.scale` / `reflection.scale` 尚未真正切换 `signalSize`**：
   - `DirectionalRadiance`、`IndirectDiffuseIrradiance`、`SSR_HIT_BUFFER_SIGNAL`、`IndirectSpecularRadiance` 当前全部分配在全分辨率 `renderSize`（`P07b_DiffuseResolve` 在全分辨率上跑 3 遍 17-tap À-Trous），`scale` 字段仅用来调制强度系数。落地共享深度感知降采样 + JBU 后，可直接打通 `todo_features.md §8.3` 的三级分辨率解耦，让 GI/SSR 降噪在半分辨率 `signalSize` 运行并无 Halo 升采回 `renderSize`。

---

### 2. Fast-SDF-AO（`wrong-nebula/Fast-SDF-AO`）

#### 2.1 与前期 `DP-NNS-AO-for-threejs` 调研的关系
`Fast-SDF-AO` 是此前在 [`docs/features/ao.DP_NNS_AO_调研评估.md`](./ao.DP_NNS_AO_调研评估.md) 评估过的同一作者仓库的**更名与大幅演进版本**。作者彻底移除 `DP-NNS` 后，将其扩展为包含 WebGPU Compute 与 WebGL2 双后端的完整混合管线：
- **近场量化 SAH 局部三角形 BVH2（16 B/node `RGBA32UI`，~23 µm 局部量化）+ 1-Lipschitz 空球早退（`k=4` 跳过 98.4% 开放面射线）+ 远处 FP16 3D SDF**；
- **混合屏幕空间 + `64×64×40` GPU 3D 辐射体素格**（2-bounce 360° 屏外色溢，GPU 重照明 `0.20 ms`）；
- **`262,144` 槽 SHaRC 世界空间哈希缓存 + `8×8` shared-memory 4-neighbor ReSTIR-GI**；
- **REBLUR-lite（L1 YCoCg SH + 双快/慢抗滞后 + 命中距离引导 À-Trous）+ SIGMA-lite 半影滤波**；
- **全分辨率 Mirror Chrome + Checkerboard GGX SDF 反射**。

#### 2.2 为何其 SDF / BVH 主线仍不纳入本项目
1. **依然违反 `strict_screen` 核心实验契约（方案 §1.2）**：静态预烘焙 FP16 3D SDF、局部三角形 Contact BVH 与世界 3D 辐射体素格均属于屏外世界先验输入，不能替代或混入屏幕空间统一表示（Arm C）的公平对比。
2. **真实重场景与动态资产短板未根本消除**：单块规则体素网在 `Bistro` / `San Miguel` 百米跨度场景下体素粗化；不支持单面开放网格的稳定内外符号、不支持 Alpha Cutout 植被贴图镂空、不支持骨骼蒙皮（`Fox`）与 Morph 形变（`MorphStressTest`），动态物体仍限 $\le 16$ 个刚体或解析球。

#### 2.3 高度值得剥离吸收的 5 项非 SDF 通用子技术
1. **视空间切平面距离（Tangent-Plane Distance）双边核 + 最佳邻居回退**：
   - 在半分辨率上采样与 À-Trous / 时域重投影中，使用 `|dot(pos_tap - pos_center, normal_center)|` 替代纯标量 `|z_tap - z_center| / z_center`（直接由 `viewZ` + `G1` 法线计算，零额外纹理读取），彻底解决斜墙/大掠射角地板误拒同一平面邻居的问题；
   - 当 4 邻域全部未通过权重阈值（`ws <= 0.01`）时，**回退到深度/法线最匹配的半分辨率邻居而非清零**，消除曲面轮廓细黑线（`post-gi-polish` 实测验证）。
2. **合并 `P07a_Transport` 与 `P07a_SH` 为单 Pass 2-MRT**：
   - 本仓库 `src/render/features/ssilvbTransportFeature.ts`（L386–418）当前将 `P07a_Transport`（写 `DirectionalRadiance`）与 `P07a_SH`（写 `transport:DirectionalSH`）拆成两个全屏 Pass，**把同一份 16-bin `accumulateSh()` 循环跑了两遍**；
   - 借鉴 `Fast-SDF-AO` 将 L0 + L1 + 辅助通道在单 Pass MRT 写出，可直接省去 `P07a` 近一半的 16-bin 采样与带宽开销。
3. **REBLUR-lite 双快/慢历史抗滞后 + 历史年龄感知的 À-Trous 弛豫 + 命中距离核缩放**：
   - **纯几何 AO 历史与光照辐射历史解耦**：动态光源移动时只衰减 GI 辐射历史，不重置纯几何 AO / Bent Normal 历史（零 AO 闪烁）；
   - **快/慢双历史亮度抗滞后**：连续动光源场景依据快/慢历史偏差平滑收缩慢历史权重，避免全屏暴力 `resetHistory` 引发的跳变；
   - **年轻历史弛豫**：新显露/刚切镜/动灯阶段放宽亮度边停权重防止将 Monte Carlo 噪点锁死为色块，收敛后再收紧；
   - **命中距离引导核缩放**：在 `P09_SpecularResolve` 与 `P07b` 按反射/反弹距离动态缩放滤波半径，兼顾近处接触锐度与远处平滑。
4. **反面消融实证（强化我们的单一 Jitter 架构红线）**：
   - `benchmark/nextgen-log.md`（`ablate-subpixel`）实测：在半分辨率几何/AO Pass 叠加 `2×2` `(±0.25, ±0.25)` 子像素抖动会迫使静止画面每帧做 `±0.5` texel 双线性历史重采样，导致静止收敛 MAE、接触精度、FLIP、GMSD、Flicker 全面退化并最终回退。这直接印证了本方案 §4.1 / §7.4 锁定**唯一 `jitterOwner = 'temporal_output'`** 的正确性。
5. **SHaRC 世界空间哈希缓存（仅限 Arm D `expanded_inputs` 远期研究）**：
   - `benchmark/webgpu-hash-ao.html` 证明标准 WebGPU Compute 原子存储缓冲即可实现 `262K` 槽距离-LOD 空间哈希缓存（相机切镜回访帧 1 显露误差降 `2×`）。其缓存机制不强依赖 SDF，未来可作为 Arm D 屏外动态 GI 缓存的可选研究方向。

---

### 3. 头发 AA：`NeuralHairGAA`（`arXiv:2605.17557`，SIGGRAPH Asia 2026）

#### 3.1 一手方法要点
- 针对 **发丝级几何（Strand-based Hair，数万根亚像素宽发丝）** 在极低采样光栅化下的严重欠采样与闪烁，提出 4 阶段混合管线：
  1. **空间神经重建 $\bm{\Psi}$**：双分支浅层 U-Net（覆盖率 1ch + 切线 3ch，通道 `32→64→128`）+ 1/4 分辨率 `8×8` Shifted-Window Multi-Head Self-Attention（FlashAttention）+ 多尺度核预测分支；
  2. **时域神经累积 $\bm{\Gamma}$**：14 通道输入（含当前运动向量 $\mathbf{V}_i$ 与重投影运动向量差 $\Delta \mathbf{V}_i = \mathbf{V}_i - \Pi(\mathbf{V}_{i-1})$）的 4-block 残差 CNN；
  3. **纯解析切线引导位置补全（§5）**：最近邻深度修补 → `11×11` 局部圆拟合曲率中心 → 双向传播（Backward Repair 按曲率中心相似度找有效邻域沿切线外推 + Forward Voting 沿屏幕投影切线 $30^\circ$ 锥内投票并取最小深度）；
  4. 物理延迟头发着色。
- **硬件与训练前提**：`0.8–1.0 ms`（1080p）测于 14,592 cores / 96 GB VRAM 级工作站 GPU + 原生 CUDA/Tensor Core/FlashAttention，且需在 UE5 离线采样训练权重。

#### 3.2 适配结论与可吸收思路
- **不引入神经管线主因**：
  1. 本项目当前毛发为 **Alpha-mask Hair Cards**（`6.5` 已落地 Kajiya-Kay / Marschner 双瓣 + `FLAG_HAIR_STRAND`），发丝级几何属方案 §2 的 M5 远期实验；
  2. WebGPU 浏览器环境无原生 Tensor Core / FlashAttention，跑 1080p U-Net + Window Self-Attention + 残差 CNN 实际帧耗将远超整帧 `12 ms` 预算；且本仓库 GBuffer 为严格 `24 B/sample` 4-MRT，无独立发丝 G-Buffer。
- **可吸收的 2 条轻量级思路（反哺 `§8.1 TAA/TAAU`）**：
  1. **运动向量差 $\Delta \mathbf{V}_i = \mathbf{V}_i - \Pi(\mathbf{V}_{i-1})$ 显露/加速度检测**：在 `P15_TemporalOutput` 中用重投影前后帧运动向量差识别非刚性突变与遮挡显露，比简单 `length(velocity)` 更精准（不误伤匀速相机平移的静态表面）；
  2. **着色前高频材质保护**：对 `FLAG_HAIR_STRAND` 像素在 `§8.1` 中引入专用 Reactive 权重保护，并可在直接高光前结合 `dFdx/dFdy` 粗糙度展宽（Specular AA）抑制毛发卡亚像素闪烁。

---

### 4. 布料模拟：`HyperBones`（`arXiv:2605.20460`，SIGGRAPH Asia 2026）

#### 4.1 一手方法要点
- 面向 **SMPL 人体骨架 + 固定服装拓扑（VTO 6 类服装）** 的实时神经布料动力学模拟：
  - 训练期：15 层 MeshGraphNet（HOOD）做自监督物理积分教师（RTX A6000 48 GB 训练 100k epochs）；
  - 加载期（每体型/服装一次）：Canonical Graph 15 层 GNN 预计算 `z (128d)`、`Δw`、`512×512×32` 静态 UV 特征图；
  - 运行期每帧：3 帧骨架驱动 128 虚拟骨骼（FiLM 调制 4 层 MLP Bone-Net）做 LBS 粗变形 + `512×512` UV 空间 5 层 `64→128→64→3` ResNet Conv-MLP 预测皱褶残差（原生 CUDA 下 RTX A6000 `~1.1 ms`，RTX 3060 `4.8–9.8 ms`）。

#### 4.2 适配结论
- **不立项引入**：与本项目“WebGPU 统一屏幕空间渲染管线”定位不同；消费级 GPU 原生 CUDA 尚需 `4.8–9.8 ms`/件，浏览器 WebGPU 无可行性；且强绑定 SMPL 骨架与特定训练服装拓扑。
- **唯一接口前瞻启示**：未来若外部场景导入带动态顶点位移/布料皱褶的资产，仅需在 `§7.1 Motion Contract`（`src/render/geometry/motionContract.ts`）侧扩展“前帧顶点位移贴图/位置缓冲”输入写入 `G3.rg`，即可无缝接入全套渲染与时域重建管线。

---

## 三、已同步至 `todo_features.md` 的吸收清单

1. **并入 `§8.1 TAA/TAAU`**：
   - 坚守单一 `jitterOwner = 'temporal_output'`（`Fast-SDF-AO` 消融实证半分辨率子像素抖动会导致静止收敛退化）；
   - 引入重投影运动向量差 $\Delta \mathbf{V}_i = \mathbf{V}_i - \Pi(\mathbf{V}_{i-1})$ 显露检测与 `FLAG_HAIR_STRAND` Reactive 保护。
2. **并入 `§8.3 三级分辨率解耦与共享半分辨率信号重建`**：
   - 落地统一 `2×2` 最近深度 + 同源法线代表元（参考 `three.js#35641`）与共享切平面感知 `jointBilateralUpsample()`（参考 `three.js#35602` + `Fast-SDF-AO` 切平面距离与最佳邻居回退）；
   - 修复 `AOFilteredDepth` 与 `gi:XegtaoAO` 的无 JBU 剪影漏光；
   - 打通 `transport.scale` / `reflection.scale` 真实 `signalSize` 降分辨率执行 + 内联 JBU 升采。
3. **新增 `§8.4 屏幕传输 Pass 融合与 REBLUR-lite 动态重建提效`（可选性能优化项）**：
   - 合并 `P07a_Transport` 与 `P07a_SH` 为单 Pass 2-MRT，消除 16-bin 重复遍历；
   - 在 `P07b_DiffuseResolve` 与 `P09_SpecularResolve` 引入快/慢双历史抗滞后、纯几何 AO 与光照历史解耦及历史年龄感知 À-Trous 弛豫。
