# 补充调研：`wrong-nebula/DP-NNS-AO-for-threejs` 算法剖析与落地可行性评估

> **调研对象**：[`wrong-nebula/DP-NNS-AO-for-threejs`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs) 及关联论文 [*Delaunay-Based Nearest Neighbor Search with Grid-Accelerated Queries and Parallel Construction*](https://arxiv.org/abs/2611.15320)（Pengfei Wang, Shiqing Xin, Changhe Tu, arXiv:2611.15320）  
> **后续演进追踪**：该仓库现已更名并大幅演进为 `wrong-nebula/Fast-SDF-AO`（新增 WebGPU Compute SAH Contact BVH2、3D 辐射体素 GI、SHaRC 哈希缓存与 REBLUR-lite 降噪），最新评估与可剥离吸收的 5 项非 SDF 子技术见 [《JBU / Fast-SDF-AO / NeuralHairGAA / HyperBones 调研评估》](./reconstruction.JBU_FastSDFAO_NeuralHairGAA_HyperBones_调研评估.md) §2.2。  
> **一手源码核查范围**：`README.md`、`index.html`（运行时 GLSL3 着色器与 GPU 网格 SDF 烘焙器）、`accuracy/ao_formula.py`、`benchmark/r187.html`、`benchmark/r187-results.md`、`benchmark/final-benchmark.md`、`benchmark/precompute.md`、`benchmark/speed-plan.md`、`thermite/ao-accuracy.contract.json`、`tools/bake_sdf.cpp`  
> **本仓库对照基线**：`docs/Enjin WebGPU 统一屏幕空间渲染方案.md`（§1.2 / §2）、`docs/补充.md`（§二 XeGTAO）、`docs/todo_features.md`（§2 / §7 / §9）、`src/render/features/{hierarchyFeature,ssilvbTransportFeature}.ts`

---

## 一、核心评估结论：值不值得在本仓库实现？

**明确结论：不值得作为本项目的 AO 特性立项实现（不建议新增至 `todo_features.md` 主线，更不应替代 `2.1 SSILVB` 或 `2.4 Intel XeGTAO`）。**

核心原因可浓缩为四句话：
1. **“名实不符”——它既不是屏幕空间 AO，最终代码里甚至完全没有使用 `DP-NNS`**：`DP-NNS`（增量 Delaunay 后继图最近邻搜索）原本只被作者尝试用于离线烘焙 SDF 时的表面采样点加速，但因构建索引耗时远超收益（比无点云索引的三角形 BVH 慢 **5 倍**且存在 `3.7 cm` 采样误差）已被作者自己在 `tools/bake_sdf.cpp` 中彻底弃用；其运行时本质是经典的 **预烘焙 `128³` 世界空间 3D SDF 4-tap 环境遮挡（DFAO）**。
2. **与本项目 `strict_screen` 核心架构红线正面冲突**：本项目旨在验证统一**屏幕空间**管线（共享深度准备、方向可见性位掩码与时域重建），而预烘焙全场景 3D 距离场属于屏外体素先验输入，无法作为 `strict_screen` 下的公平基线或与 `SSILVB` 共享方向表示。
3. **在真实复杂资产（`Bistro` / `San Miguel` / `Fox`）上存在致命工程短板**：`128³` 单一体素网格在百米级大场景下体素粗达 `0.6–1.2 m`（薄几何全丢）；烘焙器强依赖“封闭且法线绕序一致的流形网格”（开源场景中的单面墙与非封闭网格会导致内外符号翻转成片死黑）；**完全不支持 Alpha Cutout 树叶（会把透明面片烘焙成实心块）、骨骼蒙皮动画与 Morph 形变**，且动态刚体硬上限仅 16 个。
4. **高精度指标高度依赖单一场景过拟合**：其击败 GTAO 的 `0.0275 / 0.0401` MAE 建立在针对 `Archive` 场景（159 个轴对齐盒子）专门手标的 `wallFace` 实例属性与通过自动化 Hill-Climb 拟合的 20+ 个场景特化常数之上，不具备跨任意 glTF 场景的泛化性。

> **附带正资产回收**：该仓库中的 `benchmark/r187.html` 提供了 `three@0.187.0` WebGPU 后端下 `GTAONode` + `SSAONode` + `TRAANode` + `MRT(packNormalToRGB, velocity)` 的实测接线代码与避坑记录，可直接作为本仓库 `todo_features.md` **`9.1 Three.js 内置独立基线对照管线（Arm A independent）`** 的参考样板。

---

## 二、正本清源：`DP-NNS` 论文与该仓库到底是什么关系？

### 2.1 `DP-NNS` 原论文解决的是什么问题？
依据一手论文 [arXiv:2611.15320](https://arxiv.org/abs/2611.15320)（§I–§IV）：
- **问题设定**：计算几何中的三维**精确最近邻点搜索（1-NN Point Query）**——当数据点集 $\mathcal{P}$ 分布在嵌入 3D 空间的二维流形表面上，而查询点 $q$ 遍布周围三维体积空间时，传统 $k$-d 树或均匀网格在远离表面处因包围盒含大量空白空间而剪枝失效。
- **算法核心**：利用随机增量 Delaunay 三角剖分（BRIO 分层希尔伯特序）的历史记录构建**后继有向无环图（Successor DAG）**；论文贡献了（1）基于均匀网格顶点路径交集（Lemma 1）预计算各网格单元共享的后继图搜索起点，实现 2 倍查询加速；（2）保持跨随机层级顺序的层内并行构造，实现 10 倍建图加速。
- **关键边界**：它是一个**CPU 侧三维点云最近邻索引算法**，本身不包含任何光照积分、可见性遮挡或实时 GPU 渲染管线设计。

### 2.2 为什么该仓库最终弃用了 `DP-NNS`？
核查仓库 [`README.md`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/README.md) 与 [`benchmark/precompute.md`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/benchmark/precompute.md) 的实测表（Apple M1，8 线程，烘焙 `128³` SDF）：

| 场景规模 | 均匀网格 | 纯三角形 BVH | **BVH + 邻近体素最近三角形热启动（最终采用）** | BVH + nanoflann 点种子 | BVH + DP-NNS 点种子 |
|---|---:|---:|---:|---:|---:|
| Archive（1,908 三角形） | 122 ms | 143 ms | **115 ms**（后续 SAH + Lipschitz 降至 **35 ms**） | 393 ms | **571 ms** |
| 细分 Archive（488,448 三角形） | 1,766 ms | 343 ms | **307 ms**（后续优化降至 **150 ms**） | 680 ms | **1,610 ms** |

作者明确总结：
> *"DP-NNS was evaluated as an SDF baking accelerator in an earlier experiment. As a seed for this baker it cost more to build than it saved, so the tool doesn't use it."*（`README.md`）

原因非常直观：烘焙精确网格 SDF 需要的是**点到三角形（Point-to-Triangle）精确距离**，且 `128³` 规则网格相邻体素天然具备极强的空间局部性——直接复用前一个体素命中的最近三角形作为 BVH 上界（零建表成本），结合 SDF 1-Lipschitz 性质跳过距离大于 `clip + 半对角线` 的 `8³` 远场空块，全面碾压了先在表面撒 25 万个采样点再花数秒构建 Delaunay 后继图的 `DP-NNS` 路线。

---

## 三、运行时真实算法拆解（源码级核查）

核查 [`index.html`（L80–L535）](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/index.html)、[`accuracy/ao_formula.py`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/accuracy/ao_formula.py) 与 [`benchmark/r187.html`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/benchmark/r187.html)，其实际运行的算法由三部分组成：

### 3.1 静态场景：4-tap 3D SDF 采样与表面分类拟合公式（`aoWallCorrection`）
1. **静态体积纹理**：将 `26 × 18 × 8 m` 的 `Archive` 场景离线烘焙为单张 `128³` `R16F` 3D 纹理（`4 MB`，体素尺寸约 `20.3 × 14.1 × 6.25 cm`，截断范围 `[-1.5, +1.5] m`）。
2. **4 次采样位置**：
   - 在水平地面/顶面（`n.z > 0.7`）上，沿世界法线 $\mathbf{n}$ 取 $R = (0.16, 0.48, 0.80, 1.12)\,\text{m}$ 四个点；
   - 在非水平侧面（竖直面）上，前两个 tap 仍沿法线取 `0.16 / 0.48 m`，**第 3 tap 改为向外 `0.7 m` + 向下 `0.4 m`**（专门探测墙角地板），**第 4 tap 改为向外向上 45° `0.8 m`**（专门探测书架隔板与楼梯底面）。
3. **三类表面分段拟合曲线**（由 `thermite` AI 优化器在固定 3 个机位上对照 512-ray 光追参考图做 Hill-Climb 搜索得出）：
   - **地面/顶面（`flatAO`）**：近处 tap 平方、中间两个 tap 开根号、最远 tap 取 **8 次方**（`s3^8`）；
   - **普通侧面（`sideAO`）**：独立的一套偏置与幂次权重；
   - **两面大结构墙（`wallAO`）**：依赖人工在 `InstancedBufferAttribute` 中显式标记 `walls[1] = walls[2] = 1`（`wallFace`），改用避开 `sqrt` 的纯线性截断 + 首项 `7.212 * v0^2`，以掩盖 `20 cm` 粗体素在平坦大墙面上产生的 `fp16` / 8-bit 三线性插值自遮挡发灰问题。

### 3.2 动态刚体（Movers）：局部 `64³` SDF 图集 + `1 m` 网格位掩码 + 经验半权重
1. **距离场表示（`MAX_DYN = 16`）**：
   - 规则几何体（盒、球、胶囊、圆柱、圆角盒、圆环）在片元内用解析 SDF 公式求值；
   - 任意刚体网格（如茶壶、扭结，约 1 万三角形）在页面启动时用 WebGL2 片元着色器渲染 `64` 层切片，**在每个体素内暴力循环遍历该网格的所有三角形**求精确点到三角形距离，并用包围盒内的广义绕数（Generalized Winding Number，三角形立体角之和）判定内外符号，存入 `64 × 64 × (64·N)` `R16F` 3D 图集（每个网格外扩 `1.2 m`，占 `0.5 MB`）。
2. **三级精确剔除**：
   - 实例级包围盒剔除（对整块地板/大墙无效） $\to$ CPU 每帧填写的 `26 × 18 × 8` `R32UI` 世界网格位掩码纹理（`moverCells`，`7.5 KB`） $\to$ 片元级 **1-Lipschitz 最远点单次球体测试**（因 $|p + t\mathbf{n} - c| - t$ 关于 $t$ 单调不增，若最远 tap $t = 1.12\,\text{m}$ 够不到刚体包围球，则近处所有 tap 必够不到）。
3. **动态遮挡半权重妥协（`moverScale = 0.5`）**：
   - 直接对静态场与动态刚体取 `d = min(dStatic, dMover)` 时，由于单点标量距离无法区分“前方 0.5 m 处是一堵无限大墙还是一个小茶壶”，小物体周围被严重压黑，实测 MAE 高达 `0.097`——**比完全忽略动态物体（MAE `0.093`）还要差**！
   - 作者最终采用全局经验线性折半：`ao = aoStatic + (aoAll - aoStatic) * 0.5`，才将误差拉回 `0.041–0.050`。

---

## 四、性能数据的客观审视（`r187-results.md`）

作者在 [`benchmark/r187-results.md`](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs/blob/main/benchmark/r187-results.md) 中补充了与我们同版本的 **`three@0.187.0` WebGPU** 对比（Apple M1，`1280 × 720`，静态 Archive 场景）：

| 模式（Three.js r187 WebGPU） | 整帧 GPU p10 (p50) | 相对 AO off 增量 | 对 512-ray 参考 MAE |
|---|---:|---:|---:|
| AO off | 0.169 ms (0.273 ms) | — | — |
| **4-tap SDF（内联在材质 `aoNode`，仅静态）** | **0.191 ms (0.295 ms)** | **+0.02 ms** | **0.0401**（新曲线 0.0275） |
| Three.js `SSAONode` 0.5×（16 samples + blur） | 0.257 ms (0.371 ms) | +0.09 ms | 0.0652 |
| Three.js `GTAONode` 0.5× + `TRAANode`（16 samples） | 1.32 ms (1.88 ms) | +1.15 ms | 0.0535 |
| Three.js `GTAONode` 1.0× + `TRAANode`（16 samples） | 4.35 ms (6.35 ms) | +4.18 ms | 0.0513 |

**为什么不能将上表解读为“在我们的管线里 SDF AO 比 XeGTAO 快 50 倍”？**
1. **基准计费范围不对称**：`r187.html` 中的前向模式原本没有 GBuffer Pre-pass 与时域抗锯齿，因此为 `GTAONode` 单独计入了**额外整景重绘一遍 MRT 法线/速度 Pre-pass + 全屏 TRAA Pass** 的全部开销！而在我们的 `deferred_screen_space` 管线中，`P02_GBuffer`、`1x sceneDepth`、`P03_Velocity` 与 `P15_Temporal` **原本就已经存在且为 GI / SSR / 直接光所必需**，屏幕空间 AO 无需为几何 Pre-pass 重复买单。
2. **动态物体开销随数量增长**：静态 SDF 虽只需 `+0.02 ms`，但加入 11–16 个刚体后（`README.md`），GPU 耗时升至 `0.62–1.39 ms`（且每帧需 CPU 遍历重填 3D 位掩码纹理并上传）；而屏幕空间 XeGTAO / SSILVB 的耗时与场景中有 10 个还是 10,000 个动态/蒙皮物体**完全无关（$O(1)$ 场景复杂度）**。

---

## 五、与本仓库 Enjin WebGPU 管线的六大适配冲突总结

| 评估维度 | `DP-NNS-AO-for-threejs`（3D SDF AO） | Enjin WebGPU 需求与目标场景 | 适配判定 |
|---|---|---|---|
| **实验边界（§1.2）** | 依赖全场景预烘焙 3D 体素场（屏外真值先验） | `strict_screen` 严禁将非屏幕几何先验混入主路线对比 | **违反核心实验契约** |
| **大跨度重场景（`Bistro` / `San Miguel`）** | 单张固定 `128³` 网格；`120 m` 场景下体素粗达 `~1 m` | 需同时表现 `1–5 cm` 细椅腿/栏杆接触遮挡与米级街巷遮挡 | **体素精度崩塌**（除非引入复杂的多级 Clipmap SDF 系统） |
| **开放网格与单面几何** | `bake_sdf.cpp` 要求网格严格封闭且绕序一致，否则射线穿刺正负号翻转 | 真实 glTF/FBX 转换场景普遍含单面地面/墙壁、开口屋顶与相交薄片 | **符号翻转导致大面积死黑** |
| **Alpha Cutout 植被** | 三角形距离场无法感知材质 Alpha 贴图镂空 | `San Miguel` 含 79 张 RGBA 树叶贴图，廊柱藤蔓密集 | **树叶被当成实心盒体严重过暗** |
| **动态骨骼 / Morph / 大量实例** | 仅限 $\le 16$ 个刚体，加载期 GPU $O(64^3 N_{\text{tri}})$ 暴力遍历三角形 | `Fox` 骨骼蒙皮、`MorphStressTest` 顶点形变、百级动态物体 | **架构不支持** |
| **与 GI / 高光的共享能力（§2.1）** | 仅输出单一标量 AO（4 个固定方向点采样） | `SSILVB` 一次切片追踪同时产出标量 AO + Bent Normal + 方向可见性位掩码（服务彩色漫反射反弹与粗糙高光） | **无法支撑统一光传输共享表示** |

---

## 六、值得吸纳的工程细节（无需新增 AO TODO，直接反哺现有条目）

虽然不采纳该 SDF AO 算法本身，但仓库中有三处扎实的工程经验值得在后续推进既有 TODO 时参考：

1. **反哺 `9.1 Three.js 内置独立基线对照管线（Arm A independent）`**：
   - `benchmark/r187.html` 已经验证了 `three@0.187.0` WebGPU 下 `GTAONode`（`three/addons/tsl/display/GTAONode.js`）、`SSAONode` 与 `TRAANode` 的完整节点拼装方式，并记录了一个真实的 r187 坑点：*运行时直接修改已编译 `GTAONode` / `SSAONode` 的部分控制参数不会跨帧稳定生效，切换档位时需重建对应 PassPipeline 或核实 Uniform 绑定*。
2. **反哺 `2.4 XeGTAO` 与 `9.3 离线参考质量门禁` 的校准方法论**：
   - 在调优 AO 衰减曲线时，使用余弦加权离线光追参考图（512 rays/pixel，固定截断半径）计算全图 MAE + **大面积平坦墙面过暗惩罚项（`wall_overdark` 硬约束）**，避免为了凹角好看而把平坦白墙整体染灰；
   - 在做低精度 LUT / 半浮点纹理拟合时，注意 `sqrt(x)` 在 $x \approx 0$ 处导数趋于无穷大会急剧放大 `fp16` 与 8-bit 硬件三线性插值量化噪声。
3. **1-Lipschitz 最远采样点单次包围球早退恒等式**：
   - 利用有符号距离函数的 1-Lipschitz 性质（$|p + t\mathbf{n} - c| - t$ 单调不增），只需用最远采样点测试一次球体距离即可精确剪枝整条法线上的所有近距采样点——这一几何恒等式简洁且零误判。

---

## 七、一手参考资料索引

1. **[DP-NNS-AO Repo]** `wrong-nebula`, [*DP-NNS AO for Three.js*](https://github.com/wrong-nebula/DP-NNS-AO-for-threejs) (`README.md`, `index.html`, `accuracy/ao_formula.py`, `benchmark/r187.html`, `benchmark/r187-results.md`, `benchmark/precompute.md`, `benchmark/speed-plan.md`, `tools/bake_sdf.cpp`).
2. **[DP-NNS Paper 2026]** Pengfei Wang, Shiqing Xin, Changhe Tu, [*Delaunay-Based Nearest Neighbor Search with Grid-Accelerated Queries and Parallel Construction*](https://arxiv.org/abs/2611.15320), arXiv:2611.15320v1.
3. **[DFAO Origin 2006]** Alex Evans, [*Fast Approximations for Global Illumination on Dynamic Scenes*](https://dl.acm.org/doi/10.1145/1185657.1185834), ACM SIGGRAPH 2006 Courses.
4. **[GTAO / XeGTAO]** Jorge Jimenez et al., [*Practical Real-Time Strategies for Accurate Indirect Occlusion*](https://www.iryoku.com/downloads/Practical-Realtime-Strategies-for-Accurate-Indirect-Occlusion.pdf), 2016; Filip Strugar et al., [*Intel XeGTAO*](https://github.com/GameTechDev/XeGTAO).
