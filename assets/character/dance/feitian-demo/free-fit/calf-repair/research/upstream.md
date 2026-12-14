# 《飞天》小腿穿裙与两种上游 NeDO 实现

核对日期为 2026-12-10。原论文和 `zhojyu/nedo` 使用 Neural **Deformable** Optimizer 一名。Newton Neural PR #8 以 Neural **Dynamics** Optimizer 命名，把学习型迭代接入 Newton 的 `SolverVBD`。ss 现有演示采用第三方 WebGPU 实现 `tiny_nedo_v3_w32`，从当前的 [cache.json](../../physics/cache.json) 与 [烘焙入口](../../physics/bake.js) 可核实。三种实现不能混用默认值或互作质量保证。[作者仓库](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c)；[Newton PR 说明及审查状态](https://github.com/newton-physics/newton-neural/pull/8)

## 原论文如何处理碰撞

1. 网络把隐式欧拉目标函数的梯度和历史变成每次优化的候选位移。目标由惯性、弹性、弯曲、接触和摩擦构成。接触项检查顶点对三角面及边对边的距离。设作用距离为 `r`、几何距离为 `d`、`p=max(r-d,0)`，论文式 (10) 写作 `E=k_c·p³`。开源实现将刚度换了一种标度，实际接触能为 `k·p³/(3r)`，法向载荷为 `k·p²/r`。代码里的 `k` 不宜直接当成论文式 (10) 的系数。有限的惩罚力本身不能禁止表面互穿。[论文 §3.1–3.2](https://zhoujingyu.com/nedo.pdf#page=4)；[代码中的接触与平滑摩擦](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/nedo/energy/contact.py#L10-L32)
2. 推理从已经分开的表面开始。Divide and Truncate（DAT）限制惯性预测与每次学习更新的步长，让被检测到的几何对留在分离平面的原侧。迭代接收截断后的实际位移，并在运动足够大时更新邻近对。它依赖正确的初态、覆盖所涉表面的碰撞几何和运动边界。论文训练时省略 DAT，并说明已经交错的布料不能靠其有限接触能获得正确的布对布分离力。[论文 §3.2–3.3](https://zhoujingyu.com/nedo.pdf#page=5)；[论文附录推理算法](https://zhoujingyu.com/nedo.pdf#page=17)
3. 论文单独区分了活动人体。即使布自身每次移动都合法，只要下一个身体姿态直接穿过原有布面，单方面截断布仍会丢失拓扑。论文的一种选择是让人体表面也接受目标姿态的吸引和接触梯度，联合限制两者更新。作者发布的 `JointBody.step` 具体实现由网络提出布位移，人体使用当前目标，`BodyDAT` 对布与身体的组合表面执行联合投影。该实现另外记录实际身体偏离动画目标的 RMS、P99、最大毫米数。若最终显示仍用未经联解的原蒙皮，必须重新检查实际渲染体表。[论文 §3.2 Animated Body](https://zhoujingyu.com/nedo.pdf#page=5)；[联合迭代与动画误差指标](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/nedo/solver/joint_body.py#L58-L114)；[联合体的投影](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/nedo/collision/joint.py#L183-L203)

### 官方缺省值与舞蹈样例

| 配置 | 物理步与每步迭代 | 碰撞设置或限制 |
|---|---|---|
| 独立仓库 `config.yaml` | 1/300 秒，30 次 | `dat: true`，查询 20 毫米，身体和布料接触激活距离均 2 毫米，两个刚度均为 1000。单独实例化 Python `SolverConfig()` 则 `dat=False`，与 YAML 的运行配置不同。[配置](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/config.yaml#L11-L26)，[构造器](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/nedo/config.py#L55-L69) |
| 芭蕾 `ballet.yaml` | 继承 1/300 秒，5 次 | 身体激活 4 毫米，查询 7 毫米，没有开启可选 `body_motion`。不应从这个例子概括快速抬腿需要多少次。[ballet 配置](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/examples/configs/ballet.yaml) |
| 多层踢腿 `kick.yaml` | 继承 1/300 秒，40 次 | 查询 20 毫米，显式开启 `body_motion`，附加布身接触刚度 1000，激活 2 毫米，另设缝线与附着刚度。入口只在配置存在 `body_motion` 时创建 `JointBody`。[kick 配置](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/examples/configs/kick.yaml)，[推理分支](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/infer.py#L218-L234) |

## Newton Neural PR #8 的能力边界

截至核对日，PR 仍待合入，核对的是 `64911417`。它沿用 Newton 的检测、DAT 及时间积分架构，将每个 VBD 迭代的块求解换成物理力梯度加网络位移。它提供独立的变形体和实验性刚体权重。PR 作者使用 Newton 1.8.0 做测试。可复现时应同时固定 Newton 和 PR 版本，作者也指出实现依赖 Newton 私有 API。[PR 说明与测试](https://github.com/newton-physics/newton-neural/pull/8)；[调用粒子更新与继承的截断](https://github.com/AnkaChan/newton-neural/blob/64911417bcb9b3fcd5105087c52ba47da4ac3733/newton_neural/_src/solvers/solver_nedo.py#L584-L608)

- `SolverNeDO` 默认每步 10 次迭代、立方接触、DAT 保守系数 0.85、平滑摩擦速度 0.01 m/s。`particle_enable_self_contact` 和 `rigid_soft_enable_dat` 均默认关闭。调用者必须提供有效的身体碰撞记录或让求解器拥有碰撞管线。布自碰撞与运动身体对布面的联合截断是独立开关。[构造参数](https://github.com/AnkaChan/newton-neural/blob/64911417bcb9b3fcd5105087c52ba47da4ac3733/newton_neural/_src/solvers/solver_nedo.py#L121-L150)；[`step` 的接触输入](https://github.com/AnkaChan/newton-neural/blob/64911417bcb9b3fcd5105087c52ba47da4ac3733/newton_neural/_src/solvers/solver_nedo.py#L292-L318)
- 在作者测试的 Newton 1.8.0 中，刚体与软体的完整网格接触可覆盖 VT、TV、EE，且要求由求解器持有碰撞管线、初始分离、足够接触容量和正确的运动预算。运动学刚体在求解器之外移动，无法被这项 DAT 截断。解析形体和初始穿透恢复记录仍使用点锚；接触缓冲溢出会令覆盖不完整。仅启用该布尔值无法给每帧强制重定位的骨骼胶囊或任意动态蒙皮提供连续无穿透保证。[Newton 1.8.0 原文](https://github.com/newton-physics/newton/blob/425db81f01e402b51f96f560e154d529d645c6de/newton/_src/solvers/vbd/solver_vbd.py#L706-L741)
- PR 内固定球样例让 2401 个布粒子在 1/300 秒的步长下落到球上，启用自碰撞，粒子间接触边距 5 毫米、额外检测距离 5 毫米、软接触管线间距 10 毫米。其自动断言容许最终时刻粒子比球面低 5 毫米，并不检查布三角面内部和一段快速踢腿。它适合验证安装，`kick` 数据和 Aera 的真实表面适合验证业务目标。[固定球样例及断言](https://github.com/AnkaChan/newton-neural/blob/64911417bcb9b3fcd5105087c52ba47da4ac3733/newton_neural/examples/example_nedo_cloth_sphere.py#L50-L82)

## 如何用在 ss

当前 [烘焙配置](../../physics/bake.js#L48-L76) 每个 BVH 原生帧采一次角色、姿态导引和移动胶囊，以 1/30 秒帧、2 子步和每子步 5 次迭代推进；接触激活 7 毫米、查询距离 32 毫米、`enableEE` 为真。588 个模拟点和 976 个三角面随后映射到实际可见衣物。胶囊、体表采样导引和事后表面修正，与针对完整 Aera 布面和蒙皮间的连续碰撞，有不同的覆盖范围。[本地烘焙说明](../../physics/README.md)；[实际衣物映射](../../garment/render.mjs)

[基线焦点实测](../verification/baseline-focus.json)表明，界面第 579 帧对应缓存下标 578（19.266474 秒），裙子与左小腿/足部区域的最大采样穿深为 46.809 毫米，可见裙片所有顶点对左下腿的穿深却为零。布边穿皮肤和皮肤边穿布面两方向分别有 10、226 个交叉，右下腿同时有 3.175 毫米，披帛在该姿态没有小腿接触。只检查代理粒子或服装顶点会漏掉发生在面内部的穿透；继续单增刚度或加大胶囊半径不能弥补这类漏检。这里没有把排序的相交边数当作独立接触个数。

建议让首个后端验证使用原始 `kick` 场景和 Aera 同一段 18.2–21.1 秒的动画，各留一份真正无交叉的前置初态。保持可见体表、动作目标和碰撞体的空间及时间一致，记录代理碰撞、渲染布面双向边面相交、三角面内部深度、身体目标偏差、附着位移与用时。然后重跑包括 14.60 秒在内的整段《飞天》。若选择全段保持 Aera BVH 的每个可见顶点不动，应基于该运动做连续检测或约束衣物绕开其扫过的体积；若选择原版可调整的身体路径，应输出实际解出的身体并把可接受的目标偏差单列为验收项。这里完成了源码核查，没有把两个 CUDA 上游在 Aera 上的性能或质量写成实测结论。