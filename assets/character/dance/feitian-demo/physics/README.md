# 《飞天》汉服的 NeDO 顶点缓存

运行 demo 时由 [playback.js](./playback.js) 读入单层代理的缓存 [positions.i16.bin](./positions.i16.bin)。拖动进度条、暂停或倒回均不需要重新运行模拟。浏览器播放只需支持项目的 Three.js 渲染。生成缓存使用真正的 tinyNeDO v3 WebGPU 求解器，全程使用本地着色器与训练权重，不请求推理服务。

## 烘焙过程

1. 在 Aera 静态试装比例下建立胸带、裙片、左右袖及披帛的代理面和局部绑定。参考项目中 `garment/proxy.json` 与 `motion/feitian.bin`。
2. [envelope.js](./envelope.js) 每帧读取 3,558 个实际变形后的 Aera 身体皮肤采样点，在胸带与裙身建立跟随朝向的 28 扇区横截面。裙筒的整圈同时包住两腿。该步骤解决了仅靠单条腿的胶囊投影时、转身会把一整条腿甩到同一裙筒外侧的问题。小幅净空和裙长引导有助于在抬膝时保留裙形。
3. `bake.js` 在 BVH 的每一帧采样重定向姿态，生成随骨骼变化的顶点目标和 14 个关节胶囊。胸廓和髋部各用三条胶囊近似前后径与宽度。固定点随调整后的附着目标运动。
4. [guides.wgsl](./guides.wgsl) 搬移上一帧形变，按衣物分区限制进入求解前的最大偏移。随后运行带惯性、重力、弹性、弯曲、自接触、地面和胶囊约束的 tinyNeDO，每帧 2 子步、每子步 5 次神经优化迭代。该约束用于维持同套服装的剪裁和轮廓。
5. 读取 GPU 位置；胸带及裙身的代理点若又进入当前围合截面，则沿相应方向移到边界。解算产生的径向外摆、受限的切向与上下位移会保留。减去该帧未经调整的蒙皮导引位置，按每单位 0.1 毫米量化为有符号 16 位 XYZ。播放时向原始渲染衣物传递代理形变。缓存中的全局运动保留在角色导引姿态里，只有求解残差占用缓存。

[cache.json](./cache.json) 记录了实际生效的模型路径、计算精度、求解参数、源文件和缓存的 SHA-256、代理逐帧统计。`rmsDrift` 包含包覆修正与真实求解的总偏移，`solverResidualRms` 单独统计最终位置相对已修正身体导引面的偏移。胸带约 5.6 毫米、裙片约 46 毫米。碰撞统计为每个顶点和运动胶囊之间的最近距离。它不能证明高模皮肤与所有布料三角形都无穿插；固定点也可能随姿态进入胶囊。抬臂与转身时的衣物真实皮肤检查应结合试装页诊断。

## 本地复算

在已安装 ss 依赖的机器上，直接从本目录运行以下命令。正式烘焙结束才发布缓存文件。使用其他 Chromium 安装位置时可设置 `CHROME_PATH`。

```powershell
node rebake.cjs --fixture
node rebake.cjs
node check.cjs
```

第一条在临时目录验证一个小型环形试样。正式烘焙使用项目的完整舞者、代理与动画，创建整个 745 帧的缓存。第三条确认运动和几何输入没有变动，验证缓存精度、长度、固定点与自由点的位移。修改动作、胸带、袖子、碰撞体或布料参数后需要重烘。

## 源码和权重

上游为 [wrong-nebula/tinyNeDO 固定版本](https://github.com/wrong-nebula/tinyNeDO/tree/d191873e9884e951caafde9fc64914d63d9a00c0)，在 `vendor/tiny-nedo` 保留了计算所需的原始 JS、WGSL、v3 FP16/FP32 权重及模型清单。[上游项目许可与归属声明](https://github.com/wrong-nebula/tinyNeDO/blob/d191873e9884e951caafde9fc64914d63d9a00c0/NOTICE)和 [项目自述中的模型及许可说明](https://github.com/wrong-nebula/tinyNeDO/blob/d191873e9884e951caafde9fc64914d63d9a00c0/README.md) 将这份发布归入 Apache-2.0。固定版本的 weights 目录没有单列其他许可。原始 [LICENSE](./vendor/tiny-nedo/LICENSE) 和 [NOTICE](./vendor/tiny-nedo/NOTICE) 与上游保持一致。本目录的服装驱动、碰撞体、烘焙和回放代码另行编写。

- v3 FP16 权重 SHA-256 为 `d700d18e84e3bcfa5d6d875dee2042414ba02f8734d7bcb8e3e0b428b81731a6`。
- v3 FP32 权重 SHA-256 为 `72b518e2f42c788a4bb2090f354611052b607dc972e4bbea0f942b801737a9b1`。

## 锁定的演示版本

- 动作 SHA-256 为 `513ae6ef3a5da738a2f60bc69cd4d10797347a801b7dfb753eb6cf8603bd8e3b`。
- 代理 SHA-256 为 `339baa1013fd19a9086458cfa94fcdfa306e02454b597f0f13cca9498b865677`。
- 全段缓存 SHA-256 为 `75b6b51760318133224b1647f0be44809ed8ceb943c84cedda58611cf0c27c6f`。
- 胸带和裙身的包覆属于额外接触约束。快速抬腿时会展开裙筒，极限姿态可能显得偏宽。袖根、层叠布面以及下摆局部仍需按高模结果复核。
