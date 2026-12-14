# 重跑第 579 帧的 GPU 与 CPU 分阶段对照

[默认子步的结果](./stage-default.json)与[十子步的结果](./stage-sub10.json)均从原生第 0 帧开始，在桌面 Chrome 真实 WebGPU、Aera 实际 BVH 和 tinyNeDO v3 上运行。每组运行保留了 11 个姿态的七个主要处理阶段和两处 CPU 中间值。`f` 是从零开始的缓存下标，`578` 对应界面的第 579 帧。每一组均保持 dt 0.033333 秒、5 次迭代、碰撞与材质参数相同，另一个实验只将每帧的物理子步从 2 改为 10。报告的发布结果指 `f827e35a`；同一姿态两组使用的是同一个发布缓存。

启动 ss 静态服务时设 `$env:PREVIEW_PORT='5237'`。在本目录另开 PowerShell 后运行下列命令。所需依赖为项目中的 Playwright、支持 WebGPU 的 Chrome、Python 3.12、NumPy、Open3D 和验证脚本所用 SciPy。两次运行只写临时 trace 和指定的报告，不更新发布缓存。默认以原游戏服的渲染、动作和拟合代码进行烘焙，可用报告里的哈希与采样的基线清单核对版本。

```powershell
$env:CALF_BASELINE='1'
$base="$env:TEMP/ss-calf-reference-60hz"
node ../verification/gather.cjs $base half nedo
Remove-Item Env:CALF_BASELINE
foreach ($sub in 2,10) {
  $raw="$env:TEMP/ss-calf-stages-$sub.json"
  node trace-bake.cjs $raw $sub 581
  py -3.12 -B trace-gap.py $raw "$env:TEMP/ss-calf-results-$sub.json" --capture $base --skin
}
```

`guide` 是骨骼姿态导引，`drive` 是体表导引处理后的目标，`postTransport` 是引导顶点到当帧目标之后的 GPU 缓冲，`gpu` 是 tinyNeDO 求解完的原始缓冲。`afterRadial`、`afterLengths`、`postCPU` 依次为径向修正、布边长度修正以及其余 CPU 修正执行完成后的结果。`packedBake` 表示本次实验量化后的缓存，`released` 是修复前已发布的二进制。测量时保留绑定厚度和四个缝合腰点，发布裙面与实际 WebGL 裙面最大顶点差为 0.00020 毫米。

对胶囊的数值为有符号间隙，负数表示进入胶囊。数值包含整个三角面与胶囊轴线段的最小距离，减去胶囊半径，`-48 mm` 表示三角面到达半径 48 毫米的胶囊轴线。真实小腿结果使用独立的[全表面审计](../verification/absolute.py)，表内的正数表示进入真实皮肤的最深采样点，交叉数是双向边面检测。两种数值的符号和几何含义不同。

在下标 578，两子步原始 GPU 的左裙面进入左胶囊 19.475 毫米，进入左下腿实际皮肤 44.038 毫米。径向 CPU 修正把衣物推到左胶囊轴线上，却同时把右下腿实际穿深从 29.960 毫米降至 1.630 毫米。十子步的 GPU 裙面已离开左胶囊 3.256 毫米，但实际皮肤仍穿入 44.788 毫米。这一步证实了碰撞体覆盖和求解后的几何修改两处问题。该对照没有统计 GPU 重复运行的方差，也没有把某一次 FP16 解或局部姿态的结果推广到整段动画。[完整机制与官方参照](./upstream.md)