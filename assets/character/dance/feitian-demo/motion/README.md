# 飞天动作

[原始 BVH](../../dunhuang/01-1-FeiTian.bvh) 来自张跃洲、何向真、孟祥和等的[敦煌舞三维动作数据集 V1](https://doi.org/10.57760/sciencedb.j00001.01093)，原数据使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本文件夹的重定向结果基于该动作和 ss 的 [Aera 骨骼角色](../../../body/metahuman_hanfu/hanfu-dancer.glb)。

745 帧包含首尾关键帧，间隔 0.033333 秒，全长 24.799752 秒。[二进制](./feitian.bin) 保存原 Aera 骨架中 22 个关节的局部四元数，以及骨盆的局部平移。原始 Aera GLB 未改动。封装尺寸 271,180 字节，SHA-256 为 `513ae6ef3a5da738a2f60bc69cd4d10797347a801b7dfb753eb6cf8603bd8e3b`。

```js
import {loadFeitian} from './motion/player.js';
const motion = await loadFeitian(characterGltf.scene);
motion.apply(6.499935); // 直接采样，自动更新世界变换
// 需要 AnimationMixer 时可改用 motion.asAnimationClip(THREE)
```

## 如何重定向

- 原 BVH 的静止骨骼已倾斜，而且左右不对称。先按 BVH 声明的通道次序做前向运动学，再由骨段轴和肘、膝弯曲面将方向映射到 Aera 的绑定空间。没有直接拷贝欧拉角。
- 锁骨使用相对于胸椎的运动变化，并保留首个直立帧的 Aera 肩宽。手指沿用原角色的自然姿态，源动作没有单独的手指追踪。
- 水平根运动按双腿长度标定后保留。源第 0 到第 1 帧存在约 106.75 厘米的孤立跳变，后续各帧最大仅约 1.80 厘米。用完整第 1 帧替换初始异常样本，全部时间码保留。
- 每帧用蒙皮脚底顶点计算最低点，校正骨盆垂直平移。离地高度参考 BVH 两个脚趾的较低高度及序列地板估计。重定向不包含脚部水平 IK 锁定，脚底靠近地面时仍可随原舞步移动或滑动。舞蹈和地面接触的数值见[报告](./retarget-report.json)。
- [事件](./events.json)的左右腕高度为试装比例下的垂直腕肩距离。转身取骨盆未缠绕的水平朝向，在约 0.533 秒的滑窗中计算平均角速度的绝对值。事件是便于复查的运动峰值，不能单独判断衣料是否相交。

## 复现和验证

`python bake.py` 从相对路径加载源 GLB 和 BVH，要求 NumPy 和 SciPy。`node verify.cjs` 会临时启动本机预览，在 Chromium 中逐帧比较 Three.BVHLoader 读取的源方向，检查非顺序跳转与真实蒙皮脚底，然后输出[浏览器验证数据](./three-check.json)。默认使用本机 Chrome，亦可设置 `CHROME_PATH`。
