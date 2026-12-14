# Aera 小腿与足部的蒙皮碰撞表面

本目录把 Aera 已显示的身体三角面作为碰撞几何。每侧 9452 个面，按膝、小腿、踝、足、趾分区。腰带、衣物与 BVH 均未改动，映射也不含任何时间、动作或帧号条件。碰撞体负责提供几何，消费端仍需在物理子步更新位置、检测和求解接触。

## 区域覆盖

| 每侧区域 | 原始三角面数 | 分区依据 |
|---|---:|---|
| 膝 | 1330 | 包含下段大腿和近端胫骨，以防屈膝时碰撞面在膝窝处截断 |
| 小腿 | 1522 | 小腿长轴中段，使用真实小腿肚和胫骨轮廓 |
| 踝 | 1332 | 胫骨远端和踝关节周围 |
| 足 | 1175 | 从踝前方至跖趾关节附近的实际足面 |
| 趾 | 4093 | 包含五趾的实际三角面 |

`build.py` 从原 GLB 的蒙皮权重、静止位置、逆绑定矩阵计算材料分区。它补回了旧审计把 `middletoe`、`indextoe`、`ringtoe` 误分到手部的 4544 个趾面，并包含靠近膝盖的 984 个大腿过渡面。旧审计的 13376 个下腿面全部保留。合计 18904 个面、10164 个原始顶点；不焊接接缝，不膨胀，不改变绕序。分区边界只用于查询；相邻区合并时仍使用同一套连续的原版表面。[材料映射和源资产校验值](./topology.json)

## 调用

```js
import { createLowerLimbCollider } from './skin-contact/calibration/lower-limbs.mjs';
const leg = await createLowerLimbCollider(THREE, actor);
// 将角色设置为本物理子步需要的骨骼姿态后调用。世界坐标单位为米。
leg.sample();
const { positions, previousPositions, indices, regions, regionNames, bounds } = leg;
// 跳帧、倒放或重新进入动画时，主动清除前一姿态轨迹。
leg.sample({ reset: true });
```

`positions` 和 `previousPositions` 是可复用的 `Float32Array`；需要保存时自行复制。`indices` 每三个索引组成一个三角面，`regions` 是每个面所属区域的下标。`sourceVertexIds`、`sourceFaceIds` 保留 Aera 原身体的对应编号。`bounds` 是当前姿态各区的世界包围盒。它既没有覆盖旋转中的所有中间姿态，也不等于连续碰撞检测。计算接触时可在两个姿态间细分，或使用有运动界的扫掠测试。

```python
from surface import LowerLimbSurface
leg = LowerLimbSurface.load()
pos = leg.sample(posed_body_world)
faces = leg.indices[leg.filter_faces(side='left', parts=('ankle', 'foot', 'toe'))]
triangles = pos[faces]
```

双侧小腿面在大腿处开口。接触检测可在这些三角面上执行双向边面查询；需要带符号体内深度时，使用完整角色的封闭表面做内外判定。若更换角色、身体 LOD 或重新导出而改变索引，应从新资产重建映射，并重新确认解剖分区。

## 验证

在 ss 提供本地预览服务、Chrome 和项目依赖已安装的环境下运行。默认服务地址为 `http://127.0.0.1:5237`，可用 `SS_URL` 指向其他端口。

```powershell
py -3.12 -B build.py --out "$env:TEMP/lower-limb-topology.json"
node verify.cjs "$env:TEMP/lower-limb-validation.json"
```

[完整验证结果](./full-validation.json)覆盖《飞天》745 个原生帧、相邻帧中点及四个额外的精确时间，共 1493 个姿态。对每个碰撞顶点逐一比对 `SkinnedMesh.getVertexPosition` 转世界坐标的结果，共 15174852 次比对，最大误差 0.000133 毫米，均方根误差 0.0000345 毫米。渲染与碰撞使用相同的三角面和绕序，因此面内任意重心插值的误差也受最大顶点误差约束。每个区域包围盒均包含自身全部顶点，且相邻采样保存的上一姿态位置完全一致。本机采一次约 0.54 毫秒，只涵盖位置和包围盒更新，不含服装求解。

原演示使用从膝至踝部分长度的 48 毫米半径胶囊。界面第 579 帧，左小腿中段有原始皮肤顶点比胶囊表面远 26.1 毫米，左脚趾顶点距离该胶囊表面为 152.7 至 229.9 毫米。这些数字只描述旧碰撞体未覆盖的真实皮肤空间；服装穿深另由[实际服装审计](../verification/absolute.py)测量。