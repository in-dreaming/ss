# 第 579 帧的裙摆与小腿

这份记录描述原 NeDO 缓存和此前的试装。当前播放器在衣物绑定后增加了[真实蒙皮接触与整段验证](../skin-contact/README.md)。

[停在第 579 帧](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?frame=579&shot=calf) · [¼ 速看这段动作](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?replay=calf) · [同机位对照和实测](../evidence/inspection.html) · [调查官方是怎么做的](./research/README.md)

播放器的第 579 帧是 BVH 的零起始采样 578，时刻为 19.266474 秒。上一个版本用相交区域的差异判断右前裙片修复是否让其他部位变差。那个检查无法回答整条裙子与小腿原本是否相交。本次对旧版和最终版的完整显示裙面、披帛、两侧小腿和脚重新做绝对相交检测。左右分别统计，衣料面内部也参与深度测量。

旧版这帧左侧穿入 **46.809 毫米**，右侧 **3.175 毫米**。交叉裙面上最近一次绑定修改没有改变这处穿模。多数接触只看布料顶点会漏检。这一帧，左、右小腿对应的最大衣料顶点穿深都是零。上游代码的接触对象、烘焙的中间状态及官方披风实测记录在[机制对照](./research/README.md)中。

## 改动

在原 NeDO 运动上保留腰口和上裙的约束，把屈膝一侧的下摆顺着髋部转动抬起，再在真实大腿和小腿上方寻找可下落的位置。布面相邻层一起运动，避免把侧面开衩一路拉开产生褶间穿透。独立烘焙并冻结的脚本与输入见[构建说明](./solver/README.md)。这项修改针对本件衣裙和该段编舞，没有替换通用碰撞后端。

## 复测结果

| 测量范围 | 修复前 | 当前发布版 |
| --- | ---: | ---: |
| 第 579 帧，左小腿及脚区域的裙面最大穿入 | 46.809 毫米 | 0 毫米 |
| 第 579 帧，右小腿及脚区域的裙面最大穿入 | 3.175 毫米 | 0 毫米 |
| 全段 1,513 个姿态中，裙面与左小腿及脚相交的姿态数 | 312 | 155 |
| 全段 1,513 个姿态中，裙面与右小腿及脚相交的姿态数 | 316 | 236 |

第 579 帧所在片段按四分之一帧间隔测量的 361 个姿态中，裙面、披帛和双侧小腿及脚均未相交，裙片也没有发现非相邻三角面自交。全段 1,513 个抽样姿态中，没有新增小腿相交或测得穿深增加。腰带位置保持不变。仍然存在独立的旧问题，例如 11.766549 秒左小腿穿入 29.400 毫米，3.166635 秒右小腿穿入 28.621 毫米。11.60–11.97 秒之前通过的是大腿与裙、手臂与披帛的检查，这次额外测量揭示了同一时段的小腿问题。

## 证据

- [修复前缓存和版本说明](./baseline/physics/cache.json) · [修复前相邻帧](./verification/baseline-focus.json)
- [最终全片绝对检查](./verification/current-full.json) · [目标片段四分之一帧采样](./verification/current-quarter.json)
- [左右腿与旧版的逐项对照](./verification/full-comparison.json) · [测量方法](./verification/README.md)
- [同机位半速录像](./evidence/frame579-compare.mp4) · [第 579 帧并排静帧](./evidence/frame579.jpg)

## 重建输入和验收

在 ss 根目录将 `$env:PREVIEW_PORT='5237'` 后运行 `node preview/server.mjs`。另开 PowerShell，在 `free-fit` 目录执行。基线包含上一次正式发布的缓存，同一套 BVH 和服装可重建当时浏览器显示的姿态。

```powershell
$env:CALF_BASELINE='1'
$env:CALF_CAPTURE="$env:TEMP/ss-calf-original"
node calf-repair/verification/gather.cjs $env:CALF_CAPTURE half nedo
Remove-Item Env:CALF_BASELINE
$env:CALF_SHAPE_OUTPUT="$env:TEMP/ss-calf-original-shape.bin"
node physics/shape-probe.cjs --calf-baseline
$env:CALF_SHAPE=$env:CALF_SHAPE_OUTPUT
Remove-Item Env:CALF_SHAPE_OUTPUT
```

最终修复的缓存清单 `physics/cache.json` 中的 `calfRepair` 记录了前驱版本和发生改动的帧。播放时不需要 Python 或 WebGPU。重新试装或换角色后，应在真实显示几何上重新做全段绝对检查。
