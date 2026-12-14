# Aera 飞天样衣的 NeDO 缓存

这份记录描述原 NeDO 缓存和此前的试装。当前播放器在衣物绑定后增加了[真实蒙皮接触与整段验证](../skin-contact/README.md)。

裙摆和披帛由本地 tinyNeDO v3 的真实 WebGPU 求解烘焙，胸衣与腰带跟随 Aera。旧齐胸汉服的数据不参与。浏览器播放只需 WebGL，无需实时运行神经网络。

| 核对项 | 本次结果 |
|---|---|
| 动作 | 745 个原生动作帧，24.799752 秒 |
| 裙摆代理 | 前开衩网格，13 × 33，固定腰口的 33 个点 |
| 披帛代理 | 连续布条，53 × 3，两侧肩后各固定 3 个点，尾端自由 |
| 求解 | 2 子步，每子步 5 次神经优化迭代，启用重力、弯曲、自接触、活动胶囊、地面 |
| 输入与求解验证 | [cache.json](./cache.json) 记录 GPU、精度、步长、权重和输入 SHA-256，[verification.json](./verification.json) 核对了两块布料在全部 744 次帧间过渡中均有运动 |
| 成衣实测 | 见[试装复测](../verification/README.md)。缓存中的胶囊距离不能代替真实身体和衣物三角形测试 |

## 形状和接触

[烘焙程序](./bake.js) 对两块独立布料使用同一次求解。在每个姿态上从 3,912 个 Aera 下半身皮肤点构建裙摆的包覆导引，按静止时与变形后的身体高度筛选肢体。这样抬到腰部的脚不会把裙腰拉向脚踝。披帛的[肩部接触](./shoulder-bridge.js)跟随实际肩背皮肤三角形，保留朝体外的弹性偏移。披帛尾触及腿部时施加腿部净空修正。

[局部表面修正](./surface-finish.py) 使用实际衣裙材质坐标和身体三角形修正剩余大腿接触。除了衣物顶点，也采样三角面内与相交边。在修正过大且碰撞深度没有改善时，保留原始形状或降低强度。为了控制突然弹动，额外位移沿时间平滑。在右前开衩修复之前，这一步全片额外位移最大 105.74 毫米。这里允许受到大腿挤压的局部裙腰在神经求解之后抬起，实际最大约 49.41 毫米。缓存说明中关于固定点跟随的表述指前一步的神经求解，肩背的固定点也跟随活动皮肤目标。全身没有任何网格因碰撞而被隐藏或删除。

[shape-check.json](./shape-check.json) 按原生帧比较运动导引、身体接触导引和最终代理，记录布边伸长、裙围和最大位移。初次表面修正后，14.60 秒仍有右大腿穿裙。当前缓存又增加了[右前裙片的滑动与开衩修复](../slit-repair/README.md)。腰带单独读取两圈原有的支撑点。修正区域内保留 NeDO 布面，按姿态重分配右前裙片，未改 BVH、体表或披帛。

[播放代码](./playback.js) 采样原始姿态和 0.1 毫米精度的相对位移，可暂停、倒放或拖动。播放两帧间会对原始动作和残差分别插值，循环回到第 0 帧。

第 579 帧的后续实测发现，CPU 包覆过程可以覆盖 GPU 的碰撞结果，碰撞胶囊和实际腿型之间也存在差异。参见[真实 WebGPU 的逐阶段测量](../calf-repair/research/README.md)与[这次局部修复的范围](../calf-repair/README.md)。

## 本地复算

在本目录运行。需要已安装项目依赖的 ss、桌面 Chrome 与 WebGPU。独立表面修正和几何检查需要 Python 3.12、NumPy、SciPy、Open3D 及 psutil。先确保 ss 的开发服务器在 5237 端口正常提供资源。若 Chrome 不在默认路径，可设置环境变量 CHROME_PATH。

```powershell
node rebake.cjs --fixture
node rebake.cjs --stage=freefit-source
$base = Join-Path $env:TEMP 'ss-freefit-freefit-source'
$capture = Join-Path $env:TEMP 'feitian-source-geometry'
$finished = Join-Path $env:TEMP 'feitian-free-finished'
$env:CACHE_OVERRIDE = $base
node ../verification/gather.cjs $capture half nedo http://127.0.0.1:5237
Remove-Item Env:CACHE_OVERRIDE
py -3.12 -B surface-finish.py $capture $base $finished --pieces skirt --workers 6
# $finished 是开衩修复之前的中间结果。当前演示的最终构建见 ../slit-repair/README.md。
node check.cjs
node shape-probe.cjs
py -3.12 shape-check.py
```

第一条命令在临时目录检验 30 帧合成网格，不写演示缓存。正式运行使用 Aera、实际裙摆、披帛及已重定向的《飞天》。只需快速测试实际衣物时可用 `node rebake.cjs --limit=10`。若要测量发布后的结果，应在采集和表面验证时使用最终缓存。GPU 与浮点计算环境变化时结果可能略有不同。上游 tinyNeDO 的[许可证](../../physics/vendor/tiny-nedo/LICENSE)和[署名声明](../../physics/vendor/tiny-nedo/NOTICE)与权重一同保留。
