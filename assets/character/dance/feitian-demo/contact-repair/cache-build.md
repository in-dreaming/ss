# 高模接触残差缓存

本目录的运行时缓存叠加在固定的《飞天》NeDO 缓存和第一版身体截面防穿修正之后。原有骨架、身体、贴图、布料拓扑以及未选中的衣料位置继续由旧管线控制。这个缓存专属当前动作和角色。

## 本次发布的实测结果

缓存的 `offsets.bin` 为 390,976 字节，`cache.json` 为 75,782 字节。二进制数据包含 143,020 个非零整数帧顶点记录，另有 38 个分数帧和 46,217 个非零分数帧顶点记录。SHA-256 为 `451ca98e26526ad8cbcf4d19cf59e7f4a9c788c9f525d21e331380d390d82fec`。

- 整段 745 个源帧、10,619,975 个高模顶点位置中，浏览器属性相对最终离线几何的最大误差为 0.000123 毫米。第 348、359 帧各四个部件的 WebGL2 position 缓冲区与当前 Three.js 属性完全一致。分数帧的端点、节点及节点间中点实测最大误差为 0.000212 毫米。
- 744 个半帧中有 708 个的高模点集原始字节未变。对其余 36 个半帧的三个分区逐个比较，没有新增穿越边计数、超过 2 毫米的顶点计数或超过 0.05 毫米的最深穿入增量。原舞段在若干时刻仍有既存穿插。半帧通过只代表所测指标没有回退。
- 在第 336 至 373 帧，用相同的全体 14,255 个顶点测量真实世界运动。逐个源帧的衣料移距 P99 为 100.993 → 101.054 毫米，峰值保持 150.202 毫米。以四分之一帧步进，衣料移距 P99 为 25.799 → 25.980 毫米，峰值从 109.689 毫米增至 119.150 毫米。运动不完全等同于旧版。

原始记录见 [GPU 回读](../verification/repair/gpu-playback-check.json)、[分数帧插值](../verification/repair/fractional-playback-check.json)、[全片半帧复测](../verification/repair/half-frame-check.json)、[源帧实际运动](../verification/repair/actual-motion.json)和[四分之一帧实际运动](../verification/repair/actual-motion-quarter.json)。后者覆盖 149 个均匀采样，还分别比较 11.60 秒和 11.97 秒与紧邻采样的移距，避免将不等间距的帧纳入均匀步长的二阶差统计。

## 重建与验证

在 ss 的预览服务运行时，打开本目录的终端。以下命令将大体积的中间量放在仓库之外。需要本机 Chrome、ss 自带的 Three.js 和 Playwright、Python 3.12、NumPy/SciPy、Open3D。

```powershell
$w = "$env:TEMP/feitian-repair-input"
$skin = "$env:TEMP/feitian-posed-skin"
node extract.cjs $w
node ../tools/gather.cjs $skin http://127.0.0.1:5237 1 finished
# 求解、约束关键姿态并选择连续的局部修正，见 rebuild.md。
# 正式包使用通过边界复测的整数结果和最终的分数帧数据。
py -3.12 pack.py $w --candidate "$w/focus-local-seams-bounded.f32" --knots ./release-knots.npz --out "$w/replayed-release"
node verify-cache.cjs $w "$w/replayed-release" http://127.0.0.1:5237 all "$w/focus-local-seams-bounded.f32"
```

[动作修正重建说明](./rebuild.md)给出从输入到整数候选的步骤。若选择其他候选，请在 pack.py 和 visual-quality.py 传入同一个 `--candidate`。verify-cache.cjs 默认以工作目录里的 `repaired.f32` 为参考，也接受第五个参数传入最终候选的绝对路径。请确保相同版本的基底和输入文件，烘焙所用的源文件指纹保存在缓存清单中。

如果帧间检查发现接触，可以通过 `pack.py --knots 修正.npz` 添加分数帧。NPZ 的 `frames[K]` 按升序存放互异的零基非整数源帧索引，例如 348.25、348.5。以世界米制 float32 存放的 `offsets[K,N,3]` 是相对原修正插值之后仍需要追加的位移，顶点顺序与 `cloth.f32` 相同。每个整数区间可有多个样本，程序在它们之间分段线性插值，区间两端的追加量始终为零。没有列入任何区间的时间保持原缓存行为。分数帧和整数帧使用相同的稀疏量化格式，并写入同一个带校验的二进制文件。

可先输出到独立目录试验，不替换正在使用的演示缓存。以下命令检查整数端点、全部分数帧及每两个节点的中点，与独立计算的期望位移逐顶点比较。

```powershell
py -3.12 pack.py $w --candidate "$w/候选.f32" --knots "$w/帧间修正.npz" --out "$w/试用缓存"
node verify-knots.cjs $w "$w/试用缓存" "$w/候选.f32" "$w/帧间修正.npz"
```

## 顶点与时序

提取覆盖胸带 3,497 点、左袖 4,772 点、右袖 4,790 点，以及 1,196 个接缝过渡点，共 14,255 个高模顶点和 26,451 个三角面。UV 接缝按 0.01 毫米精度的位置连接用于扩展五圈邻接范围，每个实际渲染顶点仍保留各自的索引。其余衣物、全部身体和面部不做这一步位移。

- `cloth.f32` 是世界米制小端 float32，形状为 `(745,14255,3)`。采集重放源动作、NeDO、高模传递和旧版几何修正，按源帧索引写入。旧版独立审计所用的 2,682 个采样点在全部 745 帧上与这里的对应顶点完全相等。
- `topology.npz` 包含 `rest`、`triangles`、`region` 及 `distance`。前三者供离线几何求解使用，`distance` 是距原始检测分区的焊合边圈数。输出 `repaired.f32` 与输入同形状。
- `pack.py` 对输出减输入，把 XYZ 分量四舍五入为 0.025 毫米单位的有符号 16 位整数。每帧只保存非零位移的顶点，其索引升序差分编码。20 帧构成一个独立 gzip 压缩块，整个舞段用一个二进制文件和一个 JSON 清单。生成时解码所有块并逐点检查误差。
- `playback.mjs` 在加载时解压缓存，播放时只访问相邻两帧并线性插值。每次先执行原本的衣物更新，随后调用一次 `repair.apply(seconds)`。浏览器不需要下载 127 MB 的中间浮点序列。只旋转改动网格附近的法线，旋转量取自相邻三角形位移前后的面积加权法向。未重新平滑整件衣物。
- `verify-cache.cjs` 比较 745 帧全部被选顶点的 Three.js 位置属性和离线输出，另外在第 348 和 359 帧实际绘制后，从 WebGL2 的 position 顶点缓冲区读回四个高模部件。缓存实际大小、量化误差、GPU 回读误差和复核哈希分别在 `cache.json` 和 `playback-check.json` 中。
- `visual-quality.py` 检查新增修正的相邻帧位移、一阶和二阶差分、相对原画面的衣边伸长/收缩，以及同一网格 UV 重复点的新增开缝。统计记录极值帧、实际顶点号和局部区域，可与穿插测试分别核对。
- `py -3.12 actual-motion.py $w "$w/候选.f32" 实际运动.json --window 336 373` 比较同一组顶点在实际衣料上的逐步位移和二阶差。结果分别列出原版和修正版的分位数及其逐点差值，其中包括角色自身的舞蹈运动。还可传入 `--subframes "$w/subframes" --knots "$w/帧间修正.npz"` 对已采集的均匀四分之一帧子序列进行同种检查。
- 需要区分 NeDO 输出和旧版截面修正时，运行 `node capture-raw.cjs $w`。生成的 `raw-cloth.f32` 与 `cloth.f32` 用同一顶点和帧索引，前者停在旧版防穿修正之前。
- 用 `node capture-half.cjs "$w/half" . http://127.0.0.1:5237 all` 和 `py -3.12 check-half.py "$w/half" $w half-frame-check.json` 检查全片 744 个半帧。脚本在浏览器里重放旧版和当前修正，用顶点坐标的原始字节确认未改动的时刻。它把有变化时刻的身体及面部蒙皮、两版衣料分别保存下来，供独立的顶点深度和边穿越检查。报告中的碰撞数量累计仅覆盖有变化的时刻。
- 若半帧报告中的某分区出现回退，可运行 `py -3.12 guard-halves.py $w "$w/候选.f32" "$w/帧间修正.npz" "$w/half" half-frame-check.json "$w/半帧复核后.npz"`。它从当前位移开始逐步衰减，首次通过几何检查后在该范围内细化，仅替换这个分数帧的对应分区。修改会随插值影响相邻两段，其余已存在的采样值保持原样。应以新的 NPZ 重新打包并重新实测。
