# 《飞天》全段接触验证

[正式测量与文件 SHA-256](summary.json) · [整段 1,513 个时刻](current-full.json) · [四分帧](current-quarters.json) · [独立三分帧](current-thirds.json) · [精确锚点](current-anchors.json)

## 运行基线与现行版本

本次 A/B 始终使用同一位舞者 Aera、同一个动作、同一件开衩衣裙与同一条 NeDO 缓存（SHA-256 以 `c9bc916d` 开头）。现行播放器额外读取 `skin-contact/displacements.bin`（SHA-256 以 `faf9381d` 开头）。发布后另起浏览器，不拦截任何请求，重新读取最终裙面、披帛、蒙皮矩阵和真实可见腰带。对采用候选版本已测数据的文件，逐字节比较发布前后两次浏览器采集的数据和索引，同一时刻的所有几何都必须相同。`validation` 记录这个检查的文件指纹。

- 全段有 745 个原生姿态；`current-full.json` 使用 1,513 个原生、半帧和转身加密时刻，与旧验证可一一对齐。
- `current-quarters.json` 对全段按原帧间隔的四分之一采样，共 2,982 个时刻，包含首尾及五个精确小数秒。`current-thirds.json` 另检查每个原帧区间的三分之一、三分之二处与首帧，共 1,489 个姿态。除首帧外，这两套网格没有重叠。
- `current-anchors.json` 分开检查十进制指定秒数、与其接近的原帧，以及显示帧 579 前后的索引。播放器帧号从 1 开始，原始采样的 `frame` 从 0 开始。显示第 579 帧对应 t=19.266474 s，原始第 438 帧 t=14.599854 s 与十进制 14.600000 s 分开检查。
- `current-thigh-anchors.json`、`contact.json`、`thigh-quarters.json` 延续此前的大腿与披帛/手臂检查。披帛与手臂使用独立指标，不能用裙子与小腿的数据推断披帛是否缠住手臂。

## 怎样判断穿模

检查实际绘制的全部裙子、披帛三角形和顶点。下肢区域直接引用原始角色皮肤的 18,904 个三角面；左右各 9,452 面，分别覆盖膝、小腿、踝、脚、趾。校准时核对每一个角色原始面索引和三个顶点，补回旧按骨名分类遗漏的脚趾与膝边缘。[校准说明](../calibration/README.md)和[拓扑定义](../calibration/topology.json)保留映射。旧版报告的分区与本次不同，A/B 表采用相同的新分区重测两边。

1. 对两组实际三角网格逐方向投射有限边段，检查裙边穿皮肤、皮肤边穿裙面；边段端点保留 0.05 mm 的数值容差。
2. 对每个服装顶点及被穿过三角形的内部采样，使用完整身体和脸的 108,820 个皮肤三角形进行法向与封闭体内外判定。穿过三角形按标称 2.5 mm 间距进行重心采样，每条边最多 40 等分。任何双向交叉、或超过 0.01 mm 的内部深度均计入接触。`minVertexClearanceMm` 是服装顶点到该侧皮肤的最短距离，不能当作三角面连续最短距离。
3. `cross-check.mjs` 另外使用双精度有限线段/三角形测试，独立验证裙子与下肢及大腿的双向交叉。它只报告边交叉。`absolute.py` 的体内检验可检出无边界交叉的单个内部顶点。
4. 对比所有 1,154 个可见腰带顶点、裙子上缘的 92 个顶点、披帛、骨架与身体。自交使用两版本相同的材料邻接图，排除缝合腰口的相邻面；统计所有非邻接裙片面，而非仅选修正区域。`other-body.json` 在每个姿态对所有至少一个顶点变动的裙面，逐侧复查手臂、躯干、头颈的新增或加深接触。完全相同的三角形与身体不会因本次修正产生新交叉。

在相同的下肢分区，旧版 745 个原生姿态有 183 个时刻穿入任一侧（左 68、右 118）；1,513 个姿态有 384 个时刻裙子与任一侧下肢接触（左 155，右 236）。在 2,982 个姿态上有 729 个时刻接触（左 269，右 476）；同一时刻可能同时接触双腿。最大深度分别是左 29.400 mm（11.766549 秒）、右 28.665 mm（3.17496825 秒）。这两套网格均未测到披帛穿入下肢。三分帧持出网格在 20.555350 秒测出披帛轻擦左小腿，原始和现行均为 0.053 mm、5 条披帛边；原始皮肤与披帛顶点在全部 1,489 个姿态上逐字节相同。见 [ribbon-holdout.json](ribbon-holdout.json)。

最终版在 1,513、2,982 和 1,489 各套姿态上的裙子对双侧下肢均为零交叉，服装顶点和内部采样最大穿深均为 0 mm。2,982 个四分帧时刻中，2,148 个最终姿态与已完整测过的初版修正逐字节相同，其余 834 个全量重测。独立发布采集逐字节证明实际播放器与这些完整测量使用同一裙面、身体和腰带。

## 重点复现

| 播放时间 | 旧裙子最大穿深 | 修复后同侧穿深 | 修复后最近裙子顶点 |
| --- | ---: | ---: | ---: |
| 3.170000 秒，右踝/脚 | 28.602 mm | 0 mm | 24.452 mm |
| 11.770000 秒，左踝/脚 | 29.227 mm | 0 mm | 28.417 mm |
| 11.970000 秒，左踝/脚 | 24.778 mm | 0 mm | 23.686 mm |
| 14.600000 秒，右下肢 | 0 mm | 0 mm | 17.948 mm |
| 显示帧 579，右下肢 | 0 mm | 0 mm | 15.418 mm |

在精确 14.60 秒和显示帧 579，实际 671 个裙面顶点均与基线逐字节相同。14.60 秒右大腿的最近裙子顶点为 25.574 mm，显示帧 579 为 20.136 mm。整个四分帧序列的骨骼、身体、披帛、可见腰带与裙子上缘也逐字节保持不动。

在 2,982 个四分帧时刻，未修改的披帛仍在 17 个时刻碰到右臂，原始与现行的最深值均为 1.306 mm（20.799792 秒）。左臂未与披帛接触。这与裙子及手指的碰撞是两项独立测量。

## 对裙形与运动的影响

四分帧序列中有 951 / 2,982 个姿态改变了裙面。最大局部位移为 238.035 mm，发生于 11.899881 秒；3.17 秒和 11.77 秒的最大位移分别为 146.260、176.577 mm。原帧之间的最大单顶点步长由 113.441 mm 增至 117.636 mm，后者发生于 11.966547 秒。最大二阶位移保持 128.050 mm。最极端的一条短边由 4.555 mm 增至 13.125 mm。布料形状和速度会因此发生可见变化。

四分帧检查中，带非相邻材料自交的姿态从 134 个降至 126 个，任一时刻最多有 23 对；没有新增面配对，也没有姿态出现更多配对。自交仍有既存残留。逐帧详情见 [self-contact.json](self-contact.json)、[motion.json](motion.json)。采样仅覆盖以上时刻，不能证明任意连续时刻无交叉。此报告只验证当前角色、裙装和动画。更换动作或蒙皮后应重新求解并复测。

## 手指保护与局部裙褶

较早的修正曾让原本分离的裙面在 12.25821075 秒擦入左无名指末节，并在 12.42487575 秒将原有左手接触由 5.402 mm 加深到 6.759 mm。最终版本在靠近运动中的手指或躯干时限制修正量。对所有曾变差的代表位置，逐个核对原始裙面 ID：7 个左手时刻和 1 个右手时刻的相关三角形，其所有角点均恢复到未修正版的精确坐标。该区域原有的交点会保留。整个四分帧网格上，对比初始 NeDO 解，951 个姿态有裙面变化。所有实际变动的裙面都没有碰到任一侧手臂、手指、躯干或头颈；保留的裙面与身体在相同时间逐顶点一致。对这些时刻的其余变动面也另做双向交叉及体内检查。[旧版手指位置](reference-arm-locations.json)、[最终精确复测](arm-focus.json)、[全段其他部位](other-body.json)。

比较真实相邻裙面的法向夹角，较早候选在 11.8832145 秒将裙身中段一条边由 4.20° 折至 161.01°；最终版本为 10.59°。下摆仍有新的局部褶：11.8165485 秒装饰带附近的一条边从 8.54° 增为 138.46°。最终版相对早期平滑方案共有 301 个“边和时刻”的夹角变化超过 30°，其中多次可以来自同一条边。夹角变化表示形状变化，不能等同于自交或穿入皮肤。[逐候选对照](guard-history.json)、[全段折角](shape-vs-r2.json)。

## 复现

在 `free-fit` 目录运行。浏览器采集需要本地 ss 服务（默认 http://127.0.0.1:5237）、Chrome、仓库的 Playwright，以及 Python 3.12、NumPy 和 Open3D。正式文件的源 SHA、区域校准与测量可先用已有报告复核。

```powershell
py -3.12 -B skin-contact/verification/check.py --require-clear
$v = 'skin-contact/verification'
$root = Join-Path $env:TEMP 'ss-feitian-contact-repeat'
foreach ($scope in 'half','quarters','anchors','thirds') {
  $dir = Join-Path $root $scope
  node "$v/gather.cjs" "$dir" $scope nedo
  py -3.12 -B "$v/absolute.py" "$dir" "$dir/lower.json" --workers 8
  node "$v/cross-check.mjs" "$dir" "$dir/leg-crossings.json" lower
  node "$v/cross-check.mjs" "$dir" "$dir/thigh-crossings.json" thigh
}
$env:SKIN_BASELINE = '1'
node "$v/gather.cjs" "$root/baseline" quarters nedo
Remove-Item Env:SKIN_BASELINE
py -3.12 -B "$v/absolute.py" "$root/baseline" "$root/baseline/lower.json" --workers 8
py -3.12 -B "$v/compare.py" "$root/baseline/lower.json" "$root/quarters/lower.json" "$root/difference.json"
py -3.12 -B "$v/primary-grid.py" "$root/quarters" "$root/thigh-and-arm.json" --workers 8
py -3.12 -B "$v/other-body.py" "$root/baseline" "$root/quarters" "$root/other-body.json" --workers 8
py -3.12 -B "$v/motion.py" "$root/baseline" "$root/quarters" "$root/motion.json"
py -3.12 -B slit-repair/verification/self-skin.py "$root/baseline" "$root/quarters" "$root/self-contact.json"
```
