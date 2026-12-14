# 第 579 帧与小腿接触的全段实测

## 正式版复测结果

播放器默认的修复缓存为 `c9bc916d…`。显示第 579 帧时，外裙与左小腿的穿入深度从 46.809 毫米降至 0，与右膝从 3.175 毫米降至 0。两侧均未检出相交衣边、相交皮肤边或衣面内部穿入，最近裙摆顶点分别距左、右小腿体表 15.699、15.418 毫米。下一原生帧两侧也为 0，顶点间距分别为 17.207、18.016 毫米。

| 复测项目 | 结果 |
| --- | --- |
| 外裙与双侧小腿、脚 | 全段 1,513 个姿态，左侧由 312 个接触姿态减至 155 个，右侧由 316 个减至 236 个。没有新增或加深的接触姿态。索引 544–634 的 361 个四分之一帧采样均无接触。 |
| 未改时段 | 左侧仍有 5.567–6.000、11.633–12.767、15.917–16.533 秒三段接触，最深 29.400 毫米（11.766549 秒）。右侧仍有较早若干段接触，最深 28.621 毫米（3.166635 秒）。时间边界是已采到的姿态，各区段精确边界见[整段差异](./full-comparison.json)。 |
| 披帛与双侧小腿、脚 | 1,513 个姿态全部为零，和修复前一致。 |
| 裙片自交 | 对相同源服装材料坐标的三角形逐对检查。全段未新增远离相邻接缝的相交面片对，没有计数增加的姿态。全段峰值保持 20 对；目标片段的 361 个加密姿态都是零对。[全段自交](./self-contact.json)和[目标加密自交](./self-quarter.json)保留了排除缝接邻面前后的计数。 |
| 其他身体部位 | 对全部 209 个衣面受到改动的姿态，未检出改动造成的新接触或按当前测量精度增加的穿入深度。改动衣面附近，腰髋峰值维持 0.318 毫米，左臂处峰值由 10.407 降至 4.047 毫米。这些数值只覆盖改变的衣面，完整小腿绝对扫描另列。 |

[全段正式数据](./current-full.json)、[局部正式数据](./current-quarter.json)、[加密 A/B](./quarter-comparison.json)、[其他部位](./other-body.json)、[摘要和来源](./summary.json)。局部加密扫描另含开场坐标校验，因此 JSON 中有 362 行。播放器实际网格可与独立采集的候选结果逐位校验，只有时间、所有骨骼、身体蒙皮数据、外裙、披帛以及腰带顶点都相同，才允许复用测量结果。

## 为什么原报告没有检出

基线为上一次发布的右开衩修正版 `f827e35a…`。显示帧号从 1 开始，因此播放器的第 579 帧是动作数组索引 578，对应 19.266474 秒。下一原生帧为 19.299807 秒。所有距离以毫米计。

| 基线 | 左小腿／脚 | 右小腿／脚 |
| --- | --- | --- |
| 显示 579，索引 578 | 裙面最深 46.809，10 条裙边、226 条身体边穿面 | 最深 3.175，1 条裙边、34 条身体边穿面 |
| 显示 580，索引 579 | 最深 46.288 | 最深 2.644 |
| 整段 1,513 个姿态 | 312 个存在接触，峰值 49.500，索引 564 | 316 个存在接触，峰值 28.621，索引 95 |

两处穿入深度都来自裙子三角形内部。显示 579 时，左侧最深的是衣料三角形 531，最近体表主要由左小腿骨链控制。右侧的小幅穿入位于右膝附近，衣料三角形 288。该帧裙摆没有任何一个渲染顶点位于任一小腿体内。两侧共 14 个相交裙面上的 20 个顶点在上次高抬腿修复前后坐标完全相同。这是以前已有、未纳入整片外裙绝对扫描的接触。旧报告曾针对当时修改过的裙面查找其他部位回归，不能据此推断旧版所有裙面都不穿小腿。

[基线逐帧数据](./baseline-full.json)、[重点帧和面片编号](./baseline-focus.json)和[高频局部数据](./baseline-quarter.json)都来自正式播放器求得的世界坐标。全片检查 745 个原生帧、744 个相邻中点及转身区间另外 24 个时刻。重点片段以约 120 Hz 检查索引 544–634，共 361 个姿态，另有开场坐标校验帧。两组的 182 个共同采样结果一致。基线下披帛对两侧小腿均无接触。

## 检查方法

对每个姿态的全部外裙和披帛渲染顶点、三角形进行检验；保留 Aera 的 Body skin 与 Face skin 共 108,820 个真实皮肤三角形。不使用删除皮肤、相机遮挡或碰撞代理近似最终画面。以三角形全部顶点的蒙皮权重总和分类身体部位。分别检测每条衣边穿越左／右小腿及足部表面，以及身体边穿过布面的全部命中。0.05 毫米内的端点相切不纳入穿面。用整个皮肤检查衣物顶点和交叉衣面的内部采样点，与表面法线朝向和三次体内投票核对，统计向内深度。面内采样以 2.5 毫米为目标间距，最多细分 40 份。几何深度是采样的最大值，不能解释为连续时间、连续表面的严格极值。裙边和皮肤边可能描述同一穿入，两项不可相加当作破洞数。

## 重跑基线

在本目录中执行。先启动 ss 静态服务器。需要本机 Chrome、ss 的 Playwright 依赖和带有 NumPy、Open3D 的 Python 3.12。

```powershell
$env:CALF_BASELINE='1'
node gather.cjs "$env:TEMP/ss-calf-old" half nedo http://127.0.0.1:5237
node gather.cjs "$env:TEMP/ss-calf-old-quarter" calf nedo http://127.0.0.1:5237
Remove-Item Env:CALF_BASELINE
py -3.12 -B absolute.py "$env:TEMP/ss-calf-old" baseline-full.json --workers 8
py -3.12 -B absolute.py "$env:TEMP/ss-calf-old" baseline-focus.json --from-frame 575 --to-frame 583 --workers 1 --detail
py -3.12 -B absolute.py "$env:TEMP/ss-calf-old-quarter" baseline-quarter.json --workers 8
```

## 重跑正式版对照

在同一目录执行。先核对发布资产及已保存结果。

```powershell
py -3.12 -B check.py
```

若要从正式播放器重新采集和独立重算，可使用以下命令。完整的旧版原始快照可按前一节重新获得。

```powershell
node gather.cjs "$env:TEMP/ss-calf-new" half nedo http://127.0.0.1:5237
node gather.cjs "$env:TEMP/ss-calf-new-quarter" calf nedo http://127.0.0.1:5237
py -3.12 -B absolute.py "$env:TEMP/ss-calf-new" current-full.json --workers 8
py -3.12 -B absolute.py "$env:TEMP/ss-calf-new-quarter" current-quarter.json --workers 8
py -3.12 -B compare.py baseline-full.json current-full.json full-comparison.json
py -3.12 -B compare.py baseline-quarter.json current-quarter.json quarter-comparison.json
py -3.12 -B ../../slit-repair/verification/other-skin.py "$env:TEMP/ss-calf-old" "$env:TEMP/ss-calf-new" other-body.json --workers 6
py -3.12 -B ../../slit-repair/verification/self-skin.py "$env:TEMP/ss-calf-old" "$env:TEMP/ss-calf-new" self-contact.json
py -3.12 -B ../../slit-repair/verification/self-skin.py "$env:TEMP/ss-calf-old-quarter" "$env:TEMP/ss-calf-new-quarter" self-quarter.json
py -3.12 -B fold.py "$env:TEMP/ss-calf-new" self-contact.json self-segments.json
py -3.12 -B check.py --write-summary
```
