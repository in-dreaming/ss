# 《飞天》高抬右腿的开衩修复

本页记录 14.60 秒那次修改的对照版本。若查看新发现的第 579 帧小腿接触、当前版本全片小腿数据及其修复，请见[小腿修复记录](../calf-repair/README.md)。

[在播放器中慢放高抬腿](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?replay=kick) · [停在精确的 14.600 秒](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=14.60&shot=legs) · [修复前后录像，半速](./evidence/kick-compare.mp4) · [整段动作实录](../evidence/feitian-full.mp4)

![同机位的 14.600 秒，左为修复前，右为修复后](./evidence/kick-14.60.jpg)

## 修改范围

《飞天》高抬右腿时，原先固定在正前方的布面横切大腿，膝盖下方的裙边也穿过小腿。显示网格中另有八个左侧开衩顶点错误地接在右侧，一旦开衩张开，连接它们的十个三角面便会跨过裁口。

当前版本沿用同一套 Aera、BVH、NeDO v3 布料缓存、衣物三角形和材质。先纠正左右裁边，再让右前裙片在高抬腿时沿着腰带下方滑动，分散收褶。膝盖以下的裙片另留出小腿经过的空间。腰带的位置和朝向继续取自原来的两圈支撑点，独立于滑动的裙片。左开衩靠腰的四个顶点另外缝回原腰带支撑位置，腰口以下的左裁边跟随自身裙片。身体和披帛均完整保留。

这是原 NeDO 求解之后、针对这套衣裙和这段编舞做的局部约束修正。换动作、换角色或换衣料后应重新求解与检查。播放器的“仅动作导引”模式可用于比较。

## 结果

| 检查 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 14.600000 秒，右大腿的裙面最大穿入 | 75.237 mm | 0 mm |
| 14.600000 秒，右小腿或脚的裙面最大穿入 | 48.909 mm | 0 mm |
| 1,513 个全段测点中右大腿与裙面相交 | 105 | 0 |
| 14.599854 秒，从腰口向下两排处两侧裁边的直线距离 | 169.1 mm | 365.1 mm |
| 14.599854 秒，裙腰上缘至腰带最远处 | 12.00 mm | 12.70 mm |
| 11.60–11.97 秒，披帛与手臂、裙面与大腿相交 | 0 / 46 | 0 / 46 |

原生帧 14.599854 秒与播放器精确跳转的 14.600000 秒都经过检查。开衩宽度是两侧裁边各取三个显示顶点后，两组中心的直线距离。全段腰带的 1,154 个显示顶点与原版逐点一致。上缘裙布可以在腰带下滑动，92 个上缘顶点到腰带的全片最远距离由 13.96 增至 15.37 毫米。原有的右披帛与手臂浅碰保持不变，最深 1.31 毫米。躯干仍有原有接触，未测出新增或加深。

裙片本身仍有折叠自交。使用一致的材质坐标，并排除缝在同一段腰带下的相邻布面后，1,513 个姿态里有 12 个布面自交对数增加，集中在高抬腿时。14.100 秒从 0 对增为 1 对，14.583 秒从 5 对增至 15 对。整段单姿态峰值从 31 对降到 20 对。高抬腿区间以外，新增的相遇只在缝口端点，未测到新增的有限长度穿面线段。[线段实测记录](./verification/self-segments.json)区分点接触和实际穿面。三角面对数可定位折叠，不能换算为穿透深度。

## 验证方法

在同一机位由网页实际渲染改动前后两版。几何检查采用同一姿态下的衣料网格和 Aera 蒙皮，既测衣边穿过皮肤，也测皮肤边穿过裙面，并在相交的衣料三角形内部补采深度。原生帧、相邻帧中点、转身加密采样共 1,513 个姿态。高抬腿另外按四分之一动作帧检查并加入精确的 14.600 秒，两组采样有重合。离散结果不能排除所有采样时刻之间的接触。

- [全段逐姿态接触测量](../calf-repair/baseline/verification/contact.json) 和 [改前改后逐项对照](./verification/full-comparison.json)
- [高抬腿加密对照](./verification/kick-comparison.json) 和 [精确时刻的数据](./verification/exact-contact.json)
- [腰带与裙口的间距](./verification/belt-gap.json)、[其他身体部位](./verification/other-body.json)和[衣料自交](./verification/self-contact.json)
- [右前布面形变及开衩宽度](./evidence/shape.json) 和 [WebGL 发布校验](../evidence/release-check.json)
- [几何测量定义、其他已知接触](../verification/README.md)

## 复现

在 ss 根目录设置 `$env:PREVIEW_PORT='5237'` 后执行 `node preview/server.mjs`。保持服务运行，在第二个 PowerShell 窗口从 `free-fit/slit-repair/panel` 按[裙片构建说明](./panel/README.md)重建临时缓存。脚本从[修复前冻结的版本](./verification/baseline/physics/cache.json)和原始服装取数。腰带数据可在 `free-fit` 下运行 `py -3.12 slit-repair/belt/pack.py slit-repair/verification/baseline/physics` 重新导出。

裙片的中间结果保存在系统临时目录。收腿阶段另用原腰部局部体表法线，在极小区域补加最多 1.55 毫米的间隙，避免既有躯干接触加深。以下命令在 `free-fit` 目录运行。发布命令会替换本演示缓存，比较其他方案时可只运行前两步，保留不同的输出目录。

```powershell
$restored = "$env:TEMP/ss-freefit-slit-drape-smooth"
$finished = "$env:TEMP/ss-feitian-finished-waist"
$stage = "$env:TEMP/ss-feitian-release"
py -3.12 slit-repair/tools/waist-clearance.py $restored $finished
py -3.12 slit-repair/tools/stage-release.py $finished $stage --implementation panel --entry fade.py --transfer garment/transfer.bin --tail-source slit-repair/tools/waist-clearance.py
node physics/publish.cjs $stage
node physics/check.cjs
```

`garment/build.py` 生成最终左右裁边映射。发布验证会核对供腰口使用的渲染绑定、基础缓存、约束源码和独立腰带文件的校验值。完整动作录像、转身慢放和开衩的同机位对照均从最终播放器录制。
