# 《飞天》高抬腿修复的 A/B 复测

这是右前开衩版本的历史复测。当时针对其他身体部位仅检测更动的衣料三角面，不能排除未变裙面已有的穿透。第 579 帧及当前版本的两侧小腿绝对检查请见[独立报告](../../calf-repair/verification/README.md)。

以旧发布缓存 `08d55215…` 为基线，在同一个 ss 网页播放器中，重新采集最终发布缓存 `f827e35a…`、绑定 `32e55dac…` 和渲染代码 `6f45c061…` 的实际世界坐标。两组使用相同 Aera、体表、舞步、时间和未遮罩的皮肤三角面。[摘要和文件指纹](./summary.json)包含最终采集的全部资产摘要。

| 项目 | 旧版 | 这次修复 |
| --- | --- | --- |
| 14.599854 秒，第 438 个零起始帧，右裙面穿入右大腿 | 75.274 毫米 | 0 毫米，裙摆顶点至右大腿最小 25.545 毫米 |
| 14.600000 秒，播放器小数时间 | 75.237 毫米，另有右小腿／脚部穿入 48.909 毫米 | 这两处均未检出双向穿面或内部采样穿入。裙摆顶点至右大腿最小 25.574 毫米 |
| 全段 24.799752 秒的 1,513 个姿态 | 右大腿 105 个穿入姿态，左大腿 0 个 | 双侧均为 0。全段最小单向顶点间距为左大腿 6.817 毫米、右大腿 8.957 毫米 |
| 高抬腿加密采样 | 211 个姿态右大腿穿入 | 双侧大腿均为 0。254 个高抬腿采样中右侧测得的最小顶点间距为 9.416 毫米 |
| 腰带与裙头 | 1,154 个腰带顶点。92 个上缘裙头顶点与腰带间距的全段最大值为 13.957 毫米 | 1,746,002 次腰带顶点测量坐标逐位相同。上缘间距的全段最大值为 15.370 毫米。14.599854 秒的中位数为 1.379→1.355 毫米，最大值为 11.999→12.702 毫米 |

## 其他帧是否变差

- **其他人体部位。** 对发生位移的实际裙面和原裙面使用相同的双向穿面、蒙皮分区和内部采样。旧版右小腿／脚部在 105 个姿态被穿入，新版为 0。腰髋已有的接触仍有 149 个姿态，最深 28.040→20.820 毫米。左小腿／脚仍有 3 个，最深 13.736→13.723 毫米。没有新的接触姿态，按这套测法，逐姿态的最大穿入深度均未增加。该结论针对修改所及的裙面，不能据此断言整件服装与所有体表处处没有接触。[其他部位](./other-body.json)和[精确时间](./other-body-exact.json)分开保存。
- **披帛与手臂。** 披帛、手臂组织和骨骼矩阵全部逐位一致。右侧原有 9 个轻微接触采样、最深 1.306 毫米，左侧无接触。11.60–11.97 秒的 46 个转身姿态都没有手臂或大腿穿入。详见[全段记录](../../calf-repair/baseline/verification/contact.json)和[连续采样区段](../../verification/contact-intervals.json)。
- **裙头与腰带。** 测到的腰带网格没有移动，裙头可以随裙片稍向外或向下转动。上缘最大距离相对于同一旧姿态的最大增量为 4.130 毫米，发生在 13.733196 秒。较早候选版在 14.166525 秒曾有 37.038 毫米的腰部接缝间距，正式版该时刻 13.957→13.957 毫米。[腰部逐姿态测量](./belt-gap.json)另列真正的第 0 行及其相邻 0.2 个材料行，记录的是无符号距离。
- **裙片之间。** 两侧测量使用同一份服装材料坐标和相同三角形编号。排除腰头相邻缝片后，发生非相邻裙片相交的姿态总数为 68→67，单个姿态最大相交三角形对数为 31→20。仍有 12 个姿态的相交对数增加，例如 14.5831875 秒 5→15，14.099859 秒从零增加一对。14.599854 秒为 10→10，两组涉及的三角形不同。即使保留腰头左右边缘在同一缝合位置的接触，单姿态峰值也由 60 降至 20，逐姿态未见相交对数增加。13.5165315–15.9831735 秒之外，新增的两种腰头面片接触均退化为共享点，测得交线长度小于 0.001 毫米。高抬腿段新增非共面交线最长 43.776 毫米，这是交线长度，无法换算为布料穿入深度。[自交逐帧数据](./self-contact.json)和[新增交线测量](./self-segments.json)均可复查。

全段采样包括 745 个原生帧、744 个相邻中点及转身增加的 24 个时刻。高抬腿另查约 120 Hz 的 254 个姿态（含精确 14.6），同时在报告中保留第 0 帧作为坐标校验，共有 255 行。原始三角形边界近 0.05 毫米的相切和共面重叠不计入人体穿面。裙片自交使用 Open3D，原始计数也包含 UV 接缝、里衬和包边点接触，不能直接解释成可见瑕疵数。离散采样及三角形内补点均有分辨率限制。顶点到体表的最近距离不等同于任意两条边的精确最小间隙。

## 重跑

在本目录中执行。需要 Python 3.12、NumPy、Open3D、ss 安装的 Playwright 和本地 Chrome。先启动 ss 静态服务器，示例使用 5237 端口。

```powershell
# 快速验证现有报告、源码和发布资产的 SHA-256
py -3.12 -B check-delta.py

# 从同一播放器分别采样旧版和当前正式版，原始大文件放在系统临时目录
foreach ($scope in 'half','kick','exact') {
  $env:SLIT_BASELINE='1'
  node gather.cjs "$env:TEMP/feitian-old-$scope" $scope nedo http://127.0.0.1:5237
  Remove-Item Env:SLIT_BASELINE
  node gather.cjs "$env:TEMP/feitian-new-$scope" $scope nedo http://127.0.0.1:5237
}
$old="$env:TEMP/feitian-old-half"
$new="$env:TEMP/feitian-new-half"
py -3.12 -B delta.py $old $new baseline/verification/contact.json ../../verification/contact.json full-comparison.json --workers 8
py -3.12 -B ../../verification/intervals.py
foreach ($scope in 'kick','exact') {
  py -3.12 -B delta.py "$env:TEMP/feitian-old-$scope" "$env:TEMP/feitian-new-$scope" "baseline/$scope.json" "$scope-contact.json" "$scope-comparison.json" --workers 4
}
py -3.12 -B belt-gap.py $old $new belt-gap.json --transfer ../../garment/transfer.bin
py -3.12 -B other-skin.py $old $new other-body.json --workers 6
py -3.12 -B other-skin.py "$env:TEMP/feitian-old-exact" "$env:TEMP/feitian-new-exact" other-body-exact.json --workers 1
py -3.12 -B self-skin.py $old $new self-contact.json
py -3.12 -B self-details.py $new self-contact.json self-segments.json
py -3.12 -B check-delta.py --write-summary
```

[整段差异](./full-comparison.json)、[加密差异](./kick-comparison.json)和[两种 14.60 秒差异](./exact-comparison.json)都按同一姿态对齐。人体部位的穿入深度取衣料渲染顶点以及相交渲染三角形内部的采样结果。对完全相同的几何可复用已经验证的姿态。变化的姿态按同一算法重新测试。旧版使用 [冻结的原始缓存、绑定与播放器](./baseline)，无需更换仓库内的正式资源。