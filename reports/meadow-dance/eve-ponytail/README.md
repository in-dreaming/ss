# EVE 的《飞天》马尾对照

[第 333 帧同机位并排图](comparison.jpg) · [第 321–366 帧侧倾与转身，15:40](ponytail-comparison.mp4) · [11.60–11.97 秒转身慢放，08:10](turn-comparison.mp4)

左侧马尾固定在头骨，右侧是 tinyNeDO。第 333 帧（11.07 秒），舞者侧倾，固定的发束随头横甩，动态发束向地面垂落。两侧共用垭口相机光心、相同焦距与太阳。顺光视频以半速回放 46 个原生姿态，晨光转身以三分之一速度回放 23 个按 60 Hz 采样的姿态。

| 实际渲染网格的采样 | 姿态数 | 固定马尾与披帛相交 | 动态马尾与披帛相交 | 动态马尾与其他 8 个对象相交 |
|---|---:|---:|---:|---:|
| [整段原生帧](mesh-audit.json) | 745 | 309 | 0 | 0 |
| [相邻原生帧间的全部半帧](half-frame-audit.json) | 744 | 313 | 0 | 0 |
| [第 349–360 帧间额外的四分之一、四分之三位置](turn-subframes.json) | 22 | 0 | 0 | 0 |

对照取自播放器实际变形后的 17,103 个马尾三角面。逐时刻检测的另一侧包括披帛、开衩裙、人体皮肤、原衣领处的皮肤、颈部接缝、EVE 头部皮肤、抹胸、腰带和内衬。透明发片按完整几何面参加测试。表中计数按有相交的姿态汇总。第 439、579、584 帧原有的披帛交叉分别为 55、140、224 对三角面，动态结果均为 0。转身窗口在每个原生帧区间测了四等分时刻，共 45 个姿态。

发根使用与运行时相同的站点绑定。最靠近发饰的 856 个固定顶点在 1,511 次采样中的最大漂移为 0 毫米。以发根为参照，转身窗口里 42 个尾端顶点的质心在原生帧间累计走过 1.34 米，加入动力学后为 0.63 米。全舞段逐帧位移的第 95 百分位由 78.5 降到 32.5 毫米。第 546 帧附近仍可测到一次快速反向，前后两个原生帧间的位移各约 12.6 厘米。

画面由 `ss` WebGPU 主渲染管线输出。采集时核对两侧的相机位置、视场角、面部投影和太阳方向，重新绘制跳转到的第 115 帧还用于核对第一次呈现的 HDR 与深度。[采集参数、视频帧数与指纹](capture.json)

## 复现

从 `ss` 仓库根目录启动本机 Vite，在另一个 PowerShell 中运行以下命令。`ALPINE_URL` 默认使用 `http://127.0.0.1:5189/`。实机采集使用 Chrome WebGPU 和 FFmpeg，网格测量使用 Blender 的 `BVHTree.overlap`。临时目录内保存由播放器导出的两种马尾和实物表面顶点。

```powershell
$geom = Join-Path $env:TEMP 'ss-eve-ponytail-qa'
$outDir = 'reports/meadow-dance/eve-ponytail'
$allHalf = 1..744 | ForEach-Object { $_ + 0.5 }
$turnQuarter = 349..359 | ForEach-Object { $_ + 0.25; $_ + 0.75 }
$env:PONY_FRAMES = ((1..745) + $allHalf + $turnQuarter) -join ','
node tools/scene-generation/audit-eve-ponytail.mjs rigid $geom
node tools/scene-generation/audit-eve-ponytail.mjs tinyNeDO $geom
Remove-Item Env:PONY_FRAMES
blender -b --factory-startup --python-exit-code 1 -P tools/scene-generation/measure-eve-ponytail.py -- $geom "$outDir/mesh-audit.json"
$env:PONY_FRAMES = $allHalf -join ','
blender -b --factory-startup --python-exit-code 1 -P tools/scene-generation/measure-eve-ponytail.py -- $geom "$outDir/half-frame-audit.json"
$env:PONY_FRAMES = $turnQuarter -join ','
blender -b --factory-startup --python-exit-code 1 -P tools/scene-generation/measure-eve-ponytail.py -- $geom "$outDir/turn-subframes.json"
Remove-Item Env:PONY_FRAMES
node tools/scene-generation/capture-eve-ponytail.mjs
```
