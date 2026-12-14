# 第 579 帧的小腿与裙片

此修复以冻结的 f827e35a 缓存为基线。播放器第 579 帧对应从 0 开始的样本 578，在 19.266474 秒。检测用完整渲染裙片、Aera 全身蒙皮和两侧小腿与脚部的实际三角面。

**复现**需要 Python 3.12、NumPy、SciPy、Open3D、Node、本项目的 Playwright Core 和本机 Chrome。先在另一终端从 ss 仓库根目录启动预览。如果 5237 已经在运行，可以直接使用。

```powershell
$env:PREVIEW_PORT = '5237'
node preview/server.mjs
```

下面的命令在本文件所在的 solver 目录运行。两个抓取分别冻结全程浏览器渲染和原始模拟状态，输出到独立临时目录。可用 CHROME_PATH 指定 Chrome 可执行文件。

```powershell
$env:CALF_BASELINE = '1'
$env:CALF_CAPTURE = "$env:TEMP/ss-calf-f827-half"
node ../verification/gather.cjs $env:CALF_CAPTURE half nedo
Remove-Item Env:CALF_BASELINE
$env:CALF_SHAPE = "$env:TEMP/ss-calf-shape-f827e35a.bin"
node grab.cjs $env:CALF_SHAPE
py -3.12 -B solve.py "$env:TEMP/ss-calf579-draped-rebuild"
```

求解先在抬高的左腿附近对世界空间相邻的裙面施加平滑旋转，让裙摆和内衬一起抬起。再按真实大腿、小腿皮面的高度让布料落下，并检查回落是否新增身体穿模或远处裙面相交。承重右侧只需要小幅向外移动。原有腰圈、腰带、披帛、舞蹈和身体完全保留。仅输出缓存，不修改网页或已发布资源。传入 `--lift` 可重建回落前的中间结果。

这次修复有明确的范围，只处理这段动作的左后抬腿及同时间的右小腿。它是原始 NeDO 缓存之后的局部试装修正，基于当前角色和编舞，其他时段或其他动作仍需单独验证。
