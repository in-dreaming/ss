# 右前裙片的开衩与贴身校核

本目录保存 14.60 秒高抬腿的备选修复与复现脚本。最终播放器采用哪套参数，以 `../README.md` 和发布的缓存为准。

原裙有八个左开衩边上的渲染顶点正好位于角度坐标的分界线，在绑定时被取到了另一端的第 32 列。它们相邻的所有材料点都在第 0–2.3 列，周围没有右侧材料点。两侧分开后，十个三角面会横跨开口。`fix_seam.py` 把八个角点还给第 0 列，保留原网格、UV、内外层和厚度。

`stage.py` 让右前片在原始腰口的曲线上滑动。上端比下端放得更多，NeDO 计算的折叠和摆动仍是每一帧的起点。`pleats_stage.py` 由局部真实大腿三角面确定最小开口，沿更宽的区域重新分配布料，并把 1–2 厘米的纵向褶皱分布在腰带下方。两份实验都为独立腰带保留原先两排模拟点，裙片上端可沿腰口曲线移动，腰带本身不随之打开。身体和衣物三角面均完整保留。

裁边修复可以独立重建。

```powershell
py -3.12 fix_seam.py "$env:TEMP/ss-freefit-transfer-slit-lip.bin"
```

实验用同一修复前版本 08d55215 的 WebGL 全片逐姿态采样（`%TEMP%/ss-free-fit-final-full`）及该版在 `physics/shape-probe.cjs` 生成的 `%TEMP%/feitian-free-shape.bin`。推荐保留基线数据；用新数据和老缓存混合会使对照失效。需要 NumPy、SciPy 和 Open3D。


最终候选由 `drape_stage.py` 在聚褶裙片上继续打开膝盖以下的右侧，必要时沿局部皮肤边界将裙边推离小腿。该阶段也保留同一条腰带。运行顺序如下。以下步骤只会写入临时目录；确认审计结果后再由发布工具部署。

```powershell
# 首先在另一终端从 ss 根目录运行以下两条命令（已有 5237 服务时跳过）。
# $env:PREVIEW_PORT = '5237'
# node preview/server.mjs
# 以下命令从本文件所在的 slit-repair/panel 目录运行。
$env:SLIT_BASELINE = '1'
$env:SLIT_CAPTURE_DIR = "$env:TEMP/ss-slit-08d552-reference"
node ../verification/gather.cjs $env:SLIT_CAPTURE_DIR half nedo
Remove-Item Env:SLIT_BASELINE
$env:SLIT_BASE_SHAPE = "$env:TEMP/ss-slit-baseline-shape-08d55215.bin"
node grab-base.cjs $env:SLIT_BASE_SHAPE
py -3.12 -B fix_seam.py "$env:TEMP/ss-freefit-transfer-slit-lip.bin"
py -3.12 -B pleats_stage.py
py -3.12 -B drape_stage.py
py -3.12 -B fade.py
```

`%TEMP%/ss-freefit-slit-drape-smooth` 是最终裙片候选缓存目录。求解从修复前 NeDO 输出构造有时间连续性的局部修改，中段的右前片在放开时产生轻微收褶，仍然可能显得偏紧。这个处理依赖 Aera、这件裙子和本段编舞，换装或换动作需要重新计算。正式实测需使用新缓存和正确裙边映射运行网页，然后由独立审计检查实际显示几何。

阶段 `fade.py` 用 10 帧平滑进入、8 帧平滑退出整个约束释放，保证修改窗口前后位置差为零。

腰部有四个实际缝在腰带里的裙边角点（185、334、454、455）。播放器用独立保留的 66 个原始腰圈节点逐帧重建这四个缝点的原位置和面法线，避免它们随松开的裙边滑出腰带。腰口下方的四个边点继续沿左开衩边移动。

发布前还会运行[收腿时的腰部净空修正](../tools/waist-clearance.py)。这一步和最终实测见[高抬腿修复记录](../README.md)。
