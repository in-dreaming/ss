# 右前片滑移约束

这是在真实的 tinyNeDO 位移缓存之后执行的确定性材质滑移步骤。裙摆仍从原 13 × 33 点的动态解取位置；腰带读取单独保留的两个腰围环，披帛的缓存原样保留。

右前开衩受挤压时，环上的布料顶点沿已有裙面走向重新分配，最大开口由开衩边界允许的周向滑移控制。上端仍沿原腰围曲线，靠近另一边、裙后和下摆时权重渐退。右大腿接近横向时，受压面片额外沿腿外侧与向上的方向让开。该约束作用于模拟代理，带动有厚度的原始内外裙面同步变形。八个分支切线上的源顶点由 `../panel/fix_seam.py` 映射到正确的裙边。开衩两侧原有三角面、UV 和材质均保留。

`solve.py` 对姿态评估开口大小与腿部支撑强度，采用实际身体蒙皮和代理上的 1,024 个裙面三角形，在全部候选里按开口幅度、位移、其他身体区域的穿入、随帧连续性选择解。参数 `STEPS` 的单位为一格裙腰材料坐标（全周 32 格）。两个未相交网格仍可能含有被完全包入的显示顶点，因此同时检测顶点在封闭皮肤内部的位置以及真实衣边/皮肤边的双向相交。所有姿态共用同一套参数与目标函数。求解窗口含高抬右腿前后的缓冲区，其他姿态沿用原 NeDO 结果。窗口起止基于旧版全段穿入测量，本次不重烤神经网络。

输入必须对应本轮基线 `08d55215…`。在已安装 ss 的浏览器工具和 Python 3.12（NumPy、SciPy、Open3D）的环境，从 `free-fit` 目录先运行 `node physics/shape-probe.cjs --stage=v5-release` 归档原版 745 帧的代理姿态，在保持基线文件不变时运行 `node verification/gather.cjs "$env:TEMP/ss-free-fit-final-full" half nedo` 建立实际身体采样。接着运行：

```powershell
py -3.12 -B slit-repair/panel/fix_seam.py "$env:TEMP/ss-freefit-transfer-slit-lip.bin"
$env:SS_SLIT_EXTENDED = '1'
py -3.12 -B slit-repair/solver/solve.py --output "$env:TEMP/ss-freefit-slit-extended" --workers 6
```

源代理和源身体姿态未变时，`--reuse` 可以复用候选解复核时域选择。恢复已发布基线时可显式设置 `SS_BASE_CACHE` 、`SS_BASE_SHAPE` 和 `SS_BASE_CAPTURE`，分别指定保留的旧缓存目录、旧物理代理姿态文件和通过浏览器采集的旧身体快照。实际交付版采用哪个候选，以独立测量与发布文件哈希为准。
