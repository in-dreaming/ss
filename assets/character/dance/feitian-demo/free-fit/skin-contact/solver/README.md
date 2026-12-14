# 用真实腿面修正裙摆

`build.py` 从同一角色和服装的一次浏览器捕获中读取实际裙片、身体、衣物三角形、舞蹈帧率和已烘焙 NeDO 缓存的 SHA-256。它通过固定的顶点与三角形映射校验 Aera 和服装。换同角色同服装的动作或 NeDO 缓存时，用新捕获平等地扫描所有姿态，不需要填写碰撞时刻。换角色或换服装时需要各自的标定与绑定。自动化构建可用 `--expected-source` 另行锁定指定基线的哈希值。

求解逐个检查抓取的原始帧与半帧。对左右两侧实际蒙皮后的膝、小腿、踝、脚和脚趾，检测裙边穿过皮肤三角面和皮肤边穿过裙片三角面的情况。每次实际相交后，局部裙摆沿原布料的曲线收起，腰口保持原位。`bow` 模式也允许在腿外侧局部撑开裙面，从而减少竖向收褶。撑开幅度受两条腿、大腿和非相邻布片之间的检测约束。几何检测给出的移动量经过随帧率换算的时间平滑。播放器对最后的真实裙网格叠加量化的世界坐标位移，保留全部原三角面、材质、内外布层和贴图。

在 `free-fit` 目录运行下列命令。先用原始参考运行时（或已有基线捕获）得到 `half` 数据。开发者可以用实验文件覆盖方式捕获尚未发布的代码。捕获已发布了同一修正轨的网页时，须禁用该修正覆盖，例如使用审核保存的基线 `player.mjs`，避免二次计算同一处接触。

```powershell
$env:SKIN_BASELINE='1'
node skin-contact/verification/gather.cjs "$env:TEMP/ss-skin-reference" half nedo
Remove-Item Env:SKIN_BASELINE
py -3.12 -B skin-contact/solver/build.py "$env:TEMP/ss-skin-reference" "$env:TEMP/ss-skin-rebuild" --response protected --workers 4
py -3.12 -B skin-contact/tools/stage.py "$env:TEMP/ss-skin-rebuild/protected/deltas.i16.bin" "$env:TEMP/ss-skin-reference" "$env:TEMP/ss-skin-staged" --receipt "$env:TEMP/ss-skin-rebuild/protected/receipt.json"
```

默认的 `--response protected` 在形成腿部支撑后，再让确实靠近躯干、手臂和手指的裙面保留原来的位置。它采样真实蒙皮与裙片三角面、边线及更正前后的移动范围，按距离在空间和时间内过渡。相邻布料顶点的保护权重差受它们在修正前后世界空间距离的限制，避免窄三角形在手边翻折。原本就有的接触会保留。 `--response bow` 可单独检查腿部支撑，`--response gather` 只生成收褶方案。生成的 `deltas.i16.bin` 是每个半帧、全部裙网格顶点、世界空间 XYZ 的有符号 16 位小端数值，单位 0.1 毫米。程序保留全段的碰撞触发与验证记录。上面的生成与打包过程只写入指定输出目录。

这是求解完成后的服装接触修正。它会改变少量布料边长，也可能引入局部收褶，并没有对新动作实时重新运行 NeDO 或连续时间碰撞检测。发布前要独立捕获实际网页，在更密的时间采样上复测穿透、身体其他部位和裙片自交。
