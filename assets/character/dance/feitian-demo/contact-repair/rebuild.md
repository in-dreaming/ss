# 重建《飞天》胸带与左袖的整数帧修正

最终整数帧文件是 `focus-local.f32`。它在旧版 NeDO 回放与身体截面防穿之后增加衣料顶点位移。帧号从 0 开始。第 348 帧解决转身时胸带与右上臂的交叉，第 359 帧解决左袖穿入大腿的问题。仅 336 至 373 帧允许改变，窗口以外的整数帧与旧版逐顶点一致。发布缓存还可以包含独立的帧间修正。

## 准备输入

复现环境使用 Windows x64、Python 3.12.4、NumPy 1.26.4、SciPy 1.15.3 和 Open3D 0.19.0。在当前机器上可从下面的已捕获输入开始。用新的输出目录可避免读入另一轮实验的锚点或中间姿势。

```powershell
Set-Location 'G:\work\tech\tools\ss\assets\character\dance\feitian-demo\contact-repair'
$base = 'G:\work\games\tests\image2game\meadow-research\feitian-dynamic'
$skin = Join-Path $base 'polish'
$w = Join-Path $env:TEMP ('feitian-rebuild-' + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $w | Out-Null
foreach ($n in 'meta.json','cloth.f32','topology.npz') {
    Copy-Item -LiteralPath (Join-Path "$base/repair-input" $n) -Destination $w
}
py -3.12 -c "import numpy,scipy,open3d; print(numpy.__version__,scipy.__version__,open3d.__version__)"
```

`cloth.f32` 包含旧版防穿后、选中网格 14,255 个顶点的世界坐标，形状为 `[745,14255,3]`，类型为小端 float32，单位为米。`raw-cloth.f32` 是旧防穿之前的 NeDO 轨迹，只用于对照。身体输入来自 `$skin/surface.json`、`frames.json`、`snapshots.bin`。固定采样使用同一次捕获中的胸带 682 个点和两袖各 1,000 个点。

如果没有这两组输入，在 ss 预览服务运行时可以重新捕获。使用新的 `$w` 和 `$skin` 目录执行下面的命令，再继续求解。

```powershell
node extract.cjs $w http://127.0.0.1:5237
node ../tools/gather.cjs $skin http://127.0.0.1:5237 1 finished
```

## 求解

按顺序在同一个目录运行。每条命令成功退出后，再运行下一条。

```powershell
py -3.12 run.py $w $skin --workers 6 --threads 2
py -3.12 minify.py $w $skin --stage 1 --workers 7 --threads 1
py -3.12 focus.py $w $skin --skin-transport --workers 8
py -3.12 focus.py $w $skin --local --workers 8
```

| 步骤 | 输出 | 用途 |
| --- | --- | --- |
| `run.py` | `repaired.f32`、`solve-progress.json` | 在每一帧的实际身体和面部三角网格上计算初次避让。 |
| `minify.py --stage 1` | `compact-spatial.f32`、`compact-stats-1.json` | 约束同一网格内重复 UV 顶点的新增位移，将衣料从无交叉的外侧姿势向原轨迹收回。空间种子可能过度拉伸衣料。 |
| `focus.py --skin-transport` | `anchor-348.npy`、`anchor-359.npy`、`skin-poses/`、`focus-skin.f32` | 自动调用 `shape.regularize` 松弛两个关键姿势的边长，然后按真实皮肤三角形和重心坐标生成周围帧的候选。 |
| `focus.py --local` | `local-poses/`、`focus-local.f32`、`focus-local-stats.json` | 保留目标褶皱，沿碰撞表面法线做局部修正，综合邻帧位移和同部位穿插指标选择各区路径。 |

最终命令不需要运行 `minify.py --stage 2` 或 `focus.py --guard`。若只重建这两个目标，可将运行时间较长的前两步限定为 `333..376`，即允许修改的窗口及其两端各三帧平滑输入。紧凑种子的窗口外内容会与全段构建不同。捕获输入仍需保留全部 745 帧，以供固定采样映射、完整输出和整段复测。

```powershell
$only = (333..376) -join ','
py -3.12 run.py $w $skin --workers 6 --threads 2 --frames $only
py -3.12 minify.py $w $skin --stage 1 --workers 7 --threads 1 --frames $only
```

## 核对结果

本次完整构建的 SHA-256 如下。在其它硬件、几何库或重新捕获的输入上，浮点和网格相交边界可能不同。此时应重跑几何和动作验证。

| 文件 | SHA-256 |
| --- | --- |
| `cloth.f32` | `c255c5c4aaf686837bc2c91161937680ef6d1fdadbc41bc93169679f3280aafc` |
| `topology.npz` | `15bcfd3a5ff6d72a630a0fe281db75097db38f7b8740e194ab3bb1726f40a524` |
| `$skin/snapshots.bin` | `b631ec1739735399e11eb160eec71b9555fc59b0c9f7ba504b43dc7635bf156e` |
| `repaired.f32` | `8c534cfa26aa998066b4aba5fb7cc9299d6b0bc99a7807189ac3db719b060bea` |
| `compact-spatial.f32` | `5b4df6f9f96c9b428d06000c5fba32c98e09c3251c93a2490f297baf2711f298` |
| `anchor-348.npy` | `c5b6c03d1526dcbb944b4657d040b87b36743ced1ed8afca0709c4d4b7ac6a41` |
| `anchor-359.npy` | `495191b508889d96851542f6a8473c4f6adaa4ce16b8bc551c18bb7e08138933` |
| `focus-local.f32` | `a5abf0c0c47c5b26ea98017a1539fb98e267246e8653b607d472b12246d25a44` |

```powershell
Get-FileHash -Algorithm SHA256 "$w/focus-local.f32"
py -3.12 visual-quality.py $w "$w/local-geometry.json" --candidate "$w/focus-local.f32"
py -3.12 actual-motion.py $w "$w/focus-local.f32" "$w/local-motion.json" --window 336 373
```

`focus-local-stats.json` 按帧依次记录胸带、左袖、右袖。每区的 `before` 和 `after` 依次为交叉边数、全部顶点最大深度（mm）、深度超过 2 mm 的全部顶点数、固定采样最大深度（mm）、深度超过 2 mm 的固定采样数。第 348 帧胸带从 70 条交叉边降至 0，第 359 帧左袖从 347 条交叉边、62.303 mm 最大深度降至 0 和 0。第 359 帧胸带与右袖保留旧版姿势。比较相同部位的同一帧，并将整段动作、帧间和接缝检查一并保留。

整数帧文件是帧间复测和浏览器压缩缓存的输入。[缓存构建说明](./cache-build.md) 给出了帧间数据格式、打包与网页回放核对方法。正式发布前还对过渡点做至多 4 mm 的校正，打包使用 `--candidate focus-local-seams-bounded.f32` 和 [release-knots.npz](./release-knots.npz)。参见[打包与全段复核](./cache-build.md)。

## 终版的边界与帧间数据

仓库已附带本次实测过的 `release-knots.npz`。如需重算，先按上文准备整数候选，再在本目录执行下列步骤。过渡区提取需使用包含本次变动范围的缓存；使用已发布的演示页即可。所有中间量都放在工作目录。

```powershell
node ../tools/compare-repair-transition.cjs "$w/transition-input"
py -3.12 ../tools/compare-repair-transition-fix.py $w "$w/transition-input" $skin "$w/focus-local.f32" "$w/focus-local-seams-bounded.f32" --bounded-only
node ../tools/capture-repair-interval.cjs "$w/subframes-full"
py -3.12 interval.py $w focus-local.f32 "$w/interval-release" --correct --workers 9
py -3.12 pack.py $w --candidate "$w/focus-local-seams-bounded.f32" --knots "$w/interval-release.npz" --out "$w/rebuilt-package"
```

帧间求解使用衣料原始部位标签。独立的边界校正只改未标注的过渡点，13,059 个已标注顶点不变。最终采用 38 个非整数关键点，包含区间内的零偏移控制点。半帧实测没有发现需要额外衰减的正式分区。
