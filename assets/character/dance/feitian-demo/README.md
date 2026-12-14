# 飞天 · 齐胸汉服动态试装

[播放试装](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html) · [两个接触时刻的同镜头慢放对照](./verification/repair/contact-compare.mp4) · [原始 NeDO 的 6.67 秒实录](./verification/feitian-excerpt.mp4) · [静态试装](../../body/metahuman_hanfu/fitting.html)

在 ss 的资产预览首页也可以进入“角色试装 · 播放敦煌《飞天》”。本页使用仓库内的 Three.js / WebGL 独立预览，播放时不依赖 WebGPU、第三方网络服务或 Unreal Editor。如果本机预览服务已关闭，在 ss 根目录运行以下命令。

```powershell
$env:PREVIEW_PORT = '5237'
node preview/server.mjs
```

## 观看

动作时长 24.80 秒，有 745 个采样帧。支持循环、暂停、逐帧、随机拖动、半速和四分之一速。镜头跟随舞者水平移动，可拖动旋转或选胸带、左右袖的近景。原始身体和面部蒙皮始终完整显示，未使用衣下身体遮罩。

- **接触修复**为默认模式，可直接定位[11.60 秒胸带与右上臂](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?focus=band&t=11.60)和[11.97 秒左袖与左大腿](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?focus=sleeve&t=11.97)。按布料按钮可以保持同一姿态与视角切换对照。左袖有一部分被外裙挡住，勾选“透视标出当前镜头的衣料”可以看到对应版片；取消即还原正常材质。查看[本次修复与全段复测](./verification/repair/README.md)。
- **原始 NeDO**保留首次试装的物理解。一次真实求解生成全段轨迹，播放或倒拖时对相邻帧插值。这里可以稳定重看同一个问题。
- **旧防穿修正**在同一份 NeDO 结果上，对显示用的高模衣料额外做基于当前身体截面的局部排斥。它可以与默认模式同帧对照，修正不会写回物理缓存。
- **仅骨骼驱动**关闭物理残差和防穿修正，可在相同人体姿态下对比衣料运动。此模式右侧标明表中数据对应 NeDO 基准。
- 点击动作标记会停在该姿态；点击某部位的测量行会跳到这个模式下最深穿入的帧并显示采样点。点的显示不受深度遮挡，用于标记埋在皮肤里面的位置。时间链接可同时指定镜头，例如 [转身时看胸带](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?mode=raw&t=11.599884&shot=bust&marks=1)。

注意播放时的测量与时间轴有两种精度。两个重点时刻与邻近的抽查时刻使用实际插值姿态的测量；其他时刻在面板标明最近的动作帧。首帧和末帧之间没有另做循环过渡。

## 首次试装的对照数据

下表单位为毫米。每格是该帧该分区内采样到的最深穿入，使用原始 NeDO 模式。左、右均以舞者自身为准。

| 复查姿态 | 胸带 | 左袖 | 右袖 |
| --- | ---: | ---: | ---: |
| [6.50 秒左腕最高](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?mode=raw&t=6.499935) | 0.0 | 26.7 | 17.5 |
| [9.90 秒右腕最高](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?mode=raw&t=9.899901) | 0.0 | 11.8 | 16.6 |
| [11.60 秒快速转身](http://127.0.0.1:5237/assets/character/dance/feitian-demo/index.html?mode=raw&t=11.599884) | 18.1 | 9.4 | 31.2 |
| 全段各自最大值 | 34.6 | 43.4 | 48.2 |

两次抬臂峰值，胸带的 682 个采样点均未测出穿入，9,658 条受测胸带边也均未检出与皮肤相交。两袖在这两帧都仍与上臂相交。快速转身时，右上臂是胸带最深点对应的皮肤区域，胸带有 158 条受测边与身体相交。整段最深的右袖穿入发生在约 13.33 秒，最近皮肤属于头部。这些现象值得把腋下、跨胸和袖子经过头颈的动作分别调试。

最初试装在转身帧有整条大腿露在裙外。最终版本沿身体和两腿共同的水平截面约束裙筒，并通过环面把褶皱带到高模，原来这段大面积穿腿已在同姿态复看中消除。小腿、下摆和上衣与外裙的层间相交还会出现。披帛独立求解，不计入袖筒统计。

在 **旧防穿修正** 下，这三个关键帧的三处分区采样最大穿入均为 0 毫米，衣边复查仍检出部分袖边相交，转身帧还有 70 条受测胸带边与皮肤相交。全段超过 2 毫米的帧数，胸带由 362 帧降至 4 帧，左袖由 745 帧降至 42 帧，右袖由 745 帧降至 180 帧。还存在少量更深的个例，约 11.97 秒左袖与左大腿接触最深达 56.3 毫米，超过原始 NeDO 的左袖最大值 43.4 毫米。这个选项更适合看展示效果或比较接触范围。极端姿态会改变褶皱，个别顶点修正可达 32 厘米，见[修正实现与开销](./contact-finish/README.md)。

## 首次试装的测量范围

使用 [Open3D 审计脚本](./tools/measure.py)，在每帧重新从本次播放的骨骼矩阵和皮肤权重还原身体和脸部的 108,820 个三角形，和当前高模衣料比较。胸带采 682 点，左、右袖各采 1,000 点，745 帧共 1,998,090 次点位检查。按最近三角面向内方向与三射线多数判定确认在皮肤内部，再记录到表面的欧氏距离。计数阈值 2 毫米。界面中 0 表示本次采样未测出穿入。

在三个动作峰值与各部位全段最深帧，另外逐条检查两端都在该分区的衣料边是否穿过身体三角面。轻触、UV 接缝、未采样的点、分区边界、两帧之间、身体开口和衣物自交都可能影响解释。数值不能保证任何模式下完全无穿模。[原始 NeDO 逐帧数据](./verification/contact.json) · [原始 NeDO 边交叉记录](./verification/edge-intersections.json) · [额外修正逐帧数据](./verification/finished-contact.json) · [额外修正边交叉记录](./verification/finished-edges.json)

## 动作、布料与来源

1. [动作重定向](./motion/README.md)把[敦煌舞三维动作数据集](https://doi.org/10.57760/sciencedb.j00001.01093)中《飞天》的 22 个关节映射到 Aera。原 BVH 的第 0 到第 1 帧有孤立的约 1.07 米根跳变。导出时用第 1 帧替换第 0 帧，保留原时码及后续根运动。已作足底高度校正，未做水平锁脚 IK，手指保持角色姿态。原始 BVH 未改。
2. [汉服代理和高模](./garment/README.md)保留 [Style3D CG](https://sketchfab.com/3d-models/tang-dynasty-chest-high-hanfu-63fc3f79926c4e999accc0a6407c23bd) 的原衣纹理和 12 块网格，胸带、双袖、裙身和双披帛用 704 个代理点和 1,184 个三角面求解。衣身与袖筒按版片拓扑分开绑定，避免把内袖绑到胸廓。
3. [tinyNeDO WebGPU 烘焙](./physics/README.md)使用固定上游提交和实际 v3 权重、102 个固定点、骨骼碰撞体，以及从变形身体采样的胸带和裙环约束。相对动态骨骼导引位置的残差按 0.1 毫米量化，缓存约 3.15 MB。一次烘焙对应这条动作与本套衣物，换舞蹈或改物理参数需要重新求解；缓存末帧与首帧没有额外过渡。
4. 角色来自现有 [Aera 舞者 GLB](../../body/metahuman_hanfu/README.md)，继续使用项目已有的 Epic 许可；汉服和舞蹈数据的作者、署名和 CC BY 4.0 许可分别保留在上述说明中。tinyNeDO 的 Apache-2.0 许可和 NOTICE 随附在 physics/vendor 下。未改写原角色、原衣或原始舞蹈文件。

## 本机复核

在本目录使用已启动的预览服务。浏览器测试用 ss 自带的 Playwright 和本机 Chrome，测量脚本使用 Python 3.12、NumPy、Open3D。下列输出目录可以放在仓库之外。

```powershell
node physics/check.cjs
node tools/verify.cjs verification
node tools/gather.cjs "$env:TEMP/feitian-audit" http://127.0.0.1:5237 1 sim
py -3.12 tools/measure.py "$env:TEMP/feitian-audit" verification/contact.json
node tools/edges.cjs "$env:TEMP/feitian-audit"
py -3.12 tools/edge-test.py "$env:TEMP/feitian-audit" verification/edge-intersections.json
```

额外修正模式的 gather 和 edges 命令最后一个参数使用 `finished`，两个测量输出文件分别改名为 `finished-contact.json` 和 `finished-edges.json`。从源码重建代理与 GPU 缓存的命令见 [garment](./garment/README.md) 和 [physics](./physics/README.md)。
