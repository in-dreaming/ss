# Open Scenes 怎样从单图建立相机与地面

Open Scenes 给每张底图单独估计内参，再用场景里的几何约束建立局部世界坐标。两张街景使用近地表面，高地小屋使用人工选定的铅垂线。两种做法都保留同一参考机位，用几何处理接触、遮挡和投影。以下核查固定于 Open Scenes 提交 `d02d4e1`。[街景地面拟合](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/harness/stages/model_street.py#L26-L43) · [高地铅垂线拟合](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/proxy/site/fit_site.py#L21-L69)

## 内参与尺度

构建脚本加载 `Ruicheng/moge-2-vitl-normal`，直接运行 `model.infer(image)`，一起保存点、深度、法线、有效像素和内参矩阵。归一化的 `fx` 以图宽为单位，`fy` 以图高为单位，垂直视场为 `2 atan(0.5/fy)`。三张同为 2752 × 1536 的图片，水平视场依次为 59.83°、57.51°、91.86°。源图像素尺寸不足以确定焦距。[读取与导出](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/harness/stages/read_depth.py#L10-L57) · [街角](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/01c-dusk-corner/read/moge_result.json#L2-L25) · [洗衣房](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/02a-night-laundry/read/moge_result.json#L2-L25) · [高地](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/read/moge_result.json#L2-L29)

MoGe-2 自身的参考实现，在外部未给水平视场时，对预测点图拟合焦距和光轴方向的平移量。它最小化点投影与像素坐标的偏差，令主点位于图像中心，再用尺度预测头将点与深度换算为米。这里的“米”包含模型对物体尺度的先验。把整个场景和相机平移距离同比缩放，针孔成像的像素位置相同，独立实物尺寸或拍摄高度才能约束绝对尺度。此处所引 MoGe 实现单独固定于 `74fbce0`。[推理与尺度换算](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/model/v2.py#L283-L323) · [投影拟合目标](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/moge/utils/geometry_numpy.py#L82-L100)

## 两种外参构建方法

| | 街景 | 高地小屋 |
| --- | --- | --- |
| 哪些信息确定竖直方向 | 深度点与法线先做 Y 翻转。取低于高度第 35 百分位且法线接近向上的点，按点到平面距离筛点，三次 SVD 重拟合。| 两棵云杉树干和一个屋角各标一列像素。在局部有效点取深度第 40 百分位并反投影，各自做 3D 直线 SVD，最后统一方向，平均为世界竖直。|
| 原点、高度和航向 | 地面常量取内点在竖直轴上的投影中位数，镜头离地高度为其相反数。将相机右轴投到水平面上，再构造水平前向轴。| 以镜头为世界原点，水平视线定义前方。近场地面高度可随位置变化。程序排除房屋、树木和背景，筛地表朝向与深度，再栅格化成地形并填补空洞。|
| 可查证实现 | [街景坐标与 SVD](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/harness/stages/model_street.py#L26-L43) · [镜头高度](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/harness/stages/model_street.py#L94-L101) | [像素采样与竖直线](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/proxy/site/fit_site.py#L21-L69) · [地形采样](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/proxy/site/fit_site.py#L174-L207) · [空洞填补](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/proxy/site/fit_site.py#L220-L237) |

高地导出 `fx=0.4840223, fy=0.8672066, cx=cy=0.5`，垂直视场 59.93°，向下俯视 4.22°，滚转 0.40°。当地世界轴为 X 向右、Y 水平向前、Z 向上。渲染固定机位使用导出的 `R_c2w` 和局部原点，转换到图形管线时翻转前向 Z。运行时只有轨道相机分支使用单独的 44° 视场。移植时应从自己的照片估计内参；若裁切或采用非中心主点，还须调整投影矩阵中的偏移项。[高地外参](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/terrain/terrain_meta.json#L16-L45) · [锚定机位投影矩阵](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/web/scene03_live.html#L9310-L9320) · [固定与轨道相机分支](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/web/scene03_live.html#L14154-L14171)

## 几何、光与法线

- **射线距离和相机深度分开存。** 高地点云采样取光轴深度 `Z`，乘末分量为 1 的未归一化射线。小屋 G-buffer 则向 BVH 发射单位射线，保存首个命中点的欧氏距离。两者的换算为 `distance = Z × length(ray)`。小屋几何通过两组图像消失线、铅垂边及一个 14.55 m 的 MoGe 屋檐深度定位，屋体平面再与标注角点的射线求交。[点云反投影](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/scenes/03-forest-house/proxy/site/fit_site.py#L21-L35) · [消失点和深度锚](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/tools/calibrate_scene03_cottage.py#L56-L137) · [G-buffer 射线距离](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/tools/build_scene03_cottage_gbuffer.py#L86-L107)
- **法线沿与底图相同的相机映射进入世界空间。** 上游 NB3 解码将 R 通道反号，G 通道按约定处理，翻转 Z 后乘 `R_c2w`。小屋保留几何宏观法线，将有效、朝向相符的预测细节有限度融入。光照另按世界坐标计算。高地运行时太阳仰角设为 49°，方位由场景状态控制，再建立正交阴影投影。因此原图光向应另用物体和影子估计。[法线解码](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/harness/lib/nano_banana_3.py#L265-L291) · [小屋法线融合](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/tools/build_scene03_cottage_gbuffer.py#L295-L315) · [太阳与阴影矩阵](https://github.com/egeozin/open-scenes/blob/d02d4e110444ad64c0930fad98c2be6a3312b549/web/scene03_live.html#L14064-L14074)

## 用在 ss 垭口

1. 对最终的 2720 × 1530 底图运行 MoGe-2，得到像素焦距 `fx ≈ fy ≈ 1244.01`、主点 `(1360, 765)` 和垂直视场 63.18°。像素从左上向右下计数。对原图像素 `(u,v)`，用 `[(u-cx)/fx, (cy-v)/fy, -1] × Z` 从正的光轴深度反投影，再乘 Three 相机的世界矩阵。实际渲染也用这组内参构造投影矩阵。[垭口内外参](../scenes/meadow_dance/calibration/camera.json) · [相机与反投影](../scenes/meadow_dance/camera.mjs)
2. 在中央碎石地的点云上按空间块划分训练与留出样本，用 RANSAC 和稳健平面拟合确定世界竖直方向与支撑平面。使用场景设定的站姿机位作尺度锚，将拟合出的模型高度 5.106 等比换算为 1.55 m。光轴深度和相机平移同乘 0.30359，保持原图投影与俯仰角。绝对尺寸仍取决于这项场景假设。换算后，独立留出块相对支撑面的绝对距离中位数为 1.54 cm，95 分位为 5.10 cm。[地面拟合与留出结果](../scenes/meadow_dance/calibration/camera.json)
3. 用同一张配准深度图三角化近场碎石、植被所在的地表和玛尼堆。平整支撑区按高度与坡向校正，深度断层和缺失样本之间留空。深度遮挡与受影共用一份几何，碎石和层石上的人物投影由同一个接收网格绘制。玛尼堆底轴、堆顶和影尖在同一相机下确定太阳方向。重打光使用 MoGe 的逐像素法线，并在玛尼堆通过配准验证的区域加入 NB3 法线细节。鞋底接触按世界坐标竖直探测网格，花草遮鞋另做画面对比。[近场表面](../scenes/meadow_dance/surface.mjs) · [照片太阳方向](../scenes/meadow_dance/lighting.mjs) · [实时光照](../scenes/meadow_dance/tod.mjs) · [播放复测](../tools/scene-generation/verify-meadow-dance.mjs)

原晨光照片合成版的第 339 帧（11.267 秒）和第 422 帧（14.033 秒）使用同一机位、地表和太阳方向。在当前标定下，从 29,857 个有效石面采样点沿光线检查变形后的角色三角面，第 339 帧没有相交，第 422 帧有 1,774 条射线碰到不透明几何。第 422 帧的手影落在左下浅色石板上，1440 × 810 画面中有 1,560 个石面像素超过暗化阈值。整段 745 帧中，按 480 × 270 逐帧比较，323 帧能检测到石面接影。[两帧的几何和图像实测](../reports/meadow-dance/feitian/cairn/verification.json) · [手影局部对照](../reports/meadow-dance/feitian/cairn/cairn-frame-422.png)

## 去光照和实时 TOD

垭口使用同一原图和相机。gflow 的 NB3 全图漫射光编辑提供基底，近景编辑保留玛尼堆、经幡和碎石纹理。离线在线性空间校正残余受光；用于颜色和接影的运行时材质直接采样成品底图。原图可在演示中单独切换。[去光照底图](../scenes/meadow_dance/backgrounds/mani-pass-albedo.jpg) · [输入与输出对照](../reports/meadow-dance/relight/source/final-comparison.jpg)

垭口的 WebGL 预览读取由 ss 主引擎 Hillaire 大气函数生成的太阳色、太阳强度和环境色查找表。三个对照状态保持同一机位。切到「太阳换边」时，晨光仰角保持不变，方位旋转 180°。近场地表、衣裙和花草使用实时阴影贴图。[主引擎查找表生成器](../tools/scene-generation/build-pass-tod.mjs) · [运行时](../scenes/meadow_dance/tod.mjs)

## 雪峰与谷底的日照

同一标定相机将 18 m 以远的有效深度反投影到世界空间。生成器在相邻且深度连续的采样点之间构造 80,100 个三角面，保留底图 UV。对每个远景采样点，从 64 个水平方位求可见地形的最高遮挡仰角。运行时按太阳方位插值，用太阳圆盘高过该仰角的比例衰减直射光，再按局部法线计算受光。切换「山体遮阳」可在同一太阳位置比较遮挡前后，天空光和曝光保持一致。[地形生成器](../tools/scene-generation/build-pass-terrain.mjs) · [粗地形 GLB](../scenes/meadow_dance/calibration/terrain-relief.glb) · [地平角标定](../scenes/meadow_dance/calibration/terrain-horizon.json)

「播放日出至日落」按场景太阳时将一个白昼压缩到 30 秒。可暂停或用太阳时滑杆定点查看。山脊以下按实心山体遮光。单张底图只记录镜头内的第一层表面，低角度阳光的边界受缺失山背、画外地形和单目远景尺度压缩影响。这里的日照时刻对应这条演示太阳轨道。[固定机位全天录像](../reports/meadow-dance/relight/valley/day-cycle.mp4) · [独立射线核对](../reports/meadow-dance/relight/valley/geometry-ray-check.json)

在原图预先选定四块雪面、两块草甸和两段河床，每两分钟分别测量可见日轮和实际直射。比较同一时刻开启、关闭地形遮阳的渲染，可以将山脊投影与坡面朝向产生的明暗区分开来。分组结果按采样区等权统计，因此只代表这些选区。[固定采样区](../reports/meadow-dance/relight/valley/regions.jpg) · [晨间、正午、傍晚对照](../reports/meadow-dance/relight/valley/sunrise-valley-sunset.jpg) · [全天曲线](../reports/meadow-dance/relight/valley/sun-sweep.png) · [逐时刻测量](../reports/meadow-dance/relight/valley/verification.json)

## WebGPU 主渲染管线与天气

运行 `pnpm dev` 后在主应用打开 `/?scene=alpine-pass`。运行 `pnpm build` 后，也可从资产预览的「雪山垭口 · WebGPU 天气」打开构建版。浏览器需支持 WebGPU。场景把原相机、远近地形、真实蒙皮和 NeDO 缓存送入 ss 的延迟渲染管线。天气读取场景线性颜色、材质、深度和直射光，在显示变换前合成。静态深度补足粗地形的可见缝隙，人物和衣裙使用逐帧栅格深度。[场景装载](../src/scene/passAssets.ts) · [主渲染管线接入](../src/runtime/alpinePass.ts) · [天气着色](../src/render/features/alpineWeatherShader.ts)

天气滑杆在晴天、云影、谷雾、降雨、雷电之间连续变化。降雪开关独立，可与雨同时开启。可暂停云雨、拖动天气时间和舞蹈时间轴，再手动触发闪电比较同一姿态。雷声默认关闭。云层利用同一个随风移动的三维密度场，分别沿视线与太阳方向积分出云形和直射透过率。谷雾按有限空间范围积累散射。雨态启用原生湿润材质，闪电用同一次脉冲照亮云、雾和湿表面。衣裙继续使用已验证的 NeDO 播放缓存。[实际像素复测](../tools/scene-generation/verify-pass-webgpu-weather.mjs)

### 地面积雪与雨中融雪

「播放雪转雨演示」从干地开始，以四倍天气时钟降雪至第 180 秒，露天水平面的等效雪厚达 144 mm。随后降雨，至第 300 秒融尽。可用「暂停云雨」固定天气，拖动「天气时间」回看同一块石板。手动开关降雪或调节降雨强度会从当前时刻继续计算。每个天气秒降雪累积 0.8 mm，全强度降雨融去 1.2 mm。融水在雨停后仍可短暂留在石面上。查询参数 `snowCycle=thin` 可重播 45 秒降雪、30 秒融雪的薄雪对照。[降水历史与融水计算](../src/scene/alpineSnowHistory.ts)

从标定近景三角网格向上探测五个落雪方向，区分外露石台与上层石板遮住的窄台。毫米级薄雪先改变孔隙间的表面覆盖。继续积雪后，石板上沿的雪顶和侧壁随等效雪厚升高，碎石地的雪面从局部低处抬升。雪、草叶和石块参与同一深度测试，随着雪面退下去，湿石和草尖先后显露。融雪露出的石面在延迟光照前更新底色和粗糙度。单张底图的遮挡精度受可重建表面限制。[遮挡计算](../src/scene/passSnowExposure.ts) · [雪层网格](../src/scene/passSnowVolume.ts) · [同机位干湿石面对照](../reports/meadow-dance/ground-snow/wet-stone.jpg)

### 从垭口看云海

「山谷云海」调节谷内云层的浓度，设为零可比较原山谷。「云海基准高度」以垭口支撑面为局部零点，相机眼高为 1.55 m。山谷的远景深度来自单张图，局部云高用于这一机位的相对位置。沿相机射线从近坡以远积算云层的透射和散射，在首个可见表面处截止，所以近景舞者、经幡和穿出云面的山尖可以保持清晰。太阳时、风和闪电作用于谷内云层。[云海与天气着色](../src/render/features/alpineWeatherShader.ts)

打开 `/?scene=alpine-pass&snowCycle=1&cloudSea=1` 可同时播放雪转雨与云海。在相同机位、风相位和舞姿下，复测逐像素比较有雪和无雪时最靠近相机的材质与深度，并沿原石堆标注边界测量雪冠向外扩出的距离。云海对照以相同天气时刻、相同太阳位置分别开关云层。[石板边缘](../reports/meadow-dance/snow-relief/cairn-profile.jpg) · [草石埋入和显露](../reports/meadow-dance/snow-relief/ground-burial.jpg) · [云海开关对照](../reports/meadow-dance/cloud-sea/cloud-sea-comparison.jpg) · [固定机位录像](../reports/meadow-dance/snow-relief/snow-relief-to-rain.mp4)
