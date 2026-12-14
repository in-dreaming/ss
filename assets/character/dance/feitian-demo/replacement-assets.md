# 垭口《飞天》舞者换装候选

## 按游戏主角品质重新选角

在垭口远景看裙摆和手臂之间的空隙，切到近景看眼睛在转头时能否接住天光。飞天造型优先看《永劫无间》迦南与《燕云十六声》醉花阴。用于实际检验脸部和头发的《剑星》EVE 移植包已下载并在 Blender 检查。以下候选均未在 ss 试装。

**本地已核验的游戏角色**。WhiteMageSunny 发布的《剑星》EVE「Planet Diving Suit」含 6 个 FBX 和 61 张 TGA。2026-12-11 用 Blender 5.1 分别导入了角色的 5 个 FBX。脸部有 35,994 个三角形、62 根骨骼、169 个非基准形态键，有单独的眼球折射、泪线、眼眉等材质槽。身体有 297 根骨骼，前发、马尾和发饰分别带蒙皮。身体网格包含潜水服材质，换舞衣前要检查遮盖处的几何。FBX 的材质槽不能直接复现原作的眼部渲染。文件包 SHA-256 为 `eb2a4d52c90d787b4350c9401d3871bb0d0e2f3f1329a1bd3fef85b42b1d8692`。[移植作者展示和下载](https://www.deviantart.com/whitemagesunny/art/Stellar-Blade---Eve-%28Planet-Diving-Suit%29-1201685025)

- **迦南「龙门·飞天」与「丝路长歌·素雪流霞」**。先看龙门石窟联动片的整身，再看「素雪流霞」的双形态展示。社区作者冷月无声发布过确切标为「龙门·飞天」的《嗜血印》模组，Steam 公开记录是 23,009,256 字节，没有公开文件直链或可编辑 FBX 说明；不能据此确认能导出完整发片、裙面与披帛。[龙门联动展示](https://www.youtube.com/watch?v=raQWTONMDRQ) · [素雪流霞官方展示](https://www.youtube.com/watch?v=wDcDtcfHRMs) · [网易端游公告](https://www.yjwujian.cn/news/update/20261123/33456_1320346.html) · [同款社区模组](https://steamcommunity.com/sharedfiles/filedetails/?id=2917856318)
- **《燕云十六声》醉花阴**。田湉以汉唐古典舞为基础，将舞者设定为飞天。官方片能对照手臂翻转时手指的剪影、金绸的轨迹和衣摆的层次，适合拿来跟现有 BVH 同类姿态对比。已查到的是呈现和制作资料，可编辑的这套整角源文件仍待核实。[官方舞蹈片](https://www.bilibili.com/video/BV1Hm421M7LX/) · [主创说明](https://www.yysls.cn/news/official/20240322/37780_1144901.html)
- **蒲美美《敦煌天女》**。翼狐网将案例工程列为课程配套文件，流程涉及 CC4 人体、MD 飘带、布料低模、刺绣和 UE5 展示。最终展示为静帧，目录含裤装。若要直接用于全段《飞天》，还要核实中立姿态、身体蒙皮、贴图、可独立导出的飘带以及适合动作的长裙。[免费宣导片](https://www.yiihuu.com/v_313818.html) · [课程、软件和配套文件](https://www.yiihuu.com/a_12191.html)
- **《黑神话：悟空》四妹**。游戏科学角色美术师 Joseph Liu 的作品页可用作写实人脸目标。作者另有角色毛发、布料和物理效果分解。本轮未验证网上的 Blender 移植包在 ss 里的眼部材质、毛发或权重。[四妹角色原作](https://airoamer.artstation.com/projects/BkXzqm) · [毛发与布料分解](https://airoamer.artstation.com/projects/qJeVED)

## 上一轮商城候选

**垭口全身镜头优先选纳雏玉的敦煌飞天舞娘（483906）。** 作者三视图里，双环髻勾出头顶轮廓，青色长帛从手臂垂到裙侧，赭金色外裙和浅色内裙在正、侧面都能分辨。若重点是保留 Aera 已校好的脚步和体型，可以先换锦艺尚的《腾云》舞衣。下列规格来自作者商品页。付费文件尚未购入，尚无候选在 ss 中的实机效果或碰撞结果。

| 候选 | 能拿到什么 | 对 ss 的意义 |
| --- | --- | --- |
| **纳雏玉 · 敦煌飞天舞娘（483906）** | 作者列出可分件的完整人体、PBR 贴图、2K 主贴图和 3ds Max 2015 工程。商品属性显示 61,495 面，绑定、动画两项均为叉号。 | 双环髻、额饰、青色披帛与分层长裙最贴近目标。确认有能合法使用的 MAX 转换工具或能从作者取得 FBX，再把新身体、头发及服装固定部位蒙皮到动作骨架。裙摆、披帛另建 NeDO 代理。个人 ¥89、企业 ¥356、企业扩展 ¥890，游戏或应用内置列在企业扩展档。开放源码仓库公开发布可单独下载的模型另核再分发权。[作者三视图](https://img.cgmodel.com/image/2021/1031/cover/1644578-1446497717.jpg) · [规格和授权](https://www.cgmodel.com/model/483906.html) |
| **角色制造者 · 敦煌飞天舞者（659298）** | 作者列出 Maya 2022 / Arnold 工程、骨骼与表情绑定文件、FBX、OBJ，以及 4K 颜色、法线、粗糙度、金属度等贴图。页面记录 316,155 面，以四边形为主。 | 整套人物的头面、服装和首饰已有统一设计。应先确认 **FBX 本身是否带蒙皮、头发能否转发片、琵琶能否拆下、裙摆与披帛能否独立导出**，再决定是否购买。需另做实时网格并转换材质。个人 ¥129、企业 ¥516、企业扩展 ¥1,290。页面授权比较中「游戏、应用程序等载体的内容内置」仅企业扩展栏打勾；如要把 GLB 作为公共仓库文件提供下载，需单独核对再分发权。[商品和授权比较](https://www.cgmodel.com/model/659298.html) · [作者造型预览](https://img.cgmodel.com/image/2023/0831/cover/1927584-1741309555.jpg) |
| **锦艺尚 ·《腾云》** | 敦煌飞天题材的衣装，提供 46 MB 的 ZPRJ 制衣工程和 35 MB 的 OBJ 压缩包。页面个人档 US$3，扩展商用档 US$15。 | 有纸样便于按舞者腿长、步幅和抬臂姿势调开衩、裙围与帛长。预算最低的完整衣装候选，需另配角色、头发并建立蒙皮与布料代理。标准许可商业作品有销量或月浏览量上限，扩展许可解除这些上限。两种授权都限制独立分发素材。[作者商品页及预览](https://www.artstation.com/marketplace/p/JrLGg/l-w-p-studio-chinese-tang-dynasty-hanfu) · [ArtStation 协议第 4(c) 条](https://www.artstation.com/marketplace-product-eula) |
| **MetaCulture · 唐代宫女 001** | 作者列出绑定好的 MetaHuman 头与身体、绑定头饰、材质贴图与 Chaos 服装，交付 Unreal Engine 工程。作者说明支持 UE 5.6 起，宣传图取自 UE 5.6 实时编辑器。 | 适合从现有 UE 工程出发制作东方头面和唐代发饰。造型取自宫女，仍需换飞天舞裙和披帛，转换头发与 Substrate 材质。商品页可选购，本次公开页面未显示可复核的价格。发布时按订单列明的许可使用。[作者商品页和实时演示](https://www.fab.com/listings/79ec8e1b-da0c-4d5d-a33b-72c4999af940) · [Fab 标准许可](https://www.fab.com/eula) |

659298 的作者正面图展示了红色面纱、披肩直发和短前裙，双臂上有短红系带。它可以提供另一种舞者造型，要还原当前要看的长披帛和裙摆仍需补做服装。[正面预览](https://img.cgmodel.com/image/2023/0831/cover/1927584-1741309555.jpg)

已检查本地 Aoi。Aoi 有独立的脸和身体，Aera 已经使用其双髻发型，Aoi 自带衣物是衬衫和短裤。免费候选中，sherrsyx 的作者预览是无五官的动作假人，《敦煌thj》的预览是舞台和远处人物，无法据图确认有满足需求的可换装舞者。《红景天》的免费档是半裙。当前 nick2046 的四件试装衣物共 7,696 个三角形。[sherrsyx 预览](https://sketchfab.com/3d-models/dunhuang-dance-adult-female-8190d0df970c4b8b954e83f2f8b37b0e) · [《敦煌thj》预览](https://sketchfab.com/3d-models/thj-2047cb26cc5a42d88269b5e67425b444) · [《红景天》免费档](https://www.artstation.com/marketplace/p/XKzae/chinese-traditional-clothing) · [现有试装资产](./costume-options.md)

如果想先换一位已有实时绑定的舞者，IdaFaber 的 Lihua 提供 FBX、UE5 人形骨架、可换装身体、三种发型和面部表情形变。作者展示的是红白武服，需另外配飞天舞衣，适合把角色本体与服装分开选购。[Lihua 作者展示](https://www.fab.com/listings/f3d21367-7462-4357-9042-4eb049fe9251)

### AAA 游戏角色与写实数字人

**Epic Games 的 Yin 是免费、可领的完整游戏角色，适合当作 ss 的第一位画质对照。** 她来自已经发行的《Paragon》。官方 PC 实机视频能看到转头、挥臂和扭身时的脸型与发型，Fab 三款皮肤的全身图能直接看清露肩、分片下装和靴子的轮廓。Epic 列出 OTOY 面部扫描、3D Scan Store 身体扫描，以及角色模型、动画、动画蓝图、皮肤和特效。Fab 交付 UE 内容包，两档均为零价。官方说明采用 UE 项目举例，当前商品数据列出的授权组是 Fab Standard，具体以领取时记录为准。[免费角色包](https://www.fab.com/listings/dc21702b-7f1e-4aa5-a747-78d519f5fb51) · [官方 PC 实机](https://www.youtube.com/watch?v=DGMsUWVNgkA) · [商品格式与档位](https://www.fab.com/i/listings/dc21702b-7f1e-4aa5-a747-78d519f5fb51)

**要同时保留写实近景和古装轮廓，选 MetaCulture 的唐代宫女 001。** 已看过作者在 UE 里拍的眼部特写，眉毛、睫毛、下眼睑和额间花钿都有清楚的细节。交付的是 UE 工程，含绑定的 MetaHuman 头、身体、头饰、Chaos 服装和作者的展示关卡。它给《飞天》省下的是整套头面与古装造型。原衣是宫女服，起舞用的长披帛与开衩裙仍需配做。[UE 工程与作者展示](https://www.fab.com/listings/79ec8e1b-da0c-4d5d-a33b-72c4999af940) · [UE 眼部特写](https://media.fab.com/image_previews/gallery_images/05974381-47b7-4b97-b49c-fbb4999662cb/a0127817-b979-41f3-8284-1f8ab7edbbed.jpg)

两套候选均未在本机领取或导入 ss。拿到工程后，先把角色的蒙皮网格、骨架、贴图和可实时渲染的头发导入 ss，在同一机位复现一张 UE 近景。重点对照眼睛的高光、发际线和皮肤在侧光下的层次。随后重定向原 BVH，检查肩、髋、脚底与新体型，再为舞裙生成 NeDO 缓存。Yin 应先检查卸下盔甲后的身体覆盖范围，宫女应先确认导出的头发表示和 Substrate 材质在 ss 的等效实现。

## 在垭口验收

先在标定机位拍同一舞姿和一张脸部近景，使用原有晨光、天光及太阳换边，检查肤色、发际线、发簪轮廓和披帛的透光。对整角色重新映射原 BVH，以新身体的实际蒙皮复核腿长、脚底高度和碰撞形状。腰头固定到骨盆，裙摆与披帛各建低模代理并重新计算 tinyNeDO。验收时半速看 11.60–11.97 秒转身，再对照 3.17 秒、14.60 秒和显示第 579 帧，最后比较完整 745 个姿态及帧间接触结果。现有裙面顶点与缓存的对应关系只适用于原裙。[旧衣整段复测及采样口径](./free-fit/skin-contact/verification/README.md)
