# 齐胸汉服舞者

运行时请使用 [hanfu-dancer.glb](./hanfu-dancer.glb)。身体、脸、发卡和玉花簪使用同一套蒙皮骨架，服装单独加载，方便换装、制作碰撞体和接布料模拟。[hanfu-dancer.blend](./hanfu-dancer.blend) 保留了可编辑网格、骨架和已打包的贴图。[头像](./portrait.png)为该角色实渲。

## 试装

在 ss 根目录运行以下命令，然后打开 [试装页](http://127.0.0.1:5237/assets/character/body/metahuman_hanfu/fitting.html)。此页使用 ss 自带的 Three.js 和 GLTFLoader，不依赖外部服务。

```powershell
$env:PREVIEW_PORT = '5237'
node preview/server.mjs
```

- “侧面”和“背面”可查看双髻轮廓，“转头测试”可观察头发与簪的绑定。
- “仅看角色”会移除衣物并恢复手臂原始姿态。“检查穿插”则保留试装姿态，同时关闭衣下皮肤遮罩。遮罩只影响网页绘制，不影响 GLB 的完整几何，也不会提供布料碰撞。
- 试装时将服装坐标缩放为 0.001，将角色等比缩放为 0.95119，并以双肩关节距地 1.325 米为依据落位。角色源身高约 1.736 米，不含头发。模型文件保留其原尺寸。
- 距地 1.24 米处，静态人体躯干的截面约宽 27.7 厘米、深 18.8 厘米。原裙胸带内侧同高的包围尺寸约为 29.6 × 18.0 厘米。截面可以帮助确定改衣方向，不等同于胸围或动态间隙。未调整服装时，肩背和腿部在原始参考姿态下可穿出衣物。动态试装需要给胸带前后和腋下留量，并制作模拟用的身体碰撞体。
- [加载与衣下遮罩验证](./verification/fitting.json)记录了角色位移、四根手臂骨骼的局部旋转、蒙皮移动以及遮罩影响的三角形数量。

## 来源与可编辑文件

- 在 MyProject2 里打开 `/Game/MetaHumans/HanfuDancer/MH_HanfuDancer` 可继续编辑。此角色是 `/Game/MetaHumans/M28_Presets/MH_Aera` 的独立副本。已重新从磁盘加载并确认双髻、眉毛和睫毛的 wardrobe 选择。
- UE 角色使用原生 `Hair_S_UpdoBuns`。GLB 使用相同发型的 LOD0 发片，将覆盖率转换为透明纹理；青玉花簪是导出装配时添加的独立部件，可在 Blender 或运行时单独隐藏。簪不在 UE 的 wardrobe 中。发片和发簪刚性跟随 `head`，没有独立发丝动力学。
- 身体、头部、基础色和法线来自 Aera。GLB 使用 Aera 的长眉遮罩和微卷睫毛。眼球和牙齿的几何来自 Aera；虹膜、巩膜和牙齿的基础贴图复用本工程 MHC_ASH 的烘焙资产，虹膜调整为深栗色。皮肤明暗在颈肩交界处作了校正，并将法线转换到 glTF 坐标约定。
- UE 的 MetaHuman Creator 作者资产保留在工程中。GLB 使用标准 PBR 蒙皮和发片，不包含 RigLogic 表情驱动器、UE 专用皮肤散射或眼部折射。MetaHuman 资产使用遵循 [Epic 的 MetaHuman 授权](https://www.metahuman.com/license)。
- 汉服来自 [Style3D CG 的 Tang Dynasty Chest-high Hanfu](https://sketchfab.com/3d-models/tang-dynasty-chest-high-hanfu-63fc3f79926c4e999accc0a6407c23bd)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本页从仓库已有路径加载服装，未将其并入角色或修改原文件。

## 规格与验证

GLB 使用米制、Y 向上、面向 +Z。共有一套 1,046 关节骨架、169,244 个三角形和 8 张内嵌纹理。适合先做单舞者演示。各部件三角形数量与 SHA-256 见 [manifest.json](./manifest.json)。

- [蒙皮测试](./verification/skin-test.json)检查绑定姿态和单独转头时的顶点位移。[Blender 复开测试](./verification/embedded-images.json)确认所有材质使用的图像已打包。
- [UE 重开记录](./verification/ue-wardrobe.json)和[面部几何核对](./verification/source-head.json)记录预设来源和导出精度。
- [敦煌 BVH 骨名映射](./verification/bvh-joints.json)已对仓库中的三段舞蹈逐一核对 22 个源关节。GLB 未嵌入舞蹈，尚未做参考姿态旋转修正、足底接触或 NeDO 布料验证。

本机重建工作目录为 `G:/work/games/tests/image2game/meadow-research/mh-dancer`。其中 `ue-export` 保存 UE 中间网格及纹理，`hair` 保存发片和簪的制备脚本，`assembly/Rebuild.ps1` 可基于这些输入重新装配。日常微调可直接从本目录的 Blender 文件开始。
