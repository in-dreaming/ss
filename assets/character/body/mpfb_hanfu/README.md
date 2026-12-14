# 齐胸汉服的试装女体

[人体 GLB](./meadow-adult-female-fit.glb) 是独立的带蒙皮模型，保留原始骨骼静止姿势。身高 1.670 m，包含一套 53 关节骨架、人体和双眼两件网格。全身 26,756 个三角面（不含眼睛）。文件没有汉服、毛发、舞蹈或物理解算。适合试装和动作验证。

人体、游戏骨架和权重来自 [MPFB](https://github.com/makehumancommunity/mpfb2/tree/3dd4b202ab5c2f1ac47e391d89302e0258ca3803)，双眼来自 [MakeHuman 核心眼睛素材](https://github.com/makehumancommunity/makehuman/tree/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/eyes)。上游图形资源与本次输出按 [CC0 1.0](./LICENSE-CC0.md) 提供。用于试装的衣服另属 [Style3D CG](https://sketchfab.com/3d-models/tang-dynasty-chest-high-hanfu-63fc3f79926c4e999accc0a6407c23bd)，服装本身的 CC BY 4.0 署名要求不变。

## 实际调整和已知限制

生成成年女性人体后，按试装需要把足底归零，身高定为 1.67 m，温和收形上部躯干，保留原有 UV、权重和骨骼。离地 1.24 m 的人体水平截面宽、厚分别为 28.36 cm 和 17.77 cm。原衣的浅色内层候选在同一平面包络约为 29.6 cm 和 18.0 cm。这是单一截面外包框的对照，无法给出实际布身余量。侧面试装仍有肩和上臂局部显露，抬臂前需拟合袖片。

在 Blender 中转动左大腿验证权重，1,993 个顶点移动超过 1 mm。Three.js r187 下实际加载并摆出低臂试装姿势。细节见 [原始试装记录](G:/work/games/tests/image2game/meadow-research/body-fit/refined/measurements.json) 和[试装图](G:/work/games/tests/image2game/meadow-research/body-fit/refined/fitting.png)。截图为了检查层叠改用透明度阈值，未更改原始服装材质文件。

[fitting-reference.json](./fitting-reference.json) 包含静态试装相对位置、两臂预览四元数和敦煌舞 22 个源关节的候选对应。已对照三份 BVH 和人体校验名称。动画还需校正逐骨参考姿态、根位移和足底；此文件不会自动生成舞步。人体 SHA-256 为 `8f425b2bd41bd43ea3d2e31a146e9f50236d69059a79a9e57726f57478e16e6d`。
