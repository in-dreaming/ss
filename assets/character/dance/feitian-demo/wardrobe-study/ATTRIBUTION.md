# 飞天研究样衣署名

原作 [Feitian (飞天) Ancient Chinese fairy](https://sketchfab.com/3d-models/feitian-ancient-chinese-fairy-d866c97dace74661a0527d7dc1cdf21e) 由 [nick2046](https://sketchfab.com/nick2046) 创作，依 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) 提供。作者称其为赛博朋克风格的飞天。此研究样衣及由它渲染的预览沿用 CC BY 4.0，原作者未参与本次改制或试装。

核对的源 GLB 来自 [AllenAI Objaverse 的公开模型记录](https://huggingface.co/datasets/allenai/objaverse/blob/main/glbs/000-030/d866c97dace74661a0527d7dc1cdf21e.glb)，署名和许可证以 [Sketchfab 作者元数据](https://api.sketchfab.com/v3/models/d866c97dace74661a0527d7dc1cdf21e) 为准。

在 Blender 中从整个人物按空间连通部件提取胸衣（3,936 个三角形）、披帛（2,040）、开衩外裙（1,024）和腰带（696），共 7,696 个三角形。保留原服装材质与 UV。去除了身体、眼睛、头发、鞋靴及单独的首饰。输出不含骨骼与动作，当前为原角色 A 姿所穿的尺寸。披帛在原作中为静态弧形，尚未展平建布料代理、重配纹理或在 Aera 的《飞天》舞段验证。

- [四件衣物 GLB](./feitian-garments.glb)
- 衣物本地渲染 [正面](./garments-front.png) · [背面](./garments-back.png)

本次几何提取与 Blender 渲染于 2026-12-10 完成，未修改或覆盖 ss 中的齐胸汉服、舞者、布料缓存和试装页。

## Aera 动态试装的改动

[单独的动态试装](../free-fit/index.html)沿用以上四件 CC BY 4.0 衣物的原贴图，将胸衣和腰带适配到 Aera，收窄外裙上段的开衩，并把披帛从高拱改成肩背承托、两端自由下垂。裙摆与披帛各自映射到 NeDO 代理上。另制深色舞蹈内衬。原作者未参与或认可这次改制。CC BY 4.0 的说明适用于衣物资产，Aera、动作和求解器各自的条款见[试装说明](../free-fit/README.md)。

[石青与朱砂试色](../free-fit/index.html?dancerLook=feitian)沿用上述衣物网格，重新绘制裙、上衣、腰带与披帛的颜色和边饰。[试色材质](../../../../../scenes/meadow_dance/feitian-look.mjs)
