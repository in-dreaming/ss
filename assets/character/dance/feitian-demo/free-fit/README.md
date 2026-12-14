# Aera 穿飞天衣裙跳《飞天》

[在 ss 播放](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html) · [¼ 速看右前开衩](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?replay=kick) · [¼ 速循环转身](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?replay=turn) · [真实蒙皮复测与录像](./skin-contact/evidence/index.html)

Aera 使用原来的 [01-1-FeiTian 重定向](../motion/README.md)，全长 24.799752 秒，共 745 个动作帧。拖动时间轴、逐帧、倒拖或关闭布料动力学时，动作与衣物共享同一个采样时钟。首末姿态没有做循环过渡。页面默认从起点播放一次完整动作并循环。按钮「¼× 回放转身」会在 11.40–12.18 秒循环，保留重点区间前后的动作；「播放整段」恢复正常速度。可随时切换全身、双臂或大腿镜头，也可以转到背面，并分别隐藏裙摆或披帛。

[第 579 帧的小腿与裙面](./calf-repair/README.md)以及[官方 NeDO 与本试装的用法对照](./calf-repair/research/README.md)另有独立记录。

## 当前接触处理

保留上一版 NeDO 缓存和原始 BVH。包覆、长度恢复与衣物渲染绑定完成后，整张外裙按 [Aera 膝盖到脚趾的真实蒙皮](./skin-contact/README.md)烘焙接触位移。所有姿态使用相同的规则。可用标记直接观察 [3.17 秒右脚踝](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=3.17&shot=rightShin)和[11.77 秒左脚踝](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=11.77&shot=leftShin)。

## 试装内容

- 服装使用 [nick2046 的 Feitian](https://sketchfab.com/3d-models/feitian-ancient-chinese-fairy-d866c97dace74661a0527d7dc1cdf21e)。从原人物提取的胸衣、腰带、前开衩外裙及连续披帛保留原贴图。源样衣、改动说明与 [CC BY 4.0 署名](../wardrobe-study/ATTRIBUTION.md) 随仓库保存。四件衣料依 Aera 身形重新拟合，改变了裁口、披帛的静止形状及固定处，另加深色舞蹈内衬。开衩允许抬腿时直接看见大腿与内衬。复测中的穿入指衣料三角面穿过皮肤。原样衣仍可[独立旋转查看](../wardrobe-study/index.html)。
- 上衣与腰间衣物跟随角色，裙摆和披帛各有独立拓扑。两者用真实 tinyNeDO v3 权重在一轮 WebGPU 仿真中求解，结合随动作更新的身体碰撞与约束。网页按需读取全段缓存并传回每件原始衣物的渲染网格。切换「仅动作导引」可比较同一姿态下的差异。细节见[烘焙与校验方法](./physics/README.md)。
- 未遮罩角色皮肤。角色和动作继续使用各自的资产条款，见 [Aera 记录](../../../body/metahuman_hanfu/README.md)、[动作说明](../motion/README.md)与 [tinyNeDO 许可](../physics/vendor/tiny-nedo/LICENSE)。原齐胸汉服的文件、动作与仿真缓存保持独立。

## 如何复核

在 ss 根目录启动静态服务，然后打开上述播放链接。播放需要 WebGL，重新烘焙需要 WebGPU。

```powershell
$env:PREVIEW_PORT = '5237'
node preview/server.mjs
```

在本试装目录运行以下命令。完整录像逐帧取自本版播放器。Playwright 使用本机 Chrome，录像编码使用 ffmpeg。

```powershell
node physics/check.cjs
node --test skin-contact/tools/playback.test.mjs
py -3.12 -B skin-contact/verification/check.py --require-clear
node tools/release-check.cjs
```

[当前几何复测](./skin-contact/verification/README.md) · [同机位对照、截面与整段录像](./skin-contact/evidence/index.html) · [求解与重建](./skin-contact/solver/README.md)

## 以往版本的测量

[前版复测摘要](./evidence/README.md)列出了转身和全段结果，可以在[并排慢放](./slit-repair/evidence/kick-compare.mp4)中比较 14.60 秒前后右前开衩与抬起的右腿。两侧使用相同的身体、材质、姿态和机位。见[裙片修改与回归检查](./slit-repair/README.md)。

[全段接触与帧间测量](./verification/README.md)独立读取浏览器显示的衣物表面和蒙皮，检查双向边与三角面相交及近距离绕臂角。检测范围、阈值和限制随结果记录。换衣、改代理、改贴身映射或换动作后，都应重新烘焙或复测相应输出。录像和摘要应随最终缓存更新。
