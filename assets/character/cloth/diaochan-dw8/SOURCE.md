# 貂蝉常服

原作是 Omega Force / Tecmo Koei 的《真·三国无双7》（海外名 *Dynasty Warriors 8*，2013）。试穿使用 Sticklove Team / Love2Raid 的 XNALara 移植，包内说明限定为学习和同人创作，并要求勿重新分发。原包及说明见[模型发布帖](https://www.freestepdodge.com/threads/pc-community-mod-resources.5565/post-286261)。

`garments.glb` 使用原作的裙片、内衬、上衣、肩纱、袖子和饰物，重新适配 Aera 的骨架。原包的颜色、法线和高光图均为 1024 × 1024。粗糙度由原高光图转换。WebGPU 页面可在同一舞姿和光照下切换原飞天裙和这套舞衣。

貂蝉裙片由骨骼蒙皮驱动，并读取针对《飞天》和 Aera 腿部三角面烘焙的接触位移。内衬同步跟随对应外片。原飞天裙和 EVE 马尾各自使用已有的 tinyNeDO 缓存。改动裙片拓扑、骨骼权重或舞蹈后须重新烘焙貂蝉裙片的位移。

在 ss 根目录运行以下命令可以从已解压的原包重建试穿网格。Python 环境需要 NumPy、SciPy 和 Pillow。

```powershell
python assets/character/cloth/diaochan-dw8/fit.py "<原包目录>/Diaochan/generic_item.mesh" assets/character/body/metahuman_hanfu/hanfu-dancer.glb assets/character/cloth/diaochan-dw8/garments.glb
```

开发服务运行时，执行 `node tools/scene-generation/rebuild-dw8-skirt.mjs` 可从实际蒙皮重新采集舞姿、用 Blender 烘焙裙腿接触并输出到临时目录。脚本支持用 `ALPINE_URL` 设置服务地址，用 `BLENDER` 设置 Blender 路径。
