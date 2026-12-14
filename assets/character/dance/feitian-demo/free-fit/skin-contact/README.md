# 用 Aera 实际蒙皮约束飞天裙面

本目录的接触修正在 tinyNeDO 解算、包覆修正、长度恢复、厚度偏移和最终服装绑定之后运行。输入是完整外裙的显示三角面与同一时刻的实际角色蒙皮。它只生成裙面顶点的位移，不重写 BVH、人物、腰带或披帛。NeDO 的原始发布缓存保持不变，前一版已有的试装修正也随基线保留。

[在 ss 查看 3.17 秒](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=3.17&shot=rightShin) · [查看 11.77 秒](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=11.77&shot=leftShin) · [回到 14.60 秒](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?t=14.6&shot=legs) · [看第 579 帧](http://127.0.0.1:5237/assets/character/dance/feitian-demo/free-fit/index.html?frame=579&shot=calf)

## 这次改了多少

| 验收位置 | 上一版 | 真实蒙皮修正后 |
| --- | ---: | ---: |
| 3.170 秒，右下腿及脚部最大裙面穿入 | 28.602 毫米 | 0 毫米 |
| 11.770 秒，左下腿及脚部最大裙面穿入 | 29.227 毫米 | 0 毫米 |
| 14.600 秒，高抬右腿 | 裙与大腿、双侧下肢无相交 | 671 个裙面顶点保持原位 |
| 第 579 帧，19.266474 秒 | 裙与双侧下肢无相交 | 671 个裙面顶点保持原位 |

全段在四分之一帧网格和指定时刻共取 2,982 个姿态，另查 1,489 个原生帧之间三等分的姿态。两组只在起点重叠。在 4,470 个不重复的姿态上，裙面与双侧下肢及大腿均未检出边面交叉。外裙的非相邻裙片自交没有增加，原本存在自交的采样数从 134 降至 126，单个姿态的峰值仍为 23 对。

为绕开脚踝，布料会向外鼓起并局部收褶。整段最大顶点修正为 23.8 厘米；在 11.90 秒附近，整张裙面的三角面面积之和比同姿态的未修正版小约 11.2%。单个顶点相邻原生帧间的最大移动从 113.4 增至 117.6 毫米。位移统计与逐姿态边长、面积变化见[形变报告](./evidence/shape.json)。约 11.90 秒时，下摆装饰边有一处原本平缓的窄褶变尖，涉及的一片三角形面积从约 194 缩到 20 平方毫米。可在[同机位画面](./evidence/hem-11.90.jpg)或[局部量测](./evidence/hem.json)中复核。

在所有 951 个裙面发生变化的加密姿态中，变化的三角面没有碰到手指、双臂或躯干，原有接触的未动裙片保持原样。改动前原生动作的 745 帧中有 183 帧裙摆穿入下肢，改动后为 0 帧。错开插值的披帛检查仍有一个旧接触：20.555 秒，披帛在左小腿有约 0.053 毫米的擦碰，前后网格与测量相同。此修正仅作用于裙面。

## 身体和衣料

- [校准源码与回放抽查](./calibration/README.md)从 Aera 的 Body skin 建立左右膝、胫、踝、脚与趾的材质三角面索引，再用相同骨骼、权重、绑定矩阵和当时的姿态得到世界坐标。包含 18,904 个真实三角面。以 Three.js 蒙皮输出为参考，1,493 个姿态中最大顶点偏差约 0.00014 毫米。
- 这次校准补上了旧下腿检查漏掉的 4,544 个趾部三角面和 984 个大腿下端三角面。某些趾骨的名称同时包含 middle 或 index，旧规则曾把它们归入手指。
- 同时检查皮肤边穿进裙面、裙边穿进皮肤，必要时在相交三角形内部加密采样。顶点本身全在身体外面时，三角形内部仍可能穿过小腿。左右分开统计，双腿交叉时另一侧腿和大腿同样参与复测。
- 整段使用一致的几何条件，验收时刻只存在于验证和镜头脚本里。缓存按均匀的时间网格保存最后的世界坐标位移，只在非零处占空间。随机跳帧和倒放会重新从当时的原始 NeDO 裙面插值，不会累计位移。

## 播放与复测

从 ss 根目录用 PowerShell 启动静态预览。若本机 5237 已有服务，可直接打开上面的链接。

```powershell
$env:PREVIEW_PORT='5237'
node preview/server.mjs
```

在播放器地址加上 `&contact=previous` 可用同一机位查看前一版原样衣料。两种版本都使用相同的 Aera、BVH、衣物材质和 tinyNeDO 权重。仅动作导引模式保留其原来含义。

[同机位图、几何截面与全段录像](./evidence/index.html) · [原生帧及半帧逐姿态测量](./verification/current-full.json) · [整段四分之一帧](./verification/current-quarters.json) · [精确时刻](./verification/current-anchors.json) · [实际衣料边长、面积与位移](./evidence/shape.json)

## 适用范围

校准选取的是这一版 Aera 的真实皮面。更换身体拓扑、体型、服装或舞蹈后须重新烘焙并复测。播放器会核对裙面拓扑、原 NeDO 缓存和新位移缓存。当前版本离线生成接触修正；播放时进行插值。抽样能检出实际交错，不能给未采样的所有连续时刻提供数学保证。

## 从保存的 NeDO 结果重建

从 `free-fit` 目录运行。基线模式使用归档播放器，防止把接触位移重复叠加。`protected` 模式先让下摆向腿外侧鼓起，必要时沿原有布面抬起，再用真实手指、双臂和躯干保护邻近裙片。保护幅度在空间和时间上平滑过渡。最后复查双侧腿、整张裙面和未缝合的非相邻衣片。

```powershell
$env:SKIN_BASELINE='1'
node skin-contact/verification/gather.cjs "$env:TEMP/ss-skin-reference" half nedo
Remove-Item Env:SKIN_BASELINE
py -3.12 -B skin-contact/solver/build.py "$env:TEMP/ss-skin-reference" "$env:TEMP/ss-skin-rebuild" --response protected --workers 4
py -3.12 -B skin-contact/tools/stage.py "$env:TEMP/ss-skin-rebuild/protected/deltas.i16.bin" "$env:TEMP/ss-skin-reference" "$env:TEMP/ss-skin-staged" --receipt "$env:TEMP/ss-skin-rebuild/protected/receipt.json"
```

[几何求解器](./solver/README.md)和[碰撞覆盖校准](./calibration/README.md)分别记录了输入和单位。顶点位移按 0.1 毫米量化，打包会逐分量解码核对。已有发布可用 `py -3.12 -B skin-contact/verification/check.py --require-clear` 验证接触报告，用 `node skin-contact/tools/release-check.cjs` 验证四个指定姿态、网页测点、倒拖、播放和完整录像。上一版数据另存于原目录，可用 `py -3.12 -B calf-repair/verification/check.py --source-overlay skin-contact/baseline` 验证。

