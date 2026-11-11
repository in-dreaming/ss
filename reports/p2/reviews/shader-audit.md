# Shader / 渲染管线实现级缺陷审查（shader-audit）

审查对象：`src/render/three/ThreeBundle.ts`（1264 行，`@ts-nocheck`），P00–P18 全屏 deferred + 屏幕空间统一管线。
方法：逐行通读 + 真实 Chrome/WebGPU GPU 回读（`window.__P2_RUNTIME.readSignalStats`）。
环境：Vite `http://127.0.0.1:5189/`，1440×900，默认场景 `t01_color_bounce_box`（strict_screen + fxaa），部分项切到 `presentation` / `scripted` / 消融配置。

审查脚本（只读、可复核）：
- `tools/p2/_review-shader-probe.mjs` —— 全信号统计 + 6 帧时序稳定性 + debug 视图截图
- `tools/p2/_review-shader-ablation.mjs` —— 逐特性消融（shadow / transport / SSR / FSSS / TAA / 运动相机）
截图：`reports/p2/captures/_review-shader-debug-*.png`

> 已按分工排除此前修复的 7 项（clearAlpha 哨兵、NoBlending 强制 alpha、replay frame-0 相机、直接光 1/π、GI 历史独立 RT、GI miss 按 tap 比例加权、view/world 空间转换），以下不重复报告。
>
> 结论口径：**「确认 bug」= 有代码事实 + 数值/图像证据**；**「可疑但需验证」= 机理明确但触发条件未构造或未数值确认**。

---

## 一、确认 bug（按严重度排序）

### A1【高】FSSS-A（P13 融合在 P12）实质是 no-op，整套 `config.fsss` 多为死参数

- `src/render/three/ThreeBundle.ts:1186-1196`（P12）、`:831`（P00 只设 `u.fsssStrength`）、`src/contracts/renderer-config.ts:74-84`
- **机理**：`spread = tau * 0.012 * fsssStrength`，其中 `tau = 1 - transmittance ≈ 0.08`，故 spread ≈ 0.0009 UV（约 1.3 px @1440）；5 个 tap 偏移最大仅 `spread*3 ≈ 0.0027 UV`（约 4 px）。每个 tap 计算 `c*transmittance + inscatter`，而 `c` 是邻域 `ClearOpaqueHDR`、`transmittance/inscatter` 是当前像素值 —— 与 `fogged = clear*T + inscatter` 几乎相同，`blurred ≈ fogged`，`mix(fogged, blurred, 0.9)` 无可见效果。`config.fsss` 的 `scale / mipLevels / variant / spreadScreenFraction / opticalDepthPower / historyMaxFrames / transparentSources` 全部**从未被任何 shader 读取**；没有多尺度 / mip 链，"normalized_multiscale_a" 名存实亡。
- **数值证据**（消融，`fsss.enabled=true, strength=0.9`）：`FoggedHDR.mean` 0.1912/0.1468/0.1534 → 0.1913/0.1467/0.1534（变化 ~1e-4），`FinalHDR.mean` 0.2056/0.1677/0.1804 → **完全相同**（0.2056/0.1677/0.1804）。
- **建议修法**：用 `config.fsss.spreadScreenFraction` 与 `mipLevels` 实现真正的多尺度邻域扩散（并让 spread 与 `strength/scale` 解耦），或把该特性明确标注为未实现、从 config 移除死参数。

### A2【高】时域抖动 / 多帧采样链路完全断：`u.jitter`、`u.frame` 是死开关，GI/SSR 采样逐帧完全相同

- `src/render/three/ThreeBundle.ts:825-826`（P00 赋值）、`:989-1004`（P07a 编译期固定 golden-angle 8 tap）、`:1051-1060`（P08 固定步长 march）、`:1022`（P07b `historyWeight`）、`:1232`（P15 `mix(fogged, clamped, 0.35)`）
- 关联：`src/core/InputSource.ts:124`、`src/contracts/replay.ts:232` 每帧生成 halton jitterUV；`src/runtime/createRuntime.ts:443-469` 设置相机时**不把 jitter 加进投影矩阵**；`createRuntime.ts:53-55` 的 `TAA_NOTE`。
- **机理**：runtime 每帧生成不同的 halton jitterUV，但 P00 仅把它写入 `u.jitter`，而 `u.jitter` 与 `u.frame` 在 1264 行中**除 P00 赋值外零引用**（已用 `u.\w+` 全量 Grep 核对），也没有任何 pass 把 jitter 用于子像素抖动或采样旋转。P07a 的 8 个 tap 角度、P08 的 8 步 march 全是编译期常量。结果每帧 `DirectionalRadiance` 完全相同 → GI 历史 `previous == noisy` → **稳态下 P07b 的 `mix` 收敛为恒等映射**（注意：是"恒定输入下的收敛"，不是代码失效 —— 第五节阶跃实验证明 P07b 的 `mix(noisy, previous, 0.6)` 确实执行且能正确滞后收敛）；P15 短历史同理。`transport.historyMaxFrames=8`、`reflection.historyMaxFrames=4` 配置存在却无任何多帧信息增益。
- **数值证据**：
  - 6 帧 stability：`FinalHDR.mean`（0.2056/0.1677/0.1804）、`History.mean`（0.19123/0.14676/0.15339）、`IndirectDiffuseIrradiance.mean`（0.07587/0.05073/0.0482）逐帧**逐个数字完全相同**。
  - `DirectionalRadiance`、`IndirectDiffuseIrradiance`、`GIHistory` 三者 mean/min/max **完全一致**（0.07587/0.05073/0.0482，max 0.93701），证明 GI 历史反馈是恒等映射。
  - `post.taa=false` 消融：`FinalHDR` 与 baseline 完全相同。
- **建议修法**：把 `u.frame`/`u.jitter` 注入 P07a tap 相位、P08 步进相位与 P15/P07b 采样；或把 jitterUV 应用到 `camera.projectionMatrix` 做子像素抖动，让历史真正携带多帧信息。（注意：这与"TAA 明确不接入"不同 —— 这里指已声明 `usesHistory` 的 P07b/P15 与 GI/SSR 时域采样链路整体空转。）

### A3【中高】SSR confidence 通道是死通道；SSR 与 envSpecular 未按置信度混合（能量重复加）

- `src/render/three/ThreeBundle.ts:1062-1065`（P08 输出 `vec4(hit*fresnel*ssrStrength, confidence)`）、`:1081`（P10 只读 `.rgb`）、`:1101-1103`（envSpecular 无条件 `.add`）
- **机理**：P08 把 SSR 置信度写入 alpha，但 P10 只取 `.rgb`，alpha **全文件无消费点**。且 `confidence` 未乘 `ssrStrength`，SSR 关闭时 alpha 仍非 0。P10 把 `indirectSpecular` 与 `envSpecular` 无条件相加，没有 `mix(envSpecular, indirectSpecular, confidence)`：SSR 命中区反射被重复叠加、未命中区 fallback 也没有按置信度加权。
- **数值证据**（消融表）：`IndirectSpecularRadiance.alpha` 在 baseline / shadowOff / shadowHard / transportNone / **ssrOff** / fsssOn / taaOff 下**全部恒为 0.16298**（含 `reflection.enabled=false`）；`ssrOff` 时 rgb 才归零，证明 alpha 与 SSR 开关无关。
- **建议修法**：P10 用 `confidence` 混合 SSR 结果与 env/probe fallback，并让 `confidence` 随 `ssrStrength` 归零。

### A4【中】per-object motion / G3 velocity / animations 完全未接线；G3.b(flags) 与 `u.objectMotion` 是死通道

- `src/render/three/ThreeBundle.ts:325`（`u.objectMotion` 定义后从未赋值/使用）、`:586`（G3 存 `motion` **未编码到 [0,1]**）、`:906`（P03 却按 `.mul(2).sub(1)` 解码，写入/读取端不一致）、`:653-656`（`animated` 数组）、`:911`（只输出 `.rg`，忽略 G3.b）
- 关联：`src/runtime/createRuntime.ts:289-291` 只取 `room.transparent`，**丢弃 `room.animated`**；`src/contracts/replay.ts:247` 的 `animations` 从未被任何 executor 消费；`flags`（G3.b，emissive 盒写入 `flags:2`）全文件无读取点。
- **机理**：replay 自带 `animations`（`emissive_panel_moving` sweep_x）与 `buildProceduralRoom().animated` 均无人驱动，所有 mesh 的 `motion` uniform 恒 `(0,0)`；G3.rg 的编码约定与 P03 解码不匹配；G3.b 写入但无用。velocity 只剩相机 reprojection 分量。
- **数值证据**：静止场景 `VelocityBuffer` mean/min/max 全为 `[0,0,0,1]`；`scripted` 运动相机下 velocity 仅含相机分量（mean≈[0.00665,0.00572]，max≈[0.07013,0.07971]），无任何 object 分量；Grep 确认 `animations / animated / flags / objectMotion` 无消费点。
- **建议修法**：统一 motion 编解码（写入端 encode 到 [0,1] 或去掉 P03 的 decode），把 replay animations 应用到 mesh 的 `motion` uniform，并让 P03 使用或删除 G3.b 死通道。

### A5【中】"AO" / HiZ 是伪实现：AOFilteredDepth 无滤波、P06 把线性深度当 AO、ConservativeHiZ 无层级

- `src/render/three/ThreeBundle.ts:915-918`（P04a 单点降采样）、`:921-933`（P04b 单级 4-tap max，无 mip 链）、`:975-977`（P06 `occlusion = 1 - aoDepth*0.15`）
- 关联：`src/contracts/renderer-config.ts:125-131` 的 `aoBackend:'shared_ssilvb'`、`contactShadows:true` 没有对应算法。
- **机理**：P04a 仅把 `G0.a` 原样点到 quarter-res，不做邻域滤波/SSAO；P06 用**绝对深度**线性衰减当 AO（远处物体整体压暗最多 15%），与几何遮蔽无关；P04b 只用固定的 4 个对角 tap 做 max，没有层级 reduce / mip 金字塔，不是 Conservative HiZ。
- **数值证据**：`AOFilteredDepth.mean=0.18214` 与 `GBuffer.a.mean=0.18228` 几乎相同（纯拷贝）；`ConservativeHiZ.mean=0.18396` 与 AOFilteredDepth **min/max 完全相同**（0.10588/0.30588，仅差 0.0018），debug 截图两者平均色也几乎一致（`_review-shader-debug-AOFilteredDepth.png` [102.56,104.13,106.44] vs `...ConservativeHiZ.png` [103.05,104.62,106.93]）。
- **建议修法**：实现真正的邻域 AO（半球采样/深度差遮蔽）与层级 HiZ（mip 链逐级 reduce），或把这两级明确降级为"无 AO、单级深度"并在 config 里对齐。

### A6【中】debug view 对所有信号套 ACES+gamma，且 FXAA 仍作用于数据纹理，alpha 通道从不显示

- `src/render/three/ThreeBundle.ts:767`（`taps = fxaaNodes.map(node => acesGamma(node.rgb.mul(u.debugGain)))`）、`:776`、`:1239-1247`（P17 debug 只设 `showBackground/debugGain`，未关 `fxaaOn`）
- **机理**：深度、velocity、transmittance、confidence 等**数据信号**全被 `acesGamma`（ACES + `pow(1/2.2)`）色调映射，暗部被大幅提亮，数值严重失真；debug 时 `u.fxaaOn` 未强制为 0，数据纹理被 5-tap FXAA 模糊边缘；`colorNode` 只取 `.rgb`，`FogPrefix.a`（透射率）、SSR confidence 等 alpha 量调试时从不显示。
- **图像证据**：`_review-shader-debug-AOFilteredDepth.png`（线性深度 0.1~0.3 本应显示暗灰 ~25-77）实测平均 RGB `[102.56,104.13,106.44]` 的亮灰，且球体/柱子边缘明显模糊；`_review-shader-debug-VelocityBuffer.png` 几乎全黑。sharp 统计显示各 debug 视图确实显示了不同信号（非全部重复 FinalHDR），但数值/边缘都被变换破坏。
- **建议修法**：debug 路径用线性 passthrough（或专用伪彩）而非 `acesGamma`，强制 `fxaaOn=0`，并提供 alpha 通道可视化。

---

## 二、可疑但需验证（机理明确，触发条件未构造或未数值确认）

- **S1（可疑）exposure 可能被双重应用**：`ThreeBundle.ts:827` `u.exposure = ctx.history.exposureScale`（`= 2**replayFrame.exposureEV`，见 `InputSource.ts:103` / `replay.ts:262`），`:858` 又 `u.exposure *= 2**environment.exposureEV`（`replay.ts:257`）。T01 replay 两字段都恰为 0 掩盖了问题；若某 replay 的 `environment.exposureEV` 与顶层 `exposureEV` 同时非零，曝光将变成 `2**(2*EV)`。需构造非零 EV 的 replay 数值确认。
- **S2（可疑）P00 覆盖 lightDirection 但不更新 shadowCamera 朝向**：`:837-842` 用 replay `light.position` 覆盖 `u.lightDirection`；`setShadowFrustum`（`:405-421`）只在 `loadScene` 调用一次，shadowCamera 朝向固定为 `[0.4,0.8,0.3]`。T01 replay `lights[1]` 在 frame 120 变 `enabled:true, position:[0,2.5,0.8]` —— replay 模式快进到 frame≥120 时，P05 用新方向而 shadow map 仍用旧方向，阴影应与光照错位。需 replay 模式快进验证。
- **S3（可疑）PCF 与 hard 阴影输出完全相同**：消融 `shadowFilter:'hard'` 与 `'pcf'` 的 `DirectDiffuseIrradiance.mean` 完全一致（0.0867/0.0536/0.0502）。可能是 T01 正交光 + 1024 map 下阴影边缘无半影，也可能 `u.shadowPcf` 的外圈 tap 权重路径未真正生效。需在软阴影边缘场景验证。
- **S4（可疑）GBuffer 8-bit 深度量化 + DEPTH_SCALE 饱和**：`G0.a = clamp(-viewZ/DEPTH_SCALE,0,1)` 存 UNORM8（`:581`）；T01 `setDepthScale(20)` → 0.078 m/级，san_miguel `setDepthScale(far=286)` → 1.12 m/级，与 `shadowBias=0.0035`（`:316`，归一化后约 1 m）同量级，易产生自阴影 acne / peter-panning；超过 `DEPTH_SCALE` 的深度被 clamp 到 1，使 `viewPosition()` 重建位置错误。需高斜率表面 / 大场景验证。
- **S5（可疑）envSpecular 采样方向错误且 dielectric 近零**：`:1097-1103` envDiffuse 与 envSpecular 共用沿**表面法线**方向的 `envAvg`，镜面未用 `reflect(-V,N)`；envSpecular 对非金属被 `mix(0.04,1,metallic)*(1-0.7*roughness)≈0.018` 压到 ~0.005，几乎无贡献。presentation 下 `ClearOpaqueHDR` 0.163→0.354 的增量几乎全部来自 envDiffuse。代码注释承认是 "first-order approximation"，但 IBL specular 实质未实现。
- **S6（可疑）GI 与 IBL 未耦合**：presentation（IBL 全开）与 strict 下 `DirectionalRadiance / IndirectDiffuseIrradiance / GIHistory` 完全相同（0.07587/0.05073/0.0482），因为 `SourceRadiance` 只含 `direct+emission`（`:972-978`）；环境光照射表面后的反弹未进入 GI 传输，物理上不完整。
- **S7（低）死资源 / 死配置对齐问题**：`shadowTarget.depthTexture`（`:249-250`）从未被采样（P05 只取 color attachment `.r`，`:801-814`）；`config.fog.depthSlices=48` 与硬编码 `FROXEL_SLICES=24`（`:145`）不一致；`transport` 的 `multiBounce/historyMaxFrames/deepLayer/guardBandPixels`、`reflection.historyMaxFrames` 等均未与 shader 对齐。

---

## 三、复核要点（未发现问题的项，供交叉参考）

- 阴影开关有效：`shadowMaps=false` → `DirectDiffuseIrradiance.mean` 0.0867 → 0.1743（约翻倍），证明 PCF 链路整体接通。
- GI 开关有效：`transport.backend='none'` → `DirectionalRadiance/IndirectDiffuseIrradiance` 归零，`FoggedHDR` 0.1912→0.1321。
- SSR 开关有效：`reflection.enabled=false` → `IndirectSpecularRadiance.rgb` 0.0007→0（但 alpha 不变，见 A3）。
- envDiffuse 有效：strict→presentation `ClearOpaqueHDR.mean` 0.1631→0.3539。
- 相机 reprojection 有效：`scripted` 运动相机 `VelocityBuffer` 非零且无 NaN/Inf（A4 指的是**物体** motion 缺失，不是相机）。
- 所有 21 个回读信号 `nanCount=infCount=0`；fog 透射率 alpha 在 (0.74, 0.97) 区间有效（与既有 `render-verification.json` 一致）。
- debug 视图确实按 `debugSignal` rebind 到不同纹理（各视图平均色不同），不是"全部重复 FinalHDR"；问题在 A6 的显示变换。

---

## 四、补充验证（team-lead 追加线索复核）

复核脚本：`tools/p2/_review-shader-g3.mjs`（patch `Renderer.prototype.readRenderTargetPixelsAsync` 的 `textureIndex` 直读 MRT 各附件）、`tools/p2/_review-shader-vel-raw.mjs`（回读原始 f16 像素直方图）。均在浏览器运行时注入，**未修改 src/**。

### B1 G3 编码 / VelocityBuffer / P15 reprojection 的结论

- **G3 确实被写入**：直读 GBuffer attachment 3（960×540，518400 像素）= `mean [0, 0, 0.012, 1]`、`R/G` 全 0、`A` 恒 1、`B` 带 flags。`createGBufferMaterial` 的 `g3: vec4(motion, flags, 1)`（`:586`）生效，默认 `motion=(0,0)`。对照：attachment 0 = albedo+depth（`R/G` 范围 [0,1]，507824 非零像素），证明 patch 的 attachment 索引正确、不是串台。
- **`-0.02` 推测不成立（数学对、实测错）**：按 P03 `G3.rg*2-1)*0.02`（`:906`）数学上应为 `(-0.02,-0.02)`，但原始像素回读显示：静止场景 `VelocityBuffer` 518400 像素 **nonZero=0、negative=0、R/G 范围均 [0,0]**（全 `vec4(0,0,0,1)`）；`scripted` 运动相机下 241614 个非零像素**全部 ≥ 0**（negative=0，R∈[0,0.0356]、G∈[0,0.127]）。**不存在 -0.02 恒定偏移**，objectMotion 项在最终 shader 输出里恒为 0。成因需 WGSL 级确认（疑似 `gbufferSample(3)` 在该 fullscreen material 的采样绑定/常量折叠与回读附件不一致），但不影响下述两个结论。
- **VelocityBuffer 被真正写入，不是死 target**：静止全 0 是物理正确（相机静止 + 无物体运动）；运动相机下 47% 像素非零、最大 0.127 UV、`nan=inf=0`。
- **P15 reprojection**：静止时 `historyUV = clamp(uv - 0, 0, 1) = uv`，reprojection 与 `mix(fogged, clamped, 0.35)` 均为 no-op（`post.taa=false` 消融 `FinalHDR` 完全不变）；动态相机 velocity≠0 → `historyUV≠uv`，reprojection 生效。结合 A2（jitter/frame 死开关、每帧 GI/SSR 采样相同），时域链路整体仍无多帧增益。
- **`u.objectMotion` 是死开关（确认）**：`uniforms.objectMotion`（`:325`）定义后从未赋值、从未被任何 shader 引用；P03 的 `objectMotion` 是局部变量（取自 G3.rg），与该 uniform 无关。全文件 `u.\w+` 引用中无它。

> 与 A4 的关系：A4「per-object motion / animations 未接线」结论不变且被进一步坐实（G3.motion 写入为 0、replay `animations` 与 `room.animated` 均无消费点）；但**"静止表面有 -0.02 错误 UV 偏移"这一具体机理被实测否定**，不应写入缺陷清单。

### B2 glTF PBR 通道丢失的影响（独立核对，修正了部分预期）

代码事实：`createGBufferMaterial`（`:573-590`）有 `options.map` 时 `base = texture(map)` **完全忽略 `options.baseColor`**；`roughness/metallic/emissive` 全为常数 uniform，未采样任何贴图；没有 `normalMap`（G1 只存 `encodeNormal(normalView)` 纯几何法线，`:584`）；未设置 `material.side`（默认 FrontSide）。`createRuntime.ts:326-344` 只传 `baseColor/map/roughness/metallic/emissive/alphaTest`，未传 `normalMap/roughnessMap/metalnessMap/emissiveMap/side`；`createTransparentMaterial` 同样忽略 baseColor（有 map 时）、固定 DoubleSide。

独立统计 `assets/cooked/san-miguel/web/scene.gltf`（281 materials）：

| 通道 | glTF 中数量 | 是否被消费 | 对当前场景的实际影响 |
|---|---|---|---|
| baseColorTexture | 265 | 是（`texture(map)`） | 贴图生效 |
| normalTexture | 55 | **否** | **真实丢失，影响最大**：所有凹凸/法线细节消失，P05a/P05b/P07a/P08/P10 全用几何法线，光照平坦 |
| metallicRoughnessTexture | 2 | **否** | 真实丢失：这 2 个材质的 roughness/metallic 退化为常数，高光/金属度无空间变化 |
| emissiveTexture | 0 | — | 无影响（glTF 里不存在） |
| occlusionTexture | 0 | — | 无影响 |
| 非白 baseColorFactor | 16 | — | **修正：这 16 个材质全部没有 baseColorTexture**，走 `color(baseColor)` 无 map 分支，factor **未被丢弃** |
| nonWhite factor 且有贴图 | **0** | — | **265 个有贴图材质的 factor 全为 (1,1,1,1)** → `忽略 baseColor` 在当前 San Miguel 场景**无数值影响**（乘白因子等价） |
| doubleSided | 1 | 否 | 影响极小（1 个材质） |

**结论**：`忽略 baseColor` 是**代码级潜在缺陷**（未来若有"非白 factor + 贴图"材质会着色错误），但**在当前 San Miguel 场景不构成视觉错误**，不应据此夸大；真正有实测影响的是 **normalMap(55) 与 metallicRoughnessTexture(2) 未接入**。修法优先级：① `normalView` 接 normalMap（需构造 TBN，GBuffer 目前只存 view 法线，工作量最大）；② roughness/metallic 从 metallicRoughnessTexture 采样到 G1.a/G2.a；③ `base = texture(map).rgb * baseColor`；④ `material.side = source.side`。这些改动只在 GBuffer 材质输入层，**不改变 P00–P18 的 pass 结构**，因此不影响本报告 A1–A6 的结论。

---

## 五、交叉核对：DirectionalRadiance / IndirectDiffuseIrradiance 是否 RT 复用（纠正队友定级）

`ab-matrix` 观察到 `DirectionalRadiance` 与 `IndirectDiffuseIrradiance` 逐像素几乎恒等，怀疑「producer 写同一内容 / 复用同一 RT（高严重度 wrong-signal）」。源码与瞬态实验**否定**该定级。

- **源码事实**：`ThreeBundle.ts:243` `for (const signal of HDR_SIGNALS) signals.set(signal, stableTarget(width, height, true));` —— 每个 HDR 信号独立 `RenderTarget`；`writePass`（`:688-698`）用 `bundle.signals.get(signal).write` 分别设 target。P07a 写 `DirectionalRadiance`（`gi.add(miss)`，`:1013`），P07b 写 `IndirectDiffuseIrradiance`（`mix(noisy, previous, historyWeight)`，`:1023`），表达式不同、目标不同。
- **瞬态实验**（`tools/p2/_review-shader-gi-transient.mjs`，`setPaused(true)`+`stepFrame()` 单帧推进，阶跃 `transport.scale` 0.5→1.0）：

| 阶段 | DirectionalRadiance.mean(R) | IndirectDiffuseIrradiance.mean(R) | L1(DR,IDI) |
|---|---|---|---|
| 稳态 | 0.07115 | 0.07115 | 0 |
| scale=1.0 第 0 帧 | **0.14231**（立即翻倍） | 0.09958（滞后） | **0.097** |
| 第 1 帧 | 0.14231 | 0.11663 | 0.05829 |
| 第 2 帧 | 0.14231 | 0.12687 | 0.03505 |
| 第 4 帧 | 0.14231 | 0.13669 | 0.01276 |
| 第 7 帧 | 0.14231 | 0.14101 | 0.00293 |

- **判定**：阶跃瞬间两信号明显分歧、IDI 以约 0.6/帧比率指数收敛到 DR —— 这正是 `historyWeight = clamp(giStrength*0.35, 0, 0.6)`（`:1022`）的 temporal mix 行为，`GIHistory` 始终等于 IDI（P18 复制）。**两个 RT 独立、内容不同，P07b 代码真实生效**；稳态数值相等只是**恒定输入下收敛到不动点**，属于 A2「无多帧信息增益」的症状，**不是 wrong-signal / RT 复用**。
- 旁证：`transport.backend='none'` 时 `giStrength=0` → `historyWeight=0` → IDI 与 DR 同帧一起归零（无滞后），再次印证 P07b 公式按 `giStrength` 门控、并非恒等或死代码。
- **对 A2 表述的精化**：A2 中「P07b mix 退化为恒等」应理解为「稳态收敛为恒等」，而非「shader 失效」；真正缺陷仍是 jitter/frame 死开关导致每帧输入相同，时域链路无增益。

### 与队友结论的其他交叉核对
- `runtime-audit` 用 `captureImage` 逐像素复测 `post.taa` on/off（静态与 scripted 运动均 `meanAbsDelta=0`）与 A2 一致；其补充「FSSS 极亮像素有 ~0.07–0.08 差异」与 A1「mean 近似 no-op」不冲突（A1 证据本就是 mean 不变，未否认极亮像素微变）。
- `shadowFilter='pcss'` 与 `'hard'` 逐像素相同、`hard` vs `pcf` 仅 0.98% 像素差异：与本报告 S3 一致，根因 `P00:836` 只判 `=== 'pcf'`，`'pcss'` 落到 `u.shadowPcf=0`，与 `'hard'` 同路径。
- `reflection.fallback` 被接到 `envSpecularOn`（P10 的 IBL 镜面门控）而非 SSR 回退、`'environment'` 与 `'probe'` 输出一致：与 A3/S5 同一区域，P10 的 `envSpecular` 本质是 IBL 镜面项，SSR 的 `confidence` 从未参与混合。
- `RenderGraph.compile()` 对 21 个 pass 不过滤（`disabled=[]`）：与本报告消融脚本的前提一致（改 config 不改变 pass 集合，只改 uniform），消融结论有效。
- **P00 实际消费的 config 字段**（供配置侧报告对齐）：`post.taa`、`inputMode`、`transport.backend/scale`、`reflection.enabled/scale/fallback`、`fsss.enabled/strength`、`fog.mode/maxDistanceMeters`、`lighting.shadowMaps/shadowFilter/environmentDiffuse/environmentSpecular`、`history.exposureScale/jitterUV`、`replayFrame.lights/environment`。**未被任何 shader 消费**：`lighting.contactShadows/aoBackend`、`transport.missPolicy/multiBounce/historyMaxFrames/deepLayer/guardBandPixels`、`reflection.source/historyMaxFrames`、`fog.tilePixels/depthSlices/historyMaxFrames/transmittance/scatterOpticalDepth`、`fsss.variant/scale/mipLevels/spreadScreenFraction/opticalDepthPower/historyMaxFrames/transparentSources`、`post.bloom/motionBlur/depthOfField/autoExposure/outputTransformCount/exposureEV(部分)`、`coordinates.*`、`resolution.*`、`benchmark.*`。

---

## 六、追加验证：R-17（replay VelocityBuffer 恒零）、debug rebind、AA A/B

> **前提**：本节后半段测试期间 `shader-fix`（任务 #26）正在实时改写 `ThreeBundle.ts`（新增 `cameraMotionUV`、`debugOn`、G3 `[0,1]` 编码、PBR/FSSS 通道等）。因此 **HEAD 审查基线** 与 **当前工作树** 行为不同，下面分别标注；所有行号以 **HEAD** 为准。

复核脚本（只读注入，未改 `src/`）：`tools/p2/_review-shader-r17.mjs`（运行时 patch `Object3D.updateMatrixWorld` + `Matrix4.invert`，抓 `updateFrameMatrices()` 实际写入的 `prevRow*` 与相机位姿，并按 `viewPosition()` 重建预期 UV 位移）、`tools/p2/_review-shader-r17b.mjs`（逐帧读原始 f16 VelocityBuffer + GBuffer G0/G3 覆盖率 + `readSignalStats` 对照）、`tools/p2/_review-shader-r17c.mjs`（replay 下乘 `geometryMask` 的信号对照）。

### C1 R-17：已排除 reprojection 链路，定位到 P03 输出表达式

**已逐项排除（均有数值证据）**：

- `u.prevRow*` 在 replay 下**确实编码了运动**：`updateFrameMatrices()`（`:430-451`）每帧算 `prevVP = P·inv(previousCameraWorld)·cameraWorld`；实测 `L1(prevVP, P)≈0.0038`（scripted 1.86），中心像素按 `viewPosition()` 重建的预期 UV 位移在 `d=1/3/10 m` 分别为 `4.1e-4 / 1.0e-5 / 1.3e-4`。**不是「prevRow 与当前投影无差分」**。
- `camera.matrixWorld` 在 replay 下**逐帧更新**：`frameContext()`（`createRuntime.ts:470`）与 P00（`ThreeBundle.ts:431`）捕获的位置完全一致且逐帧推进（0.1112→0.11706；cut 后 -0.7893→-0.78261）。**不是矩阵未更新 / 相机被覆盖成常量 / uniform 上传时序**。
- `geometryMask` 在 replay 的 shader 里**非 0**：乘它的 `DirectDiffuseIrradiance.mean=0.0482`、`SourceRadiance.mean=0.0612`（`r17c`）。**不是 mask 全 0 把 velocity 乘没**。
- `objectMotion` 在中间态 P03（把它放 B/A 通道）里恒 `(0,0)`（mean/max 全 0）。

**定位**：恒零发生在 HEAD 的 P03 输出表达式 `vec4(cameraMotion.mul(valid).add(objectMotion).mul(geometryMask), 0, 1)`（`:911`）——在 replay 极慢运动（0.35 m / 299 帧 ≈ **1.17 mm/帧**）下该表达式折叠为 0，而 scripted 的 1 m 交替跳跃下正常。**精确的折叠子项（tiny `cameraMotion` 与 `objectMotion`/`geometryMask` 的相互作用，或 TSL 常量折叠 / f16 量化）因 shader-fix 在途编辑未能完全隔离**；但 reprojection 链路（prevRow / matrixWorld / frameContext / geometryMask / valid）已被逐项排除。

> **关于 f16 精度 flush（对齐 `runtime-audit` §8.2 的措辞讨论）**：raw f16 `nonZero=0` 本身只证明 RT 存 0，单凭它确实无法排除「shader 算出 ~1e-5 但写入 f16 时被 flush 成 0」。但中间态（**同设备、同一 `VelocityBuffer` HalfFloat RT、同一 `viewPosition`/`prevVP` 重建链路**，仅 P03 输出表达式不同）实测 raw f16 `nonZero≈470k~507k`、`maxAbs=2.5e-4` —— 该量级在该设备上**能正常写入 f16 RT**，故设备级 flush 不成立。因此 HEAD 恒零仍归因于 P03 输出表达式内部折叠，而非 f16 精度；但表达式内部具体子项未隔离，维持「已定位 + 待落地复验」定性，落地复验时按 `runtime-audit` 建议加大相机位移或用原始 f16 再判一次。本报告不把「非 f16 flush」写成已证实的强断言。

**对照实验（同一脚本、同一设备，HEAD 原测 vs 当前工作树）**：

| 指标 | HEAD（原测） | 当前工作树 |
|---|---|---|
| raw f16 `nonZero`（/518400） | 0 | 470914 ~ 507264 |
| raw f16 `maxAbs` | 0 | 2.5e-4 ~ 2.7e-4 |
| `readSignalStats` mean | `[0,0,0,1]` | `[6e-5, 3e-5, 0, 0]` |
| `readSignalStats` max | `[0,0,0,1]` | `[2.1e-4, 2.7e-4, 0, 0]` |
| 120 帧 sweep `nonzeroFrames` | 0/120 | **120/120** |

即：当前在途修复已使 replay VelocityBuffer 不再为零；R-17 的「严格全零」在当前树已不复现，建议 `runtime-audit` 把 R-17 从「机理未定」改记为「已定位到 P03 输出表达式 / 慢速运动折叠」并在 shader-fix 落地后复验。

**度量陷阱（对任务 #30 断言设计关键）**：`readSignalStats`（`:523`）用 `Math.round(x*1e5)/1e5`，步长 1e-5 —— replay 的正确 velocity ~1e-4–3e-4 UV、mean≈6e-5 **会如实显示**，只有 <5e-6 才归零。（采纳 `runtime-audit` 的校正：陷阱**不是** round 把小信号抹成 0。）真正的陷阱是**粗阈值**：`mean===0` / `max===0` / `>0.001` 会把正确的小信号误判为「无」。且 T01 replay 只有 frame 300 一次 1.15 m 的 cut，cut 前后仍是 ~1 mm/帧慢速插值（`sampleReplay` 的 `cutAtOrBefore` 使 frame 299 冻结、frame 300 才跳）。**「三模式 VelocityBuffer」断言必须用 >1e-5 量级阈值（或原始 f16），不能用 `mean===0` / `max===0` / `>0.001`。**

**给 shader-fix 的提醒**：当前 P03 注释把 R-17 归因为「slow motion 低于 f16/readback rounding floor」。但中间态实测 reprojection 项本身就有 2.5e-4（远高于 f16 亚正规步进 6e-8），且中间态**去掉了 `geometryMask`**、把 `objectMotion` 从 RG 移到了 BA；建议落地前确认真正折叠项，避免只补一个 `cameraMotionUV` 常量项而没修掉原表达式的缺陷。另 `vec4(vec2, vec2, float)` 是 5 分量构造，需确认 TSL/WGSL 未静默截断。

### C2 P17 debug rebind：非 bug，是 HUD DOM overlay 伪影（ab-matrix 已独立复核）

`ab-matrix` 曾观察到 `setDebugSignal('VelocityBuffer')` 截图 mean=9.41/255、与 `SourceRadiance` 最接近，怀疑 P17 `fxaaNodes` / `TextureNode.value` rebind 未生效。用 `captureImage()` 原始画布复核：静止时 VelocityBuffer debug 视图纯黑（mean=0/stddev=0），与 GPU `[0,0,0,1]` 一致；`element.screenshot()` 的 9.41 来自左侧 HUD 面板被截入。裁剪渲染区后各 debug 视图明显不同，`:1239-1247` 的 rebind 正常。A6（debug 套 ACES+gamma / FXAA 未关）结论不变，但**不存在「debug 显示错纹理」这一 bug**。（`ab-matrix` 已在 `ab-reconcile.json` 撤销该条。）

### C3 AA A/B 独立像素差（供 claims-audit S1-1 定级）

脚本 `tools/p2/_review-shader-debug-aa.mjs`，截图 `reports/p2/captures/_review-shader-aa-*.png`（off / fxaa / msaa4 / msaa4+fxaa）。AA state 回显正确（`gbuffer.samples` 与 `u.fxaaOn`），输出逐像素平均绝对差：

| 对比 | 平均绝对像素差 |
|---|---|
| fxaa vs off | 0.112 |
| msaa4 vs off | 0.241 |
| msaa4+fxaa vs off | 0.337 |
| fxaa vs msaa4 | 0.224 |
| fxaa vs msaa4+fxaa | 0.264 |
| msaa4 vs msaa4+fxaa | 0.119 |

说明 `msaa4`（GBuffer 4x）与 `fxaa`（P17 5-tap）都是**真有效果**的，只是 A6 指出 debug 路径 FXAA 未关会污染数据纹理。注意这是**输出像素差**、不是 `gbuffer.samples` 的直接回读；若 S1-1 要「sampleCount 回读」级硬证据需另测，但「AA 完全只验 config 回显」的定性可据此解除/降级。

---

## 七、修复后复效复核（回应 claims-audit 的「修复有效性零证据」风险）

> **性质与边界**：`claims-audit` 发现 A1/A2/A3/A5 已被 `shader-fix` / `contract-wiring` 显式接线，但三个 `verify:*` 报告 `checkedAtUTC` 仍停留旧时间，磁盘上「修复是否真的消除 no-op」零证据。本节用**只读 GPU 回读**补一份独立快照，**不是** `verify:*` 的正式验收、不写共享报告、不覆盖任何验证产物；三个验证报告仍需由 `verification-hardening` / `team-lead` 重跑。测试时 #26/#27 仍 `in_progress`，故这是**某一时点的快照**，实现层继续变动会使其失效。

脚本（只读注入，均未改 `src/`）：`tools/p2/_review-shader-fixcheck.mjs`（A/B 消融 + 逐帧序列 + debug 截图亮度）、`tools/p2/_review-shader-r17d.mjs`（raw f16 VelocityBuffer + `Vector2.set()` 捕获 `u.cameraMotionUV` 实际赋值 + `setConfig` 改动对照）。

| 缺陷 | HEAD 症状 | 当前树 GPU 证据 | 判定 |
|---|---|---|---|
| **A2** jitter/frame 死开关 | 6 帧 `FinalHDR/History/IDI` 逐位完全相同 | 8 帧 `DirectionalRadiance.mean(R)` = 0.07124 / 0.07187 / 0.07126 / 0.07177 / 0.07132 / 0.07176 / 0.07088 / 0.07133，**逐帧变化**；`IDI` 同步变化，不再收敛到恒等 | **已生效**（`u.frame`/`u.jitter` 注入 P07a/AO/SSR/history 相位） |
| **A1** FSSS no-op | `FinalHDR` on/off 完全相同 | off `FinalHDR.mean` 0.1968/0.15792/0.16806 → on 0.19649/0.15741/0.16757；`FoggedHDR.max` 1.744→1.632（极亮区差 0.11） | **已生效但整体影响仍弱**（mean 仅 ~0.2% 级；断言宜用 max 或 raw，别用 mean 阈值） |
| **A3** SSR confidence 死通道 | `IndirectSpecularRadiance.alpha` 恒 0.16298、与开关无关 | off：ISR mean/alpha 全 0；on：alpha **0.27342**、rgb 0.0013，`ClearOpaqueHDR` 0.15572→0.15724 | **已生效**（alpha 随 `reflection.enabled` 归零，P10 按 `1-ssrConfidence` 混合） |
| **A5** AO/HiZ 伪实现 | `AOFilteredDepth≈GBuffer.a`、`HiZ≈AO` | `AOFilteredDepth.alpha.mean=0.9728`（真 AO 可见度）、`ConservativeHiZ.mean=0.18458` vs `AOFilteredDepth.mean=0.172`（不再相同）；源码已是 16-tap 邻域 AO + 3 级 4-tap max HiZ（`:1055-1110`） | **已生效** |
| **A6** debug ACES+gamma | 线性深度 0.1~0.3 显示成 ~103 亮灰 | `setDebugSignal('AOFilteredDepth')` 的 `captureImage()` 渲染区 `meanLum=43.86`、`max=77`（线性 0.3×255≈77，无 gamma 抬升） | **已生效**（`:864-877` 线性 passthrough + `debugOn` 关 FXAA/背景 + `debugShowAlpha`） |
| **R-17** replay velocity 全零 | raw f16 `nonZero=0`、120 帧 `0/120` | raw f16 `nonZero≈510957/518400`、`maxAbs=4.49e-4`、`mean=[1.7e-4,1e-5,0,1]`；8 个 `stepFrame` 全非零；捕获到 `cameraMotionUV` 每帧赋值 `[0.0011899, 0.0001982]`（≈1.19 mm，与 T01 的 0.35 m/299 帧吻合），scripted 为 `[0.9701425, -0.0234195]`（≈1 m 跳跃） | **已生效**（`u.cameraMotionUV` 真实上传并进入 P03） |

### 两条必须写清的修正 / 提醒

1. **`fixcheck` 里 R-17 读到 `[0,0,0,1]` 是测量时序伪影，不是修复失效**。该脚本在连续多次 `setConfig()` + `setDebugSignal()` 切换后立刻 `setInputMode('replay')` 并只等 900 ms，读到的是切换尚未稳定时的帧；`r17d` 用 raw f16 + 单帧 `stepFrame` + `cameraMotionUV` 赋值捕获三重印证，且在 `setConfig` 改动后复测仍非零（`nonZero=510554`、`maxAbs=4.53e-4`）。**请勿把「零」当作 R-17 修复失败的证据**；反之也请勿把本节快照当作正式验收。
2. **度量口径仍未变**：`readSignalStats`（`:523`）步长为 1e-5，1e-4 量级如实保留、仅 <5e-6 归零，陷阱在粗阈值而非 round。修复后 replay velocity mean 升到 `1.7e-4`（不再是 0），但 A1 的 mean 变化仍只有 ~3e-4 级、A6 的 debug 值依赖截图；逐特性回归断言仍需 `max` / raw f16 / 逐像素，不能用 mean 相等判 no-op。另观察到 `captureImage()` **连续第二次调用返回空 dataURL**（`a6.normal` = `no dataURL`），疑与 WebGPU canvas 未 `preserveDrawingBuffer` / rAF 交换时序有关，做逐像素断言的脚本应注意调用时序与重试。

### 结论

A1–A6 与 R-17 在当前工作树**均已在 GPU 上产生可测效果**，不再是 HEAD 意义上的 no-op / 死通道 —— 本节即为 `claims-audit` 所指「修复有效性零证据」补上的独立 GPU 快照。**但三个 `verify:*` 报告仍未重跑**，本快照不能替代正式验收；且 #26/#27 仍在途，最终提交前必须由 `verification-hardening` 重跑全量验证。我未运行任何 `verify:*`、未修改 `src/` / `package.json`、未 commit、未写共享报告。

### 附：新验收断言的一处确定性假阴性（验证层缺陷，非 shader 缺陷）

复核 `tools/p2/verify-render.mjs:351-374` 的 R-17 断言时发现一处会让全量验证**确定性失败**的问题（已发 `verification-hardening` / `claims-audit` / `team-lead`）：

- 断言含 `camMotion > 0`，用 `status().camera.position` 在 4 个连续 `stepFrame()` 样本间算差；但 `status()` 返回的是 `emit()` 时的缓存快照，渲染循环只在 `frameIndex % 10 === 0` 才 `emit()`（`createRuntime.ts` 当前约 `:735`，`status: () => status`），因此 `status().frameIndex` 与 `status().camera` **每 10 帧才变一次**。
- 实测（`tools/p2/_review-shader-statuslag.mjs`，replay + `setPaused(true)` + 16 次 `stepFrame`）：`status().frameIndex` 只有 `[11, 20]` 两值、`camera.position` 只有 `[0,1.6,4]` 与 `[0.022241,1.503177,3.190468]` 两值、按 4 样本窗口算 `camMotion = 0`；而同一时刻 GPU `VelocityBuffer.mean = [0.00046, 0.00001, 0, 1]` 真实非零。`velReplayMeanMax > 1e-5` 与 `velReplayPixelMax > 5e-5` 都能过（实测 mean 4.6e-4、max 4.5e-4 量级），**唯一卡死的是 `camMotion > 0`**；`while` 循环用于定位 309 窗口的 `probeFrame` 同样来自滞后的 `status().frameIndex`。
- 建议：删掉 `camMotion > 0`（velocity 非零已蕴含相机在动，`cameraMotionUV` 来自相机平移），或改用 raw f16 / 运行时抓取 `bundle.camera.position` / 让 rAF 自然跑过 emit 点；并把 `status()` 的 10 帧滞后写进 detail。
- 两个次要坑：`captureCanvas()`（`verify-runtime.mjs:105-110`）的 `Buffer.from(url.split(',')[1], 'base64')` 对空 dataURL 无防御，会抛异常终止整个脚本（AA 断言用的是 `shot()` element screenshot，不受影响）；断言 detail 里「expected ~6e-5」偏旧，加入 `cameraMotionUV` 后实测已升到 `1.7e-4~4.6e-4`，建议改成量级区间。

### 附 2：FSSS 断言 `fsssL1 > 0.002` 同样会确定性失败（验证层缺陷）

`claims-audit` 转达 `verify-render.mjs:237-246` 的 `fsssL1 > 0.002` 可能过高，我用 `tools/p2/_review-shader-fsssl1.mjs` **精确复刻该断言的配置**（`fsss {enabled:false, strength:0}` vs `{enabled:true, strength:1}`，读 `FoggedHDR`，`l1` 为 3 通道 mean 最大差）实测：

| 指标 | 实测 | 阈值 0.002 |
|---|---|---|
| `FoggedHDR.mean` 3 通道 max 差（断言用的 `fsssL1`） | **0.00057** | **不通过** |
| `FinalHDR.mean` 3 通道 max 差 | 0.00008 | 不通过 |
| `FoggedHDR.max` 3 通道 max 差 | **0.03906** | 通过（余量 ~20×） |
| 激进参数集（`strength .9/spread .06/mip 6/scale .6/od 1.5`）的 mean 差 | 0.00014 | 不通过 |
| 激进参数集的 `FoggedHDR.max` 差 | 0.13769 | 通过 |

即 FSSS **确实生效**（max 通道差 0.039~0.138），但效应集中在极亮像素，mean 仅 ~5e-4 级 —— 与第七节「A1 已生效但整体影响仍弱」一致。建议把判据从 `FoggedHDR.mean` 的 L1 改为 **`FoggedHDR.max` 的通道差**（或极亮 ROI 的逐像素 max-abs-diff），否则全量验证会第二条假阴性失败。已直接发 `verification-hardening` 与 `claims-audit`。

---

## 八、验收脚本落地后的只读 dry-run（当前工作树，仍未跑 `verify:*`）

`verification-hardening` 已把 S2-8（`camMotion>0`）、S2-9（FSSS mean 阈值）、空 dataURL 三处修正落进 `verify-render.mjs` / `verify-runtime.mjs`（我未改这两个文件）。为回答「正式重跑时这些 gate 会不会过」，我用 4 个**只读**脚本在当前工作树复刻 gate 计算：

- `tools/p2/_review-shader-gate-dryrun.mjs`（FSSS + R-17 gate + 强制 emit）
- `tools/p2/_review-shader-capture-retry.mjs`（空 dataURL / double-rAF）
- `tools/p2/_review-shader-pcf-determinism.mjs`（PCF 位恒等断言）
- `tools/p2/_review-shader-pcf-noise-source.mjs`（差异来源隔离）

### 8.1 两条已修 gate：实测通过

| Gate | 判据 | 当前树实测 | 结论 |
|---|---|---|---|
| R-17（`verify-render.mjs:394-396`） | `live<0.01 && scripted>0.001 && allReplay && mean>1e-5 && pixelMax>5e-5` | live `[0,0]`；scripted `[0.13115, 0.00946]`；replay `meanMax=0.00033`、`pixelMax=0.00364`、`allReplay=true`、frames `[359,360,361,362]` | **通过**，余量 33× / 73× |
| FSSS（`verify-render.mjs:250-251`） | `fsssMaxDelta > 0.02` | `0.04102`（重复一轮 `0.05079`）；`offMax=[1.73242,1.75098,1.77637]` → `onMax=[1.69531,1.71289,1.73535]` | **通过**，余量 ~2.1–2.5×；三通道一致下降 ~0.037–0.041，是系统性位移而非单像素噪声 |

同一轮仍测得 `fsssMeanL1 = 0.00039 ≤ 0.002`，即**旧 mean gate 在当前树依然会失败**，S2-9 成立；`camMotion`（record-only）在强制 emit 下为 `0.0017`，但保持「仅记录、不作 gate」是对的。

### 8.2 强制 emit 假设已验证

`replayStep` 依赖 `setPaused(true) → emit() → snapshot()` 刷新 `frameIndex`。静态确认 `snapshot()` 读 live `frameIndex`（`createRuntime.ts:192`、`:220-224`）；实测 8 次 `stepFrame()`：

- 不强制 emit（pause 一次后连点 8 步）：`status().frameIndex` 只有 **2** 个不同值 `[216, 220]` —— S2-8 的 10 帧滞后机制在当前树仍存在。
- 每步 `setPaused(true)` 强制 emit：**8** 个不同值 `[225…232]` —— 修正有效。

### 8.3 空 dataURL 修正：防御合理，但本次未复现

`capture-retry` 共 10 次捕获（含无等待连拍、double-rAF、6 次重试循环）**全部返回合法 PNG**（base64 长 446116–450084），未复现空 dataURL。因此：

- 新增的「前缀 + 长度 >100 校验 + 5 次重试 + 双 rAF」是合理的**防御性**加固，不伤害确定性，应保留；
- 但空 dataURL 是 WebGPU canvas / rAF 交换时序竞争，**非确定性**，请勿在报告里写成「已稳定复现的缺陷」；
- 顺带观察到连续两次捕获 base64 长度不同（450084 → 446260），已引出 8.4 的发现。

### 8.4 【新发现】A2 修复使 `pcfRepeat` 位恒等断言失效 —— 第三条确定性假阴性

`verify-runtime.mjs:363-365` 与 `:368-370` 要求同配置 `hard` 两次捕获 **逐像素位恒等**（`pcfRepeat.meanAbsDelta === 0 && maxAbsDiff === 0`）。当前树实测：

| 捕获方式 | `repeat.meanAbsDelta` | `changedFraction` | `maxAbsDiff` | 位恒等 |
|---|---|---|---|---|
| 双 rAF（**已落地版** `captureCanvas`） | 1.776 | 0.05306 | 166 | **否** |
| 无双 rAF（改动前基线） | 1.823 | 0.05597 | 155 | **否** |
| `setPaused(true)` 冻结帧 | **0** | **0** | **0** | **是** |

两条基线都失败，说明**与 `captureCanvas` 的 double-rAF 改动无关**；冻结帧即恢复位恒等，说明不是截图噪声、HUD 叠加或 `captureImage` 时序。

**机理隔离**（`_review-shader-pcf-noise-source.mjs`）：4 次采样 `frameIndex` 为 130/190/250/310，`inputMode=live`、`camera` 恒为 `[0,1.6,4]` 不动 —— 差异不是相机运动，而是随 `frameIndex` 推进的**每帧时域状态**。根因正是我最初报的 A2（死 jitter/frame 开关）被 `shader-fix` 真正接线后带来的必然结果：

- `ThreeBundle.ts:927-928`：`u.frame.value = ctx.frameIndex`、`u.jitter` 每帧上传；
- `:1165-1178`：AO golden-angle tap 相位每帧旋转 + 子像素 jitter 偏移；
- `:1211`：`historyUV` 加 jitter；`:1241`：SSR march 相位随帧变；`:1455`：P15 reprojection `historyUV` 加 jitter。

即**「同配置不同帧输出位恒等」在当前实现下已不是有效不变量**。`verify:*` 一旦重跑，这两条断言会确定性失败 —— 这是第三条验证层假阴性，但性质与 S2-8/S2-9 不同：那两条是「断言度量口径选错」，本条是「实现层修复改变了被测不变量」，需 `verification-hardening` 在重跑前处理。

**附带风险**：`pcfEdge` 的 `changedFraction>0.003 && maxAbsDiff>40` 目前也通过，但实测 edge（`1.759 / 0.05652 / 140`）与 repeat（`1.776 / 0.05306 / 166`）量级相当 —— 该 gate 现在主要由时域噪声满足，**形式上通过、意图上已不能隔离 PCF 核**。

**建议修法**（不要用放宽阈值到恒真的办法）：
1. 同配置 A/B 改由 `setPaused(true) + stepFrame()` 驱动到确定帧相位（或直接冻结帧后取两次重复），注意 paused 下 `setConfig` 不会自行重渲染，每次改配置后需显式 `stepFrame()`；
2. 或把断言改成「hard↔pcf 的 edge 显著大于同配置 repeat 的时域噪声底」，并在 detail 注明 A2 现在有真实逐帧抖动；
3. 无论哪种，`pcfEdge` 应改用能超过噪声底的度量（当前 edge≈repeat，单纯 `changedFraction>0.003` 无法区分）。

### 8.5 边界

- 以上全为**只读 dry-run**：复刻 gate 计算，但不等价于运行完整 `verify:*`（脚本前半段的 A/B 序列、baseline 状态可能与此处不同）。
- 我未运行任何 `verify:*`、未修改 `src/` / `package.json` / 共享报告、未 `git commit`；dev server 是为本次只读回读在本地临时启动的。
- **`claims-audit` 的核心风险不变**：三个 `verify:*` 报告仍未重跑、正式验收产物仍未刷新；8.1 的「通过」只是 gate 级预检，不能替代正式验收。
- 本节与 §7 的 GPU 快照互不冲突：§7 证明 A1–A6 / R-17 已生效，§8 证明验收脚本的三处修正方向正确、并暴露出 A2 修复带来的一条新断言失效。
