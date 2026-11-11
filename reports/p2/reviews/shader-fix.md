# shader-fix — GPU shader 层缺陷修复报告

> 作者：shader-fix（teammate） | 文件所有权：仅 `src/render/three/ThreeBundle.ts`
> 状态：**ThreeBundle.ts 已冻结**（收尾后不再修改） | 未 `git commit`
> 验证口径：自有探针 `tools/p2/_fx-*.mjs` + `window.__P2_RUNTIME.readSignalStats()`，`P2_PORT=5189` dev server，Chrome WebGPU `--enable-unsafe-webgpu --no-sandbox`。
> **未运行** `pnpm verify:render` / `verify:runtime` / `verify:p1`（避免覆盖共享 `reports/p2/*.json`、避免与验收加固分支抢 Vite dev server）。

---

## 0. 结论摘要与遵守的约束

- `pnpm typecheck`（`tsc --noEmit`）：**0 错**，Exit 0。
- `pnpm test`（`vitest run`）：**55 passed / 55**，5 个 test file 全过，Exit 0。
- 主 runtime 探针 `_fx-probe.mjs`：`pageErrors=[]`、`consoleErrors=[]`；18 个信号 `nanCount=0`、`infCount=0`，无 GPU validation error。
- 只改 `src/render/three/ThreeBundle.ts`；`passSpecs.ts`（21-pass 图）、`createRuntime.ts`、`contracts`、`tools`（共享）、`reports`（共享）、`package.json` 均未改。
- three r187 坑全部保留：`makeFullscreenMaterial()` 的 `NoBlending`；P02 `clearAlpha=0` + `geometryMask=clamp(sceneDepth.mul(100000),0,1)` 天空哨兵；TSL `Loop` 内 `toVar()` 累加改用 JS build-time 显式展开；一元负号用 `.mul(-1)`；`readSignalStats()` 返回结构与信号名不变。
- 对账结论遵守：**未改 present 层 `fxaaNodes` rebind 逻辑**（team-lead 确认是时序假象、rebind 正常）；**未动 `shadowVisibility()` 的 PCF 内核**（ab-matrix 确认 PCF 生效）；PCSS 未实现（按约束，由 contract-wiring 在契约层拒绝）；第 9 项不涉及 shadow。

### 修复项与验收别名对照

| 原任务项 | 验收别名 | 缺陷 | 主要 pass（`ThreeBundle.ts` 行号） |
|---|---|---|---|
| ① | A2 / wrong-signal | 时域链路断（`u.frame`/`u.jitter` 死开关） | P00_Update:925，P07a_Transport:1159，P07b_DiffuseResolve:1203，P08_Specular:1233，P15_TemporalOutput:1448 |
| ② | A3 | SSR confidence 死通道 + 能量重复 | P08_Specular:1233，P10_OpaqueCompose:1267，P00_Update:965-968 |
| ③ | A1 | FSSS-A 实质 no-op（死配置参数） | P12_FogCompose:1394，P00_Update:936-941 |
| ④ | A5 | AO / HiZ 伪实现 | P04a_AODepth:1059，P04b_HiZ:1091，P06_Source:1148 |
| ⑤ | A6 | debug view 数据失真（ACES/gamma） | present material:855-878，P17_Present:1477，P00_Update:971-973 |
| ⑥ | B2 / PBR | glTF PBR 通道丢失 | createGBufferMaterial:636，createTransparentMaterial:683 |
| ⑦ | A4 | G3 motion 编解码 / per-object motion / flags | createGBufferMaterial:652-663，P03_Velocity:1030-1041，`MOTION_UV_RANGE`:620 |
| ⑧ | R-17 ≡ S1-7 | replay 下 VelocityBuffer 恒零 | updateFrameMatrices:449-485，P03_Velocity:1042-1052，P00_Update:985 |
| ⑨ | S1 | exposure 双乘 | P00_Update:977-983 |

---

## 1. 逐项 修前 → 修后 GPU 数值对照

> 修前基线来自 `shader-audit.md` / `runtime-audit.md` / ab-matrix（只读）与 `_fx-replayvel-before.json`；修后数字来自 `_fx-probe-after.json`、`_fx-replayvel-after.json`、`_fx-fsss.mjs`（隔离探针控制台输出，未单独存档）。

### ① 时域链路断（A2）

- **机理**：P00 每帧写 `u.frame`/`u.jitter`，但 P07a 的 8 个 golden-angle tap、P08 的 march 全是编译期常量 → DR 逐帧恒定 → P07b `mix(noisy, previous, historyWeight)` 退化为恒等。
- **修复**：P07a `phase = u.frame*2.399963 + u.jitter.x*1.3 + u.jitter.y*0.7` 旋转整组 tap 并加子像素偏移；P08 `stepPhase = fract(u.frame*0.6180339 + ...)` 抖动 march 步进；P07b / P15 的历史采样 UV 加 `u.jitter*texel`。
- **修前**：6 帧 `FinalHDR` 逐位相同；`DirectionalRadiance ≡ IndirectDiffuseIrradiance ≡ GIHistory`（mean 0.07587 / 0.05073 / 0.0482 全等），ab-matrix 判为高严重度 wrong-signal。
- **修后**（`_fx-probe-after.json` §temporal / §step）：
  - 6 帧 `DirectionalRadiance.mean[0]` = 0.07084 / 0.07079 / 0.07204 / 0.07096 / 0.07128 / 0.07014（spread ≈ 0.0019，**不再逐位相同**）；IDI 与 DR 不再恒等。
  - `transport.scale` 阶跃（0.5→1.0）：稳态 L1 `0.00046` → f0 `0.0997` → f1 `0.05799` → f2 `0.03619` → f3 `0.02353` → f4 `0.01172` → f5 `0.00772`。**DR 立即变、IDI 滞后收敛**，history 反馈真实生效。

### ② SSR confidence 死通道 + 能量重复（A3）

- **修复**：P08 alpha `ssrConfidence = clamp(confidence * u.ssrStrength,0,1) * geometryMask`（随开关归零）；P10 读 `.a`，`specular = ssrRadiance + (envSpecular+fallbackRadiance)*(1-ssrConfidence)`（命中区不重复加能量）；`reflection.fallback` 通过 `u.reflectionFallback` 控制 miss 区（environment/probe/none），且 `u.envSpecularOn` 不再被 fallback 误门控（R-03）。
- **修前**：`reflection.enabled=false` 时 `IndirectSpecularRadiance.alpha` 仍恒 `0.16298`；P10 无条件 `add(indirectSpecular).add(envSpecular)` 双计能量。
- **修后**（`_fx-probe-after.json` §ssr）：
  - SSR on：ISR `mean.a=0.18412`、`max.a=0.9043`、`zeroAlphaFraction=0.20104`；SSR off：`mean=[0,0,0,0]`、`max=[0,0,0,0]`、`zeroAlphaFraction=1` → **随 ssrStrength 归零**。
  - fallback `environment` `ClearOpaqueHDR.mean=[0.16346,0.10615,0.09915,1]` / `probe` `[0.19376,0.12569,0.11746,1]` / `none` `[0.15616,0.09968,0.09273,1]`；`envVsProbeL1=0.06815` → **fallback 真实控制未命中区**。

### ③ FSSS-A no-op（A1）

- **修复**：P00 新增 `u.fsssSpread/fsssScale/fsssMipLevels/fsssOpticalDepthPower`（读 `config.fsss.spreadScreenFraction/scale/mipLevels/opticalDepthPower`）；P12 `radius = fsssSpread * tau^opticalDepthPower * (0.5+fsssScale)`，5 尺度（stride 1/2/4/8/16）×4 tap 加权扩散；`strength` 仅作 blend weight，与 `spread` 解耦；`tau==0`（T=1 纯吸收/天空）⇒ `radius=0` ⇒ 每个 tap 等于中心像素 ⇒ `diffuse==fogged`，**「T=1 不模糊」不变量精确保持**。
- **修前**：`spread = tau*0.012*fsssStrength ≈ 0.0009 UV`（约 1.3px），5 tap 几乎等于当前像素，`FinalHDR` 消融不变；`spreadScreenFraction/mipLevels/scale/opticalDepthPower/variant` 全是死参数。
- **修后**（`_fx-probe-after.json` §fsss）：逐像素 A/B `meanAbsDiff=1.19`、`changedFraction=0.0507`（明显大于当前弱效果 0.37）；strength 单调 `0→0.41 / 0.2→0.61 / 0.5→0.74 / 0.9→1.11`。
  - 隔离探针 `_fx-fsss.mjs`（关闭 post.taa / transport.backend='none' / reflection.enabled=false，消除随机噪声）：`noiseFloor.meanAbsDiff=0.15`、`ab=1.08`、strength `0→0.23 / 0.2→0.26 / 0.5→0.62 / 0.9→1.00 / 1→1.12`、`T=1 invariant=0.15`（与 noiseFloor 相同，证明 `fog.mode=off` 时不产生额外模糊）。
- **弱效果与度量口径说明见 §5.2**（重要，涉及验收断言）。

### ④ AO / HiZ 伪实现（A5）

> **通道约定（写死，勿再改语义）**：
> - `AOFilteredDepth`：`.rgb = 16-tap 邻域滤波后的归一化 view depth`（保持 P06 / P07a / P08 / P12 读 `.r` 的深度语义）；`.a = 真 AO visibility`。
> - `ConservativeHiZ`：`.rgb = 3 级（stride 1/2/4）max reduce 层级 depth`；`.a = 1`。AO 遮蔽**不**写入 HiZ。
> - 未采用「把 `.r` 换成 AO 值」或「AO 写 `.g`」的方案：那会让 GI 采样半径、SSR 步进、雾积分拿到遮蔽值当深度，比原缺陷严重。

- **修复**：P04a 2 环×8 方向 16 tap 深度差 → `.a` AO，`filtered = mix(center, depthSum/w, 0.4)` → `.rgb`；P04b 3 级不同 stride 层级 `max` reduce（build-time unroll）；P06 改消费 `sample('AOFilteredDepth').a`（`occlusion = pow(ao,1.5)`），删掉 `occlusion = clamp(1 - aoDepth*0.15,0,1)` 的「绝对深度当 AO」错误逻辑。
- **修前**：P04a 只把 G0.a 原样点到 quarter-res（`AOFilteredDepth.mean=0.18214 ≈ GBuffer.a.mean=0.18228`）；P04b 单级 4-tap max，min/max 与 AO 完全相同；P06 把绝对线性深度当 AO。
- **修后**（`_fx-probe-after.json` §aoHiz / §baseline）：
  - `AOFilteredDepth.mean=[0.172,0.172,0.172,0.9728]`、`min.a=0.44314`、`max.a=1`（真 AO 有空间变化，`.r` 仍是深度量级）。
  - `ConservativeHiZ.mean=[0.18458,0.18458,0.18458,1]`、`max=0.30588`（与 AO 分布不同）；`meanL1 = 0.06494`。
  - debug `AOFilteredDepth` 平均 `[43.86,43.86,43.86]`（线性），对比修前 audit 的 ACES+gamma 亮灰 `[102.56,104.13,106.44]`。
  - 两个信号保持不同 aliasGroup、不同数值分布；未改 `passSpecs.ts`。

### ⑤ debug view 数据失真（A6）

- **修复**：`debugLinear = clamp(debugCenter.rgb * debugGain, 0, 1)` 线性 passthrough（基于 `fxaaNodes[0]` 原始 vec4，不套 `acesGamma`）；`fxaaGate = u.fxaaOn * (1-u.debugOn)` 强制 FXAA 关；`showBackground=0`；`u.debugShowAlpha` 把 4 个 alpha 信号（FogPrefix / IndirectSpecularRadiance / FoggedHDR / TransparentAccum）可视化为灰度；最终 `vec4(mix(normalOutput, debugOutput, u.debugOn), 1)`。
- **修前**：`taps = fxaaNodes.map(node => acesGamma(node.rgb * debugGain))` 把深度/velocity/transmittance 套 ACES+gamma，0.18 线性深度被抬到亮灰 ~0.4。
- **修后**（`_fx-probe-after.json` §debug）：`AOFilteredDepth [43.86,43.86,43.86]`、`ConservativeHiZ [47.07,47.07,47.07]`、`FogPrefix` alpha 视图 `[234.68,234.68,234.68]`、`VelocityBuffer [0,0,0]`、`FinalHDR` 线性 `[48.77,38.95,41.46]`、normal present `[102.46,90.31,95.94]`。数据纹理不再被 ACES 抬升。
- **未改** `fxaaNodes` rebind 逻辑（按 team-lead 对账结论，rebind 正常，纯数据模式只处理线性/关 FXAA/alpha 可视化）。

### ⑥ glTF PBR 通道丢失（B2 / PBR）

- **修复**：`createGBufferMaterial()` / `createTransparentMaterial()` 支持固定命名 options：`normalMap`（`normalMap(texture(...).xyz)` 扰动 view normal → G1.rgb）、`metallicRoughnessMap`（glTF 约定 G=roughness → G1.a、B=metallic → G2.a）、`emissiveMap`（G2.rgb）、`baseColorFactor`（`factorRGBA` 解析 `[r,g,b,a]`，与 `texture(map)` 相乘）、`side`（`material.side`）；挂 `material.userData.motionUniform`。保留原有 `map/baseColor/roughness/metallic|metalness/emissive/alphaTest`。
- **修前**：loader 只传 baseColor/map/roughness/metallic/emissive/alphaTest，normalMap / metallicRoughnessTexture / emissiveMap / baseColorFactor / side 全丢。
- **验证**：`_fx-pbr-control.mjs` 逐 variant 隔离渲染 `default/normalMap/metallicRoughnessMap/emissiveMap/baseColorFactor/all+side` 全部 `ok:true`、`errorCount=0`、`consoleErrors=[]`、`hasMotionUniform:true`、`side=2` 生效；`_fx-pbr-wgsl.mjs` 全 options 变体 WGSL 编译 `ok:true`（其 multi-renderer 控制台错误为 throwaway harness teardown artifact，control 已证伪）。
- **如实界定**：真正丢失且有数值影响的是 `normalMap(55)` 与 `metallicRoughnessTexture(2)`；不夸大 `baseColor` 在当前 San Miguel 场景的影响。`G1.rgb` 几何法线跨度天然 >0.3，not a normalMap-specific signal（verification-hardening 已降为 detail）。
- runtime 侧实际传参由 contract-wiring 在 `createRuntime.ts:336-344` 接线（接口名已双向确认，见 §5.4）。

### ⑦ G3 motion 编解码 / per-object motion / flags

- **修复**：`MOTION_UV_RANGE=0.02`；写端 `motionEncoded = motion*0.5/0.02+0.5`（G3.rg），读端 `objectMotion = g3.rg.sub(0.5).mul(2*0.02)`；读写约定统一（0.5 == 无运动），静态面严格得 0，消除旧的幻影偏移；删除死 uniform `u.objectMotion`；`g3.b` flags 通过 `dynamicMask = 1 - clamp(g3.b,0,1)` 消费（独立动画物体不叠加全局相机速度）；`material.userData.motionUniform = motion` 供 runtime 每帧 `.value.set(dx,dy)`（单位：屏幕 UV/帧）。
- **验证**：静止 live `VelocityBuffer` 仍严格 `[0,0,0,1]`（遵守「静止场景全零物理正确」的提醒，未按 `-0.02` 恒定偏移的错误机理修）。

### ⑧ replay 下 VelocityBuffer 恒零（R-17 ≡ S1-7）

- **修复**：`updateFrameMatrices()`（无参、内部自维护 `previousCameraWorld`、P00:985 是唯一调用点）显式计算当前帧与上一帧 camera world translation：`deltaWorld = curPos - prevPos`，`viewRotInv = extractRotation(camera.matrixWorld).invert()`，`deltaWorld.applyMatrix4(viewRotInv)`（用 `applyMatrix4` 而非 `transformDirection`，保留位移幅度），写入 `u.cameraMotionUV`。P03 加 `cameraVelocity = u.cameraMotionUV / max(z,0.5) * 0.5 * dynamicMask`，并 `mul(geometryMask)` 保护天空。静态相机 `deltaWorld=0` ⇒ 严格零；scripted / replay / camera cut 均非零。
- **修前**（`_fx-replayvel-before.json`，原始 f16 逐像素）：`replay-early nonZero=0`、`replay-after-timeline nonZero=0`、`sweep nonzeroFrames=0/120`；`live-static nonZero=0`、`scripted nonZero=211585`（对照正常）。
- **修后**（`_fx-replayvel-after.json`）：`replay-early nonZero=510683`（`rAbsMax=4.53e-4`）、`replay-after-timeline nonZero=518400`（`rRange` 上界 `0.00539`）、`sweep nonzeroFrames=120/120`；`live-static nonZero=0`（静态仍全零）；`scripted nonZero=273298`。
- 独立复核（shader-audit 只读 GPU 快照）：捕获 `u.cameraMotionUV` 每帧 `[0.0011899, 0.0001982]`（≈1.19mm/帧，与 T01 0.35m/299帧吻合），raw f16 `nonZero≈510957/518400`、`maxAbs=4.49e-4`，`readSignalStats` mean `[0,0,0,1]→[6e-5,3e-5,0,0]`；setConfig 改动后复测仍非零。
- **度量口径**：`readSignalStats()` 按 5 位小数 round，正确 replay velocity 仅 `mean≈6e-5`、`max≈2.1e-4`，**不能用 `mean===0` / `max===0` 判非零**，须用 `>1e-5` 或 raw f16 回读（verification-hardening 已把断言阈值改 `>1e-5`）。
- **机理区分（team-lead 明确要求，区分「已证实」与「推测」）**：
  - **【已证实】** replay 是真全零，不是 f16 round/flush：`readSignalStats()`（RT 为 f16）的同口径 scripted 对照回读 `mean 0.00686 / max 0.06982` 非零，证明该口径对 <0.07 量级足够灵敏；大位移仍全零（稳定段 ~0.0117 m/帧、cut 后 ~0.00134 m/帧、cut 帧 ~1.2 m 跳变、ab-matrix 0.134 m/帧段全部逐位 `[0,0,0,1]`）。
  - **【已证实】** reprojection 链路本身有差分：shader-audit 源码级直读 `prevVP` 与 P 的 L1≈0.0038、`camera.matrixWorld` 逐帧推进、`geometryMask` 非 0（DirectDiffuseIrradiance.mean=0.0482 / SourceRadiance 0.0612）、`valid` 有效、`objectMotion` 恒 (0,0)。**「`updateFrameMatrices()` / prevRow 无差分」假说已被排除**，不是根因。
  - **【推测 / 未定】** 恒零只发生在「旧 P03 输出表达式 `vec4(cameraMotion.mul(valid).add(objectMotion).mul(geometryMask),0,1)` + ~1.17mm/帧慢速运动」这一组合；runtime-audit 明确「`updateFrameMatrices()` 调用时序未做源码级追踪，机理维持未定」。shader-audit 用排除法把根因**强指向**旧 P03 表达式把 reprojection 结果折叠为 0，但非源码级已证结论。
  - **【本修复路径】** 不依赖 reprojection 的数值量级，用显式世界位移 uniform 提供确定性非零项，绕开未定机理；同时保留 `cameraMotion.mul(valid)`、`objectMotion`、`geometryMask`，未删除原链路。
  - **源码级复核（落地前确认项）**：最终 P03 为 `vec4(vec2, 0, 1)` = **4 分量**（vec2 + scalar + scalar），未用中间态的 5 分量 `vec4(vec2, vec2, float)` 写法，不会被 WGSL 静默截断；`geometryMask` 已加回（天空像素不会拿到 velocity 污染 P15 historyUV）；`objectMotion` 通路保留；`cameraMotionUV` 静态相机严格为 0。

### ⑨ exposure 双乘（S1）

- **修复**：`ctx.history.exposureScale` 已包含 replay `exposureEV`（`2**EV`）；P00 仅在 `exposureScale === 1`（live/scripted 的 synthetic environment EV）时再乘一次 `2**exposureEV`，避免 replay 被乘成 `2**(2*EV)`。
- **修前**：replay 下 `u.exposure` = `2**EV * 2**EV` = `2**(2*EV)`。

---

## 2. 通道约定汇总（供验收断言，勿再改语义）

| 信号 | `.rgb` | `.a` |
|---|---|---|
| `AOFilteredDepth` | 16-tap 邻域滤波后的**归一化 view depth**（P06/P07a/P08/P12 读 `.r`） | **真 AO visibility**（`mean 0.9728` / `min 0.44314` / `max 1`，随几何遮蔽变化） |
| `ConservativeHiZ` | 3 级 max reduce **层级 depth**（P08 保守 march 读 `.r`） | 恒 `1` |

> `.g`（index 1）是滤波后深度（≈0.172），**不是** AO 遮蔽场；AO 场在 index 3（`.a`）。比较 HiZ 与 AO 分布只比 `.r` 深度（`meanL1=0.06494`）。

---

## 3. typecheck / test 结果

| 命令 | 结果 |
|---|---|
| `pnpm typecheck`（`tsc --noEmit`） | **0 错**，Exit 0 |
| `pnpm test`（`vitest run` v5.1.0） | **5 files / 55 tests 全过**（environment 9、invariants 10、input 7、contracts 17、graph 12），Exit 0，665ms |
| `pnpm verify:render` / `verify:runtime` / `verify:p1` | **未运行**（按 team-lead 指示，避免覆盖共享 `reports/p2/*.json`、避免抢 dev server） |
| `_fx-probe.mjs` NaN/Inf sweep | 18 信号 `nanCount=0`、`infCount=0`；`pageErrors=[]`、`consoleErrors=[]` |

---

## 4. 仍未修 / 主动延后项及原因

### 4.1 shader-audit 标为「待确认」的三条（如实回答当前行为）

1. **debug view 纯数据模式下 alpha 通道保留**：**当前不保留输出 alpha**。最终输出为 `vec4(mix(normalOutput, debugOutput, debugOn), 1)`，画布 alpha 恒为 1；数据纹理的 `.a` 未 passthrough 到输出 alpha，而是通过 `u.debugShowAlpha` 把 4 个指定 alpha 信号（FogPrefix / IndirectSpecularRadiance / FoggedHDR / TransparentAccum）转成 rgb 灰度可视化，其余信号的 `.a` 不单独呈现。「纯数据模式应否保留原始 alpha 通道」属需求层待确认，未在本次改动中新增 alpha passthrough。
2. **ACES/gamma 绕过**：**已确认绕过**。`debugOutput` 基于 `fxaaNodes[0]`（原始线性 vec4），只做 `clamp(rgb*debugGain,0,1)`，不套 `acesGamma`；`taps[]` 的 `acesGamma` 仍为 `normalOutput` 构建，但最终 `mix(..., debugOn)` 选中 `debugOutput`，不进入 debug 输出。
3. **FXAA 是否只作用于 present 路径**：**已确认**。`debugOn=1` 时 `fxaaGate = u.fxaaOn*(1-debugOn) = 0`，输出切到线性 `debugOutput`；FXAA / acesGamma 节点仍被构建（供 normalOutput），但结果不进入 debug 输出。**未改 `fxaaNodes` rebind 逻辑**（按 team-lead 对账结论，rebind 正常）。

### 4.2 FSSS-A 效果仍偏弱（如实记录，未放大参数）

- **aggregated mean 口径**：`FoggedHDR.mean` off→on L1 ≈ `0.00168`（`_fx-probe-after.json`：off `[0.18416,0.13957,0.14416,1]` → on `[0.18343,0.13905,0.14373,1]`）；`FinalHDR.mean` off→on L1 ≈ `0.00088`。shader-audit 独立复效复合同量级（~0.2% 平均变化，`FoggedHDR.max 1.744→1.632`，极亮区差 0.11）。
- **但逐像素 A/B `meanAbsDiff=1.08~1.19`、strength 单调、`T=1` invariant 成立** → 扩散核正确生效。
- **判定：这是物理上合理的局部弱效果，不是实现不完整**。扩散半径受 `tau/transmittance` 门控，当前场景雾密度低、绝大部分像素 `tau≈0 ⇒ radius=0`（T=1 纯吸收不模糊不变量），只有雾/边缘少数像素被改变；逐像素差异被大量未变像素稀释到 mean ~0.2%。
- **⚠ 验收度量口径风险（已同步 verification-hardening）**：当前 FSSS 断言 `FoggedHDR.mean L1 > 0.002` 用实测 `0.00168` **会判不过**。`FoggedHDR.max 1.744→1.632`（Δ0.112）、逐像素 L1 明显。建议验收改用 `max` 或逐像素 / 极亮区 ROI（shader-audit 亦如此建议）——这是**纠正度量口径，不是放宽阈值**。**我没有、也不会为了过 mean 阈值去放大 `fsssSpread`/`strength` 参数**（会破坏 T=1 不变量与物理正确性）。

### 4.3 低优先级 / 时间允许再做（未做）

- **S5 envSpecular 方向**：未实现 `reflect(-V,N)` 环境镜面方向修正，`envSpecular` 仍用 `envAvg` 的表面法线近似（P10:1304）。原因：原任务列为「低，时间允许再做」。
- **R-12 `scale*2` / `giStrength` 拆分**：未拆成 1:1 增益 + 独立 `historyWeight` uniform（P00:931 仍 `scale*2`；P07b:1213 `historyWeight=giStrength*0.35`）。原因：同上低优先级。
- **`readSignalStats()` 增加 `sampleCount` 字段**（claims-audit 建议，让 msaa4 从状态回显升级为真实 GPU 证据）：**未做**。原因：team-lead 要求立刻冻结 `ThreeBundle.ts`，该字段属可选低优先级；**记此一句，留给下一轮**（为不破坏现有返回结构/字段，本轮未动）。

### 4.4 由其他 agent 负责 / 明确不在本任务范围

- **per-object motion 每帧写 `motionUniform`、glTF options 从 GLTF material 实际传入 `createRuntime.ts:336-344`**：contract-wiring 负责。我已确认接口名与 `updateFrameMatrices()` 签名（保持无参、内部自维护 `previousCameraWorld`、P00 唯一调用点；**不要**在 frameContext 二次调用，也**不需要** `bundle.runtimePreviousCameraWorld` 属性——R-17 已由 `u.cameraMotionUV` 在 Bundle 内部解决）。
- **PCSS 第三档 ≡ hard**：contract-wiring 在契约层拒绝 pcss；PCF 内核经 ab-matrix 确认生效（hard↔pcf 0.98% 边缘像素变化、同配置逐位 0 差异），本任务不动 `shadowVisibility()`。
- **PCSS 实现**：按原任务约束明确不实现。
- **debug view VelocityBuffer「非零而 RT 全零」**：team-lead 对账确认为时序假象（静态 live settle 40 帧后 RT 回读逐位 `[0,0,0,1]`、debug 画布纯黑，两者一致），rebind 正常，未改。
- 21-pass 图（`passSpecs.ts`）、`createRuntime.ts`、`contracts`、共享 `tools`、共享 `reports`、`package.json`：均未修改。

### 4.5 A2 时域修活的验收副作用：PCF determinism「跨帧逐位相同」前提失效

- **现象**：全量回归中 `verify:runtime` 的 2 条 PCF determinism FAIL，但 PCF A/B（hard↔pcf `changedFraction 0.02751` / `maxAbsDiff 102`）本身通过、边缘效果真实有效；FAIL 全来自「同配置跨 settle 的 repeat 应逐位 0」。
- **证据**（verification-hardening 诊断）：rAF 自然推进时相邻两帧 raw canvas 自身就有 ~4.5% 像素变化（`meanAbsDelta 1.389` / `maxAbsDiff 132`）；`setPaused(true)` 冻结帧（frameIndex 65→65）后两次 capture 逐位全 0。
- **定性**：**shader 确定性未丢失**——给定相同 `frameIndex + jitterUV + 配置`，输出逐位相同（冻结帧已证）。变化来自输入（`u.frame` / `u.jitter`）逐帧推进，不是 GPU 非确定性、浮点噪声或 captureImage 时序。「跨帧逐位相同」在 A2 修活后物理上不再成立，是**预期副作用而非回归**：原缺陷正是「6 帧 `FinalHDR` 逐位相同、DR≡IDI≡GIHistory」。即便 `post.taa=false`，P15 不用 history，但 P07a 的 `DirectionalRadiance` 已受 `u.frame` 相位影响并经 P10/P12 传到最终画面，故 settle 让相机 damping 收敛不足以稳定画面。
- **判据建议**（与 §4.2 FSSS、§4.3 GI 稳态 L1 假阴性同源，属「时域输入变化」类）：优先用「相同帧状态下重复逐位 0」（`setPaused(true)+stepFrame()`，已证可行）——直接检验 GPU 确定性、与时域变化解耦、与度量口径无关。若用「repeat ≪ A/B」阈值，需注意 repeat 全画面聚合（~4.5% / 132）量级并不小于 PCF A/B（2.75% / 102），且两者可能是不同口径（边缘 ROI vs 全画面），须先对齐口径再定阈值。
- **处置**：不改 shader、不门控 `u.frame` / `u.jitter`、不回退 A2（会重新引入 wrong-signal）。判据层调整由 team-lead 拍板，verification-hardening 未擅自改断言。

---

## 5. 证据文件清单

| 文件 | 内容 |
|---|---|
| `reports/p2/reviews/_fx-probe-after.json` | 综合 GPU 探针：baseline / temporal(6帧) / step(阶跃) / ssr / fsss / aoHiz / debug / nanInf |
| `reports/p2/reviews/_fx-replayvel-before.json` | R-17 修前原始 f16 逐像素回读（replay/scripted/live-static + 120 帧 sweep） |
| `reports/p2/reviews/_fx-replayvel-after.json` | R-17 修后原始 f16 逐像素回读 |
| `reports/p2/reviews/_fx-prevmatrix-before.json` | previousCameraWorld / prevRow 诊断（replay 差分定位） |
| `tools/p2/_fx-*.mjs` | 自有探针：`_fx-smoke` / `_fx-probe` / `_fx-fsss` / `_fx-pbr-wgsl` / `_fx-pbr-control` / `_fx-diag-p03` / `_fx-diag-replay`（`_fx-fsss.mjs` 输出为控制台，未单独存档 JSON） |
| `reports/p2/reviews/shader-audit.md`、`runtime-audit.md` | 修前基线（只读，未改） |

> 上述 4 个 `_fx-*.json` 为原始 GPU 回读存档，保留在 `reports/p2/reviews/` 下以便复核；关键数字已全部固化进本文件。如需清理请告知 team-lead。
