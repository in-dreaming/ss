# wiring-fix — 运行时 / 契约 / RenderGraph 接线修复报告

> 文件所有权：`src/runtime/createRuntime.ts`、`src/runtime/types.ts`、`src/contracts/validate.ts`、
> `src/contracts/renderer-config.ts`、`src/render/pipelines/passSpecs.ts`、`src/app/hud/**`。
> `src/render/three/ThreeBundle.ts` 由 shader-fix 独占；`src/contracts/feature-matrix.ts` 由 team-lead 独占。
> 未运行 `verify:*` 浏览器验收（避免与验收加固分支争用 Vite dev server）；静态自检 `pnpm typecheck` 0 错、`pnpm test` 55/55。

## 1. 修了什么

| 编号 | 缺陷 | 处理 |
|---|---|---|
| R-01 / R-04 / R-20 | `post.*`、`lighting.aoBackend / contactShadows`、`transport.missPolicy`、枚举退化值等配置字段被 config 回显/HUD 当作真实特性，实际无 GPU 消费者 | 区分两类：会静默改变语义的枚举值由 `validateImplementedValues()` / `setConfig()` **直接拒绝**；纯声明式标量字段保留冻结 schema v4 形状，但在 HUD 标注 `unsupported` 并禁用控件 |
| R-02 | `shadowFilter='pcss'` 静默退化为 hard tap | 真值表 `pcss` 保持 `unsupported`；PCF 本身经 raw-canvas 边缘 ROI 验证有效，未误判为虚假实现 |
| R-03 | `reflection.fallback` 错接到 P10 IBL 镜面而非 SSR miss 区域 | shader 层由 shader-fix 修正路由；契约层 `strictScreenConfigIssues()` 在 strict_screen 下拒绝 `reflection.fallback !== 'none'` |
| R-05 | 条件编译失效：禁用特性只把强度 uniform 归零，21 个 pass 仍全部执行 | 如实记录在 `passSpecs.ts` 顶部注释；**未**重写 `condition`，否则会破坏冻结的 21-pass 图并读到未初始化 RT |
| R-07 | strict_screen 的运行时内联 guard 与契约校验可能漂移 | 抽出单一真源 `strictScreenConfigIssues()`，`validateEnvironment` 与运行时 `setConfig` 共用 |
| R-10 | `setConfig()` 之前没有经过任何校验，可写入 unsupported / 非法组合 | 现在依次走 `parseConfig` → `validateFeatureSupport` → `validateImplementedValues` → `strictScreenConfigIssues`；失败抛错并写 `configInputMode` / `pipelineNote` 供 HUD 显示 |
| R-11 | `coordinates.jitterOwner` 声称 `'temporal_output'` 但无对应 pass | 默认值保持 `'none'`；注释已改为「jitterUV 由 InputSource 注入、u.jitter/u.frame 由 P07a/P07b/P08/P15 消费，但没有独立 temporal-output pass 拥有它」 |
| R-13 | `setPipeline()` 只有一个已注册管线却伪装成切换成功 | 显式 log「already active; no other pipeline registered — no-op」，并保留多管线时重建 graph/executors/pool 的真实路径 |
| 环境 bindings | `environmentIndex` 的 bindings 未被运行时消费 | `activeBinding` / `environmentPresetOverride` 接入，预览与 strict/presentation 切换不再静默失效 |
| PBR 材质参数 | glTF 的 normal / metallicRoughness 贴图选项未传给 GBuffer material | 运行时 loader 传入固定选项名，shader-fix 在 `createGBufferMaterial` 消费 |

## 2. 与 shader 修复的对齐（team-lead 收尾，任务 #36）

第一版 INERT 清单基于**修复前**的 `ThreeBundle.ts`，在 shader-fix 落地后出现反向失实，已由 team-lead 修正：

- `fsss.scale` / `fsss.mipLevels` / `fsss.opticalDepthPower` 现在由 P12 多尺度扩散真实消费（连同 `variant` / `enabled` / `strength` / `spreadScreenFraction`），HUD 三个滑块已恢复可调，`INERT_CONFIG_NOTE` 已移除这三项。
- `u.jitter` / `u.frame` 现在由 `P00_Update` 从 `ctx.history.jitterUV` 与 `ctx.frameIndex` 注入，并被 P07a / P07b / P08 / P15 采样；`renderer-config.ts` 与 `passSpecs.ts` 里「written and never sampled」的注释已改正。`jitterOwner` 默认值仍为 `'none'`，因为仍是 InputSource 拥有 jitter，而非某个独立 pass。
- `fsss.historyMaxFrames` / `fsss.transparentSources` 仍是 inert，HUD 保持禁用。

## 3. 仍然 inert（HUD 标注 unsupported，不是 bug）

`post.bloom / motionBlur / depthOfField / autoExposure / taa`（taa 只是短历史消融开关，不属于 AA 方案）、
`lighting.contactShadows / aoBackend`、
`transport.missPolicy / multiBounce / historyMaxFrames / deepLayer / guardBandPixels`、
`reflection.source / historyMaxFrames`、
`fog.tilePixels / depthSlices(仅 24 生效) / historyMaxFrames / transmittance / scatterOpticalDepth`、
`fsss.historyMaxFrames / transparentSources`、
`resolution.* / coordinates.* / benchmark.*（除 historyStart）`。

会被 `setConfig` 直接拒绝：`post.outputTransformCount !== 1`、`fsss.variant='paper_b'` 且 `enabled=true`。

## 4. 诚实边界

- 条件编译 / `ResourcePool.current/previous/swap` 仍未接线，属于已知架构缺口，不在本轮修复范围。
- 本文件只记录接线与契约层事实；逐特性 GPU 效果证据见 `reports/p2/reviews/shader-fix.md`、
  `reports/p2/render-verification.json`、`reports/p2/runtime-smoke.json`。
- `goSignal` 仍为 `false`；§15.3 质量 gate 未过（缺 offline path-traced reference 与收敛判据）。
