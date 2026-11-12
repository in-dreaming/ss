版本：1.1　日期：2026-11-12（修订：OIT 路线唯一收敛为 AVBOIT，排除 WOIT）　用途：Web 技术验证、实现拆分与验收

# 1 方案决策与验证目标

采用以可见表面为工作入口的 deferred 管线，将几何导引、方向可见性、入射辐亮度、采样调度和重建作为公共基础设施。首个 demo 使用 three.js WebGPURenderer、TSL 和公开的 MRT／compute／render-target 接口；保留迁移为完整原生 WebGPU renderer 的明确边界。

核心验证问题是：在相同场景输入、最终显示质量和动态响应要求下，共享方案能否优于独立叠加的 AO、SSGI、SSR、阴影、雾及重建模块。所有预算数字均为本方案的立项目标，尚无此 demo 的实测结果。

## 1.1 已决定的技术路线

1. WebGPU 为研究后端；WebGL2 只提供另行标识的展示降级，不计入主要实验。

2. opaque 与 alpha-mask 使用真正无光照的 G-buffer，再做 deferred lighting；透明与折射保留 forward 路径。

3. 首版共享传输选择 visibility bitmask／horizon 类方法，先联动 AO 与 diffuse GI；方向性 rough specular 为下一步。

4. Screen-space Radiance Cascades 作为可替换的实验后端，单独比较质量、内存和更新成本。

5. sharp SSR、点光源定向阴影查询保留专门采样，复用公共几何、调度和历史基础设施。

6. 雾采用解析 height fog 与可选 froxel single scattering；局部雾体积统一注入介质场。

7. 加入参考 UE FSSS 目标的独立屏幕散射实现，并与 fog off、single scattering、Bloom 做消融比较。

8. GI 传播使用线性、未雾化的 diffuse outgoing radiance 与 emission；不回灌最终反射、雾、Bloom 或 tonemapping。

9. 对外提供同输入的独立／共享版本、固定镜头回放、debug views、GPU timing 与结果导出。

10. 首批场景以程序化测试房间和 Fox 为起点，再接 Classroom、A Beautiful Game 与 Bistro；重资产不阻塞核心验证。

## 1.2 输入范围与实验模式

| 模式 | GI 可使用的数据 | 用途 |
| - | - | - |
| strict_screen | 当前／历史主屏 G-buffer 与源光照；miss 默认返回零并输出低置信度 | 公平验证严格屏幕信息条件下的共享收益 |
| screen_projection | 主屏加 guard band、选择性第二深度层、少量光空间或辅助投影视图 | 评估有限增量数据能否消除关键质量缺陷 |
| presentation | 已登记的环境／反射 fallback 与完整后处理 | 展示最终体验；所有 fallback 在界面和报告中可见 |
| reference | 同输入的高采样屏幕算法，或离线完整场景参考 | 分离采样／重建误差与输入信息不足 |

直接光的已知灯光与 shadow maps 可以存在于所有模式；strict_screen 禁止把这些额外视图偷偷用于间接光查询。环境边界条件、miss policy、历史帧数必须随结果记录。不得将使用辅助输入的结果标为严格主屏方案。

## 1.3 成功标准

- 在相同输入下，证明至少一组共享配置在相近最终质量下更快，或在相同 GPU 预算下更稳定。

- 动态灯光、骨骼、实例、相机和局部雾变化都有确定的历史失效规则。

- 雾、GI、反射、透明及后处理之间有明确的能量、颜色空间与深度约定。

- 可以用同一份配置重跑场景、镜头、时间曲线和随机序列，并导出可审查的结果。

- 完整特性以分阶段功能矩阵管理；未实现和不支持的特性必须显式显示。

# 2 功能覆盖与阶段

阶段定义：M0 能力与数据合同；M1 最小完整渲染；M2 共享光传输；M3 体积雾与 FSSS；M4 动态与高级材质；M5 场景扩展、性能与实验后端。阶段按依赖推进，不承诺固定日历工期。

| 特性 | 方案 | 阶段与边界 |
| - | - | - |
| 静态网格与实例 | glTF、InstancedMesh／BatchedMesh、统一材质适配 | M0–M1 |
| 骨骼与 morph | 保留当前／前帧变形状态，输出真实 motion | M0 验证，M4 完整接入 |
| GPU culling 与 LOD | CPU 基线，后续 GPU 可见列表和 indirect dispatch | M5；不依赖 mesh shader 或无限 bindless |
| opaque PBR | metallic-roughness、normal、emission、material AO | M1 |
| alpha mask 与双面 | 相同 cutoff、变形、法线规则贯穿 G-buffer 和 shadow | M1 |
| clearcoat／sheen／anisotropy／iridescence | 材质分类与扩展参数表，按模型选择 lobes | M4；缺失时提示，不静默按普通金属处理 |
| skin SSS | 对 diffuse 做 profile diffusion，保留 specular；thickness 辅助透射 | M4；与 three SSSNode、UE FSSS 分开命名 |
| hair／fur | 首先 alpha-mask hair cards，独立双瓣近似材质 | M4；真实 strand scattering 为 M5 实验 |
| decals | depth-projected decal，修改表面参数并标 reactive | M4；读写采用 ping-pong |
| POM／位移 | 专用材质路径、近似自遮挡与正确前帧位移 | M5 |
| 太阳与点／聚光灯 | tiled／clustered direct lighting；解析 BRDF | M1 |
| 面光源与 IES | LTC／采样近似及灯光 profile | M4；灯光采样与阴影分别记成本 |
| 阴影 | CSM、spot atlas、选择性 point cubemap；PCF 基线 | M1–M4；更新预算与可见性反馈可调 |
| soft／contact shadows | shadow-map soft filter、屏幕定向补充 | M2；粗 bitmask 不保证锐利阴影 |
| AO／方向环境遮挡 | 与 GI 共用几何分析，环境项按方向调制 | M2 |
| diffuse GI | 当前屏幕源光照、bitmask gather、短历史重建 | M2 |
| 多反弹 | 对适合传播的线性 diffuse 做受控历史反馈 | M5；单独测试能量与响应 |
| rough specular GI | 共享方向辐亮度，以材质瓣做积分 | M2 增量；角分辨率不足时明确限制 |
| sharp SSR | Hi-Z tracing、hit validation、专门 specular history | M2 |
| 反射 fallback | 环境／局部 probe／平面反射作为可选扩展 | M4–M5；strict_screen 默认禁用 |
| 天空与 IBL | 固定 HDRI 基线，后续解析 sky／TOD | M1–M4；diffuse 和 specular 分开取值 |
| 解析高度雾 | 沿视线积分光学厚度，输出 T 与 S | M3 |
| 体积雾与光束 | 低分辨率 froxel injection、光照、前向积分 | M3；每个体素考虑灯光可见性 |
| 局部雾球／盒／密度纹理 | 注入公共 sigma_t／sigma_s／emission 场 | M3；不重复按独立 alpha 雾层合成 |
| FSSS | optical-depth 引导的多尺度屏幕散射近似 | M3；公开目标相近，不声称 UE shader 逐行复刻 |
| 体积云与复杂烟火 | 独立 raymarch 与半透明体积层，再研究 scatter | M5 实验；不是 UE FSSS 已支持范围 |
| 透明／粒子 | M3 独立预乘 alpha 基线；M4–M5 透明网格与 GPU 粒子统一接入 AVBOIT 无序合成并按深度查询雾 | M3–M5 |
| OIT | 唯一实现 [AVBOIT](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)（Adaptive Voxel-Based OIT）；明确不实现 WOIT／MBOIT／WBOIT | M4–M5；自适应 1D Depth Warp LUT＋原子消光体素化，与 refraction／彩色透射单独验收 |
| 玻璃与 transmission | clear-color snapshot、厚度／吸收、screen refraction | M4；多层折射为近似 |
| 水面 | depth-based absorption、Fresnel、SSR、normal flow | M4；planar reflection 可选扩展 |
| caustics | 艺术近似或独立实验 | M5；不作为共享屏幕场已解决的功能 |
| TAA／时间超分 | 一个 jitter owner、按信号管理 history、reactive masks | M1 基线，M4 优化 |
| 动态分辨率 | 分离 render、signal、display 三种尺度 | M5；实验对比默认固定尺度 |
| 曝光与色调映射 | scene-linear HDR，最终一次 output transform | M1 |
| Bloom／调色／暗角／颗粒 | 末端可融合；Bloom 与 FSSS 分开调参和开关 | M1–M3 |
| DOF／motion blur | scene-linear 管线中可选；回馈下一帧重要性 | M4；质量实验单独开关 |
| 雨雪／天气 | GPU 粒子与局部介质参数，TOD 驱动灯光和天空 | M5 |
| picking／debug／截图 | ID 或 ray picking、逐 pass 查看、线性与显示图导出 | M0–M1 |
| 资源压缩与加载 | glTF／GLB、KTX2、meshopt／Draco，离线派生和加载清单 | M1–M5 |
| 大场景 streaming／虚拟纹理 | 预留资源层接口，不作为首个研究 demo 的前置 | M5 后续 |
| VR／多视图 | 各眼独立历史和置信度，未来单独研究 | 扩展项；首版单眼桌面 |

# 3 Web 技术栈与能力验证

## 3.1 主路线

使用 TypeScript、Vite、three.js WebGPURenderer、TSL、PassNode／MRT、StorageTexture 与自定义节点。固定 three.js 和 addons 为同一 release；研究时官方最新稳定版为 r187，正式开工时将已验证版本和 lockfile 写入仓库。[S01](https://github.com/mrdoob/three.js/releases) [S02](https://threejs.org/manual/pages/webgpu-postprocessing.html)

three.js 负责场景加载、节点层级、相机、骨骼动画、基础资源与提交；enjin 的实验层负责材料语义、deferred shading、pass 依赖、历史、共享字段、雾和 benchmark。

资源由一个 renderer 所有。不能把读出内部 GPUTexture 指针、再由另一套 renderer 随意写入作为主设计。若公开接口无法实现关键路径，应将整个 GPU 管线迁移到自有原生 WebGPU，保留 three.js 的 CPU 资产／场景适配层。

## 3.2 M0 必须先通过的能力验证

1. 四附件 G-buffer，明确格式和颜色空间；改变灯光数量不会改变 G-buffer 内容或触发完整 PBR shading。

2. fragmentNode／MRT 材料适配保留 alpha test、normal map、UV 变换、双面、skin 和 morph。

3. compute → 指定 mip → 下一 pass 读取 → history ping-pong，全程无需 CPU readback。

4. 相机、刚体、骨骼、实例、morph 的 motion 符合统一合同。

5. GPU timing 能对应逻辑 pass 和已完成的帧；CPU 提交时间单独记录。

6. 确认实际后端为 WebGPU；处理 adapter/device 获取失败及 device lost。

NodeMaterial.fragmentNode 会替换内置片元逻辑，而 outputNode 不保证跳过原有光照。新 RenderPipeline 与旧 WebGL EffectComposer 的接入方式不同；默认 MRT 精度也需要显式调整。[S02](https://threejs.org/manual/pages/webgpu-postprocessing.html) [S03](https://threejs.org/docs/pages/NodeMaterial.html)

## 3.3 可移植性约束

| 项目 | 设计约束 |
| - | - |
| MRT | 基线至多四个颜色附件；按实际 device limits 验证附件数量和 render-target byte cost |
| HDR | RGBA16F 为基线；紧凑 HDR 格式只在启用所需 feature 后使用 |
| storage | 初版纹理存储用明确支持的 RGBA16F／R32F；AVBOIT 消光累积使用 WebGPU 基线支持的 `storage, read_write` `array<atomic<u32>>` 缓冲（无需 ROV 或 `float32-blendable`） |
| Hi-Z | R32F、textureLoad／nearest，自建 min/max reduction |
| 读写 | 同一逻辑结果使用分离的读／写纹理；不默认原地 read_write storage |
| shader-f16／subgroups | 可选优化；基线用 f32 和不依赖固定 wave size 的实现 |
| indirect | 逐项检测能力；不依赖浏览器标准之外的 mesh shader、DXR 或无限 bindless |
| 时间测量 | timestamp-query 可选；不可用时 GPU ms 为 N/A，不用 CPU wall time冒充 |
| device features | 以已创建 device 的 enabled features 为准，不只看 adapter 支持列表 |
| 浏览器与分辨率 | 记录 browser/build、GPU/backend、DPR、render/output resolution；性能测试固定 DPR |

WebGPU 功能与格式约束以当前规范和运行时验证共同决定。浏览器支持编辑草案中的某项能力，不能仅由规范存在推断。[S04](https://www.w3.org/TR/webgpu/)

## 3.4 基线组件与本项目职责

内置 SSGINode、SSRNode、TRAANode 可作为独立效果对照。SSGINode 的 GI 与 AO 应分别取出并按正确能量责任合成。three.js 的 SSSNode 是 Screen-Space Shadows；皮肤次表面散射模块命名为 SkinDiffusion，雾模块命名为 FogScreenScattering，避免三者混淆。[S05](https://threejs.org/docs/pages/SSGINode.html) [S06](https://threejs.org/docs/pages/SSRNode.html) [S07](https://threejs.org/docs/pages/SSSNode.html)

# 4 坐标 颜色 运动与资源合同

## 4.1 基础约定

- 世界单位为米，资产导入时归一尺度与朝向；光照采用一致的 scene-linear 相对单位。

- baseColor 和 emissive 颜色贴图按其 glTF 语义解码；normal、roughness、metallic、AO、depth、motion 为非颜色数据。

- 初版使用普通深度约定，近为 0、远为 1，比较函数 less；若启用 reversed depth，作为完整独立配置贯穿 shadow、Hi-Z、重投影和测试。

- 屏幕 UV 左上为原点、Y 向下；所有自定义屏幕 pass 使用同一定义。

- 首版关闭 MSAA，以时间 AA 为基线；只有一个组件拥有 jitter。

- SceneLinearRadiance 不含曝光、雾和 tonemapping。若后续采用 pre-exposure，历史必须乘 currentExposure／previousExposure，并在 metadata 中明确。

- renderSize、signalSize 和 displaySize 分别记录；“半分辨率”统一指宽高各减半，即像素数为四分之一。

## 4.2 Motion 合同

统一保存 current UV minus previous UV，historyUV = currentUV - velocityUV。velocity 使用未 jitter 的投影；history lookup 根据采样坐标约定处理 current／previous jitter 差，禁止不同 pass 各自重复补偿。

three.js 内置 velocity 是 current NDC minus previous NDC；其 TRAA 使用乘数 (0.5, -0.5) 转为 UV 位移，然后从当前 UV 中减去。适配器只转换一次。[S08](https://github.com/mrdoob/three.js/blob/master/src/nodes/accessors/VelocityNode.js)

独立 three 基线保留其原生 NDC motion；统一管线 G3 保存 UV motion。自研 temporal resolve 直接使用 G3。如复用 TRAANode，先提供专用 NDC adapter（UV motion 乘 (2, -2)），不能把 G3 原样接入并再次转换。内置 TRAA 管理 jitter／history 时，不再套外部通用补偿。[S31](https://github.com/mrdoob/three.js/blob/master/examples/jsm/tsl/display/TRAANode.js)

History metadata 必须声明网格：`jittered_raster` 或 `stable_output`。令 J 为实际 raster UV 相对未 jitter UV 的偏移，对前者统一使用 `historyUV = currentUV - velocityUV + previousJitterUV - currentJitterUV`。后者由最终 temporal resolve 处理输入采样偏移，不重复套此公式。Fog 的三维历史使用自己的 view／world 变换与采样网格。

| 几何 | 必须保留的前帧状态 | 失效条件 |
| - | - | - |
| rigid | model、camera view／projection | 首帧、teleport、camera cut |
| skinned | 每个对象自己的骨架 pose 与 model | 骨架重绑、动画跳转、共享材质绑定错误 |
| instanced／batched | 每个实例的 transform 和稳定身份 | 槽位复用、spawn／despawn |
| morph／wind／displacement | 前帧权重、时间参数或变形顶点 | 程序突变、缺失 previous-position 路径 |
| alpha mask | 几何 motion 加 coverage change | 可见性边缘变化、贴图动画突变 |

resize、render-scale 更改、FOV 跳变和实验算法切换必须触发明确 reset。背景天空使用独立相机旋转重投影，不能读取未初始化 geometry motion。

## 4.3 G-buffer 基线布局

| 资源 | 格式 | 内容 |
| - | - | - |
| G0 | rgba8unorm | linear baseColor RGB、metallic |
| G1 | rgba16float | octahedral shading normal XY、roughness、有限位宽 material flags |
| G2 | rgba16float | emissive RGB、material AO |
| G3 | rg16float | velocity UV XY |
| Depth | depth32float | 当前可见 opaque／mask 表面 |

颜色物理存储为 24 B/pixel，加 depth 约为 28 B/pixel。当前规范的 MRT byte-cost 验证与物理 texel 字节不同，此组合计费为 28 B/sample；不能据物理字节自行判断是否越限。[S04](https://www.w3.org/TR/webgpu/)

G3 可扩展为 rgba16float，增加有限范围 material ID／history-valid 值；此时重新验证 MRT 限额。严格 object ID 如需大范围整数，使用独立资源或单独 pass，不能把任意大整数塞进 FP16。几何法线可由深度重建，复杂材质 tier 可单独提供几何法线／thickness。

## 4.4 核心资源语义

| 资源 | 值的含义 | 能否作为 GI 源 |
| - | - | - |
| DirectDiffuseIrradiance | 接收点的直接 diffuse irradiance，未乘 albedo／pi | 需先转为 outgoing radiance |
| DirectSpecularRadiance | 面向相机的直接镜面贡献 | 默认否 |
| SourceRadiance | emission + 适合传播的 diffuse outgoing | 是 |
| DirectionalRadiance | 按方向组织的入射光，保留方向或低阶系数 | 用于材质积分；反馈需定义尺度与路径 |
| IndirectDiffuseIrradiance | 重建后的间接 diffuse irradiance | 仅经受控 diffuse outgoing 转换后反馈 |
| IndirectSpecularRadiance | 面向相机的间接镜面贡献 | 默认否 |
| ReflectionSourceHDR | emission＋direct diffuse／specular＋当前已重建 indirect diffuse；未雾化，不含 SSR 反馈 | 否；仅供反射命中取样 |
| ClearOpaqueHDR | 未雾化、不含后处理的 opaque 合成图 | 不直接作为通用源 |
| FogPrefix | camera→depth 的 scattering S、transmittance T 与散射光学厚度 tau_s | 仅参与介质合成／FSSS |
| FoggedHDR／FinalHDR | 已经合成介质／透明／显示效果的图像 | 否 |

Lambert 基线下，SourceRadiance = emission + diffuseReflectance / pi × (DirectDiffuseIrradiance + validPreviousIndirectDiffuseIrradiance)。第一版将 previous indirect 设为零，先验证单次反弹。

金属度基线定义 `diffuseReflectance = baseColor * (1 - metallic)`；升级 BRDF 后，传播用的 diffuse 权重与直接光的 diffuse lobe 保持相同 Fresnel／能量分配规则。纯金属不会通过这个 Lambert diffuse 通道传播镜面能量。ReflectionSourceHDR 单独保留 direct specular，避免镜中的金属被错误变黑。

# 5 整体 FrameGraph

```mermaid
flowchart TD
    U["动画与前帧状态"] --> G["Opaque 与 Mask G-buffer"]
    U --> H["阴影图更新"]
    G --> Z["深度层级与分类"]
    G --> D["Deferred direct lighting"]
    H --> D
    Z --> K["定向接触阴影"]
    K --> D
    D --> R["线性 SourceRadiance"]
    Z --> V["共享屏幕传输"]
    R --> V
    V --> N["Diffuse 与宽瓣重建"]
    D --> B["ReflectionSourceHDR"]
    N --> B
    Z --> Q["高频 SSR"]
    B --> Q
    Q --> J["Specular 重建与合并"]
    N --> J
    B --> C["ClearOpaqueHDR"]
    J --> C
    H --> F["介质注入 光照与积分"]
    F --> M["雾合成与 FSSS"]
    C --> M
    M --> T["透明 折射与粒子"]
    F --> T
    T --> P["时间重建与后处理"]
    P --> O["输出变换与 UI"]
```

图中的 FSSS 默认先作用于 opaque＋fog，透明物体随后按自身深度采样雾；将透明也纳入全屏散射属于独立扩展模式，必须增加 coverage／depth 引导并测试前景污染。

## 5.1 Pass 表

| Pass | 主要输入 | 主要输出与责任 |
| - | - | - |
| P00 Update | 固定时钟、animation、lights、camera | 当前／前帧 transform、pose、light revision |
| P01 Shadow | caster lists、light views | CSM／atlas；单独记录更新次数和成本 |
| P02 GBuffer | opaque／mask、材质适配 | G0–G3、Depth；禁止完整 direct lighting |
| P03 Decal | G-buffer、decal volume | 修改后的表面参数、reactive 标记 |
| P04 Hierarchy | Depth、normal、previous confidence | Hi-Z、低分辨率 guides、活动 tiles |
| P05 Direct | G-buffer、light candidates、shadow | direct diffuse／specular；必要定向屏幕阴影 |
| P06 Source | emission、direct diffuse、可选有效 indirect history | SourceRadiance 及所需的受边界保护层级 |
| P07a Transport | guides、SourceRadiance、公共调度 | AO／directional visibility／diffuse GI／粗方向光场 |
| P07b DiffuseResolve | noisy diffuse／宽瓣信号、motion、guides、changes | diffuse 与低频信号重建；SkinDiffusion 需要时在此后完成 |
| P07c ReflectionSource | emission、direct、已重建 indirect diffuse | 无雾 ReflectionSourceHDR；不含当前或前帧 SSR 反馈 |
| P08 Specular | Hi-Z、ReflectionSourceHDR、材质、显式 fallback | sharp SSR、hit distance、hit confidence |
| P09 SpecularResolve | sharp SSR、宽瓣 specular、motion、hit guides | 独立历史验证、roughness 连续过渡与 specular 合并 |
| P10 OpaqueCompose | direct、indirect、emission、材质 | ClearOpaqueHDR；不再重复乘同尺度 AO |
| P11 Medium | height/local density、lights、shadow、sky | froxel sigma／source、FogPrefix(S,T) |
| P12 FogCompose | ClearOpaqueHDR、FogPrefix | OpaqueFogHDR = T × ClearOpaqueHDR + S |
| P13 FSSS | OpaqueFogHDR、T／tau_t、tau_s、depth／coverage | FogScatteredOpaqueHDR；独立多尺度散射 |
| P14 Transparency | opaque snapshots、depth、lights、FogPrefix、AVBOIT 3D 透射率 LUT | M3 独立预乘累积；M4–M5 升级为 AVBOIT（1D Depth Warp＋原子消光体素化＋前缀积分＋无序累积），输出透明颜色、coverage／reactive 与加权透明 motion |
| P15 TemporalOutput | HDR、motion、reactive masks | TAA／TAAU 或明确的空间上采样 |
| P16 Post | HDR、曝光、可选 DOF／motion blur | Bloom、grade 等；配置固定顺序 |
| P17 Present | HDR 与显示参数 | 一次 tone map／color conversion，最后 UI |
| P18 Metrics | 已完成帧查询、资源记录 | timing／quality／memory-estimate，不阻塞绘制 |

实际融合允许改变 pass 数量，但保持逻辑计量区间、输入输出语义和可单独禁用的 debug 路径。WebGPU 不提供与原生显式多队列完全相同的控制，本方案不预设 async-compute 重叠收益。

接触阴影及其必要过滤在 SourceRadiance 之前生效，防止已被遮挡的直接光进入 GI。透明区域若缺少可靠 motion，P15 根据 coverage／reactive 降低或取消其历史权重，不能直接把背后 opaque 的 motion 当作透明运动。

# 6 共享光照与可见性

## 6.1 共享的最小单元

公共 tracing 服务返回 hitUV、hitDistance、hitNormal、rayExitReason、confidence；visibility mask 额外描述采样方向的覆盖。GI、SSR 和 contact shadow 共用厚度模型、层级深度和命中验证，但允许独立方向分布、最大距离和精度。

half-resolution guide 的下采样应选择有代表性的真实表面，不能把前后两个物体平均成不存在的中间表面。normal、motion、material class 与所选 depth 同源。

## 6.2 第一实现后端

以 SSILVB／SSRT3 类 horizon 或 visibility bitmask 为依据，在同一几何分析中获得 AO、方向环境遮挡和 diffuse bounce。资料证明这种共同表示具有多个用途，本项目的 pass 融合和整帧收益仍需实测。[S09](https://arxiv.org/html/2301.11376v2)

- 初版 fixed sample count；完成对照后再加入分类和变率。

- 保留未命中、屏幕边界退出、厚度失败等原因，不能统一解释为无遮挡天空。

- AO 只调制缺少相应可见性的环境项；已经处理遮挡的 GI 不再乘同尺度 AO。

- diffuse 与 rough specular 可从相同方向 radiance 做不同积分；只有 irradiance RGB 时，不声称保留了任意镜面方向信息。

- 低阶方向基仅服务宽瓣。镜面瓣变窄时增加角分辨率或切换 SSR，并做连续权重过渡。

## 6.3 Radiance Cascades 实验后端

使用按屏幕可见表面布置的 probes 与世界／视空间距离区间；near interval 与 far interval 合并时处理 radiance 和 transmittance，而不是把多层颜色简单相加。参考 RC 原始工作，并将本实现的 screen-depth 插值规则独立记录。[S10](https://github.com/Raikiri/RadianceCascadesPaper/blob/main/RadianceCascades.tex)

建议第一组可配置实验：三层、probe stride 为 8／16／32 像素，方向数量为 16／64／256。每个 interval texel 暂用 RGBA16F 存 RGB radiance 与 transmittance；距离划分由场景米制参数指定。此配置是待测试起点，不是原论文推荐参数。

粗层 probe 位置由屏幕深度重建，跨 probe 合并必须检查深度、表面归属和方向一致性。方向用公共坐标基表示，不能把不同局部切线系中的同一个 bin 直接相加。对遮挡边界和缺失粗层样本保留置信度。

合并语义为 near.L + near.T × far.L，合并 T 为 near.T × far.T。此语义是有序区间传输；实际 probe 插值仍有偏差，需要专门测试。visibility bitmask 的遮挡距离不足时，contact shadow 继续使用专门查询。

## 6.4 直接光与阴影

首版采用 tiled／clustered light lists 与确定性 BRDF 求值。多灯场景后续比较 tile-level stochastic sampling；同一 tile 的候选共享不等于所有像素共用最终 shadow visibility。[S11](https://advances.realtimerendering.com/s2025/content/s2025_stb_lighting_v1.1_notes.pdf)

CSM、spot 和 point shadow 更新分别计数。动态 caster／light revision 变化需使受影响历史失效；屏幕 contact shadow 只承担指定范围，不替代所有远处阴影。

体积雾与表面可以共享灯光数据库和保守候选分桶，但不能直接共用被 opaque depth 范围裁剪后的最终灯表：照亮前方空气的灯可能根本不照亮可见表面。

## 6.5 多反弹反馈

多反弹作为独立开关，在单反弹正确后加入。反馈只包含适合传播的 diffuse outgoing，分别保存能量估计、history age 和置信度。灯光突然关闭、接收面显露、材质变化或几何移动时快速降低旧贡献。

不得对已经合成的 SceneColor 无限回灌。设置反射率合法范围、黑场不自发亮、恒定输入不持续增亮等回归测试；正反馈发散不能依靠每帧强裁剪掩盖。

## 6.6 有限增量输入的实现顺序

共享主屏方案跑通后，按单一变量增加信息，每项均提供 strict_screen 对照。

| 扩展 | 取得数据的方法 | 应计入的成本与验证 |
| - | - | - |
| Guard band | 保持显示区域相同投影与像素密度，扩大周边 G-buffer／source 覆盖 | 若宽高各扩大为 1.2 倍，覆盖像素约为 1.44 倍；额外 raster、direct、source／层级成本都计入，不只裁最终图 |
| 第二深度层 | 对高风险 tiles 做 depth peeling 或显式 second-layer raster，保存匹配材质／法线／source | 不只是增加 depth texture；第二层必须有可用辐射与身份，测试薄墙／遮挡显露以及绘制成本 |
| 辅助投影 | 更新少量固定／历史视图，按预算保留可见表面与辐射 | 记录视图数量、更新率、年龄、motion／material 失效；不能将失效图当静态真值 |
| Light-space／RSM | 利用显式光空间位置、法线与 reflected flux | 新增几何与辐射输入，不属于 strict_screen；要定义 flux→贡献的权重和可见性，不能直接当 screen radiance 贴图 |
| 环境／局部 probe | 在 miss 或低置信度处使用已登记的边界光照 | 标记 fallback 比例、更新成本和动态滞后；避免与已有 screen hit 重复加能量 |

选择性更新由屏幕重要性与历史置信度驱动。第二深度层和 guard band 只能覆盖它们实际新增的区域；每一层都保留 age／coverage，合并时采用明确的优先级或加权估计，不能将多视图的同一贡献重复相加。

# 7 重建与采样预算

## 7.1 共用导引 分开信号

公共 guides 包括 depth、normal、roughness、velocity、material class、coverage、lighting revision 与 camera state。GI、specular、fog 可共享 guides 和邻居分析，但保留自己的有效性与历史长度。

specular history 需要反射命中距离／命中稳定性；主表面 velocity 不足以解释反射内容运动。fog history 对应介质位置与灯光变化，也不能直接复用表面历史有效性。[S12](https://github.com/NVIDIA-RTX/NRD)

## 7.2 动态响应策略

初版测试 diffuse 4／8／16 帧、specular 2／4／8 帧、fog 0／4／8 帧的最大历史，固定配置导出。先提供 history-off 和空间滤波-only 模式，避免把可见性错误与历史拖影混在一起。

变化检测至少覆盖：相机显露、对象／材质变化、灯光开关、emission 变化、fog density 变化。使用同一份变化服务产生公共事件，再由各信号计算本地 confidence。

## 7.3 采样调度

共享 tile priority 由几何边界、信号方差、roughness、亮度变化和历史置信度构成。每个信号仍有独立采样密度。首次只支持固定的若干 rate，随后再引入活动列表和 indirect dispatch。

Post 对下一帧预算的反馈包括景深模糊范围、运动模糊范围、雾的有效遮蔽和低对比度区域。反馈需要保守下限，防止“少采样→看不见变化→继续少采样”的自锁；变化区域先恢复采样。

## 7.4 最终 AA 与输出顺序

先有短历史的信号重建，再做一次最终 TAA／TAAU；不能为了统一而直接删除必要的信号滤波，也不能把多个长历史无条件串联。曝光、jitter 和 reactive masks 由统一合同管理。每项后处理记录处于 scene-linear 还是 display-referred 域。

基础配置：transport resolve → opaque／fog／transparent composite → final temporal resolve → 可选 motion blur／DOF → Bloom → exposure 与 tone map／display transform → UI。可替换顺序必须作为单独配置验证，特别是半透明、DOF 与锐利反射。

# 8 雾系统与 UE FSSS 路线

## 8.1 已核实的信息与本项目实现的边界

UE 5.8 的 FSSS 全称是 Fog Screen Space Scattering，目标是近似参与介质的多次散射。官方将其列为实验功能，支持 Volumetric Fog 和 Local Fog Volumes，当前不包括 Volumetric Clouds 与 Heterogeneous Volumes。[S13](https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes?lang=en-US)

公开 API 提供 spread、scene-color scattering amount／power 和 blur control；其中 blur control 描述了把低 mip 的模糊结果注入较高 mip 的行为。这些信息不能确定完整 shader、核函数或精确合成次序。[S14](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Engine/UExponentialHeightFogComponent)

本项目实现名称为 FogScreenScattering，界面标注“参考 UE FSSS 目标的独立实现”。它与 SkinDiffusion、three.js Screen-Space Shadows、第三方 SSFS 插件均分别命名。

| 层级 | 负责的问题 | 不应由它代替的工作 |
| - | - | - |
| Medium field | 空间中的吸收、散射、发光及其变化 | 表面 G-buffer 不是空中介质场 |
| Fog lighting | 单次散射、灯光可见性、体积光束 | 不能仅由屏幕上的亮源形状推断光束 |
| Fog integration | 指定深度前的散射 S 与透射 T | 不能用一个最终雾颜色回答全部透明层深度 |
| FogScreenScattering | 在屏幕上近似散射造成的光分布与模糊 | 不声称已解出任意异构体积的多次传输 |
| Bloom | 镜头／成像风格中的高亮扩散 | 与介质散射分开取样、调参和验收 |

## 8.2 统一介质表示

每个介质给出非负 absorption、scattering 和 emission。基础版使用 RGB scattering source 与标量 extinction／transmittance；彩色吸收升级为 RGB transmittance，不能把三通道透射藏在一个 alpha 中。

基础介质参数可以用标量 sigma_t 与 RGB single-scattering albedo 表达，`sigma_s_rgb = sigma_t * albedo_rgb`，各分量在 [0,1]。用于 FSSS 门控的标量 sigma_s 取该 RGB 系数的固定亮度投影；它只用于艺术近似的强度，不取代 RGB scattering source。

```math
\sigma_t=\sigma_a+\sigma_s,\qquad
\omega=\sigma_s/\max(\sigma_t,\epsilon),\qquad
T(d)=\exp\left(-\int_0^d\sigma_t(s)\,ds\right)
```

高度雾可取 `sigma_t(y) = sigma_t0 * exp(-k * (y-h0))`。全局高度项、局部 sphere／box 与噪声体积先累加系数，再统一计算光照和积分。不同 phase anisotropy 的混合先采用 scattering-weighted 有效 g；这是近似，需要记录。

开启 froxel 模式时，局部雾统一进入介质网格，不再额外绘制一次已积分的雾球。UE 官方也区分独立局部雾合成与体素化到共同介质的模式。[S16](https://dev.epicgames.com/documentation/unreal-engine/local-fog-volumes-in-unreal-engine)

## 8.3 两个运行档位

**FogLite**：解析均匀／指数高度雾，提供每片元深度的 S、T；可使用低分辨率视线采样加入简单局部变化。适合先验证颜色、透明合成和 FSSS，不宣称具备完整阴影光束。

**FogVolume**：相机视锥中的 froxel 场，按深度分层，支持局部体积、共享 shadow atlas、点／聚光灯和体积阴影。默认起点为 `ceil(W/12) × ceil(H/12) × 48`；1080p 时为 160×90×48。XY 与 Z 均可配置，远距按对数或其他明确映射分配。

Froxel 是相机驱动的三维表示，与屏幕管线协同，但它包含显式介质和灯光信息，不等于只读取 opaque G-buffer。视锥体积统一 deferred／forward 雾和光照的工程路线可以参考 Wronski 的 SIGGRAPH 2014 资料。[S20](https://www.realtimerendering.com/advances/s2014/wronski/bwronski_volumetric_fog_siggraph2014.pdf)

## 8.4 雾的子管线

| 子阶段 | 输入 | 输出 |
| - | - | - |
| FogMedia | 高度参数、local volumes、density texture、相机 | sigma_t、sigma_s、emission、medium revision |
| FogLighting | 介质、保守灯表、shadow atlas、天空近似 | 每个 froxel 的 single-scattering source q |
| FogTemporal | 当前 q、上帧 q、世界位置、介质运动、变化事件 | 已验证的 source history |
| FogIntegrate | 系数、过滤后的 source、真实段长度 | 每个切片的前缀 FogPrefix(S,T) 与 tau_s |
| FogCompose | clear opaque、表面／天空终止深度、前缀 | OpaqueFogHDR、tau_t、tau_s、fog mask |
| FogScatterPyramid | OpaqueFogHDR、depth、tau_t／tau_s、coverage | 有边界权重的多尺度 radiance |
| FogScatterResolve | 层级、spread、strength、有效性 | FogScatteredOpaqueHDR |

单段积分使用下面的稳健形式。q 是每单位世界距离的辐亮度源项，包含 phase-weighted incident lighting 与 medium emission；光源可见性来自明确的 shadow 查询。

```math
q=\sigma_s\int_\Omega p_g(\omega_i,\omega_o)L_i(\omega_i)V_i\,d\omega_i+j_e
```

散射系数与入射辐射按通道相乘。离散灯光按其灯型近似该积分；j_e 是单位世界距离的介质发光源项，不是普通表面的 emission color。无散射、无介质发光时 q=0。

```math
\Delta T=\exp(-\sigma_t\Delta s),\qquad
\Delta S=q\frac{1-\Delta T}{\sigma_t}
```

```math
S_{k+1}=S_k+T_k\Delta S,\qquad T_{k+1}=T_k\Delta T
```

当 sigma_t 接近零时，使用 `DeltaS = q * DeltaS_world` 的极限；代码中将段长命名为 `segmentLengthMeters`，避免与散射增量混淆。段长是视线的真实距离，不能直接取 view-Z 切片厚度，否则广角画面边缘的雾会偏淡。

同一区间已经积分的高度雾不能再次叠加。Froxel 距离之外的解析远雾作为后方独立区间，按 `(Snear + Tnear * Sfar, Tnear * Tfar)` 合并。透明片元用自己的深度查询同一前缀。

## 8.5 FogScreenScattering A 工程验证版本

第一版使用 optical depth 驱动的归一化多尺度过滤；它是本方案的稳定视觉近似，不是已核实的 UE 公式。

```math
I_0(p)=T(p)C_{\rm opaque}(p)+S(p),\qquad
\tau_t(p)=-\ln\max(T(p),\epsilon),\qquad
\tau_s(p)=\int_0^{d(p)}\sigma_s(s)\,ds
```

```math
N(p)=\sum_q K(p,q)W(p,q)I_0(q),\qquad D(p)=\sum_q K(p,q)W(p,q)
```

```math
B(p)=\begin{cases}N(p)/D(p)&D(p)>\epsilon\\I_0(p)&D(p)\le\epsilon\end{cases}
```

```math
a(p)=\operatorname{clamp}\left(s[1-e^{-\tau_s(p)}]^\gamma,0,1\right),\quad\gamma>0,\qquad
I_{\rm out}(p)=[1-a(p)]I_0(p)+a(p)B(p)
```

K、W 均非负。K 决定多尺度扩散，W 包含深度、介质相容性与边界置信度。若权重和不大于 epsilon，B 直接回退 I0；常量图像应保持常量。这个不变量不等同于空间变化散射核下的全局能量守恒。

总 extinction 不能确定散射比例，所以强度由 tau_s 门控，tau_t 用于透射与边界判断。纯吸收介质 sigma_s=0 时，FSSS 不产生模糊。基础实现保留一份当前帧 R32F tau_s 前缀或等价深度查询，不需要为它单独增加长历史；它的容量纳入资源表。

实现从宽高各 1/4 的 radiance 开始，生成 4–6 级层级，再逐级重建。下采样和重建都需要 guides；不能先全局混色，最后才用一个 depth mask 试图消除已经发生的泄漏。近处清晰前景要抑制后方雾光渗入；雾中物体的合理扩散也不能被硬深度阈值全部切断。

| 参数 | 语义与初版规则 |
| - | - |
| strength | 参与屏幕重分布的比例；0 时精确回到 single scattering |
| spread | 可配置角宽／归一化屏幕宽度，转换成各 mip 的 texel 半径；不同分辨率一致 |
| opticalDepthPower | 散射光学厚度的混合曲线 gamma；必须大于 0 |
| mipMix | 不同尺度的贡献；归一化，避免层数变化产生增亮 |
| depthReject／mediumReject | 遮挡与介质边界权重；独立 debug 输出 |
| maxScreenRadius | 性能与边界控制；报告中保存实际值 |

FSSS 不使用 Bloom 的亮度阈值。二者可共享 blur shader、资源池和调度代码；由于输入时机、阈值、核与遮挡规则不同，默认不共享同一份金字塔内容。

第一版不为 FSSS 再加独立长历史；依靠稳定的雾源、过滤与最终 AA。若需要 FSSS history，单独测试它是否放大快速光源与雾运动的拖影。

## 8.6 FogScreenScattering B 论文导向版本

Elek、Ritschel、Seidel 的 2013 工作直接研究图像／深度输入下的介质散射，使用物理启发的点扩散函数、MIP 层级与各向异性过滤。可据此推导与距离、吸收和散射相关的核，而非只靠艺术半径。[S17](https://elek.pub/research.html) [S18](https://elek.pub/projects/CGA2013/Elek2013.pdf)

Iser 的 2018 CESCG 工作进一步探索可解析积分的准非均匀介质。该资料属于学生会议的非同行评审论文，适合作为实验方向与公式线索。[S19](https://elek.pub/projects/CESCG2018/Iser2018.pdf)

B 版本要明确分离未散射透射与需要重分布的辐射，说明与 froxel q 的来源划分，并在均匀介质上对照离线参考。当前不把 A 版的视觉公式等同于物理多次散射，也不承诺 B 版已解决屏幕外能量输入。

## 8.7 动态与统一调度的约束

Fog source history 使用 froxel 世界位置重投影，移动介质用自身速度或局部失效区域；表面 motion 不能直接代表空气运动。灯光开关、闪光与 medium revision 改变时减少对应区域的历史。UE 的体积雾文档也明确指出快速灯光在时域重投影下可能产生拖影。[S15](https://dev.epicgames.com/documentation/unreal-engine/volumetric-fog-in-unreal-engine)

如果 history 保存已经乘过 phase 的 q，还要验证当前与历史观察方向的差异，尤其在 g 较大时降低不匹配历史。后续也可保存可重新评价 phase 的照明表示，再用当前视角生成 q。

Fog 的 light list 按三维视锥或保守介质深度建立，不能复用只覆盖 opaque min/max depth 的灯表。Surface GI probes 位于表面，默认不作为任意 froxel 的 irradiance；若引入间接体积光，需要额外的空间插值与可见性定义。

基础体积阴影来自几何 shadow maps。异构密度沿“灯→介质点”路径的自遮蔽是独立扩展，需要 light-space density integration 或低频体积阴影，不能与几何阴影混为一项。

## 8.8 FSSS 的覆盖范围

默认顺序为 opaque fog → FSSS → transparent forward。透明物按深度正确雾化，但其颜色还没有完整参与 FSSS 扩散。要让透明霓虹和粒子成为散射源，增加代表深度、coverage、reactive mask 或单独 emission source buffer；这是 M4 的独立开关。

反射也有额外路径：“反射面→命中表面”的介质不能由最终的相机视线雾自动补齐。高质量档可根据 SSR hit distance 积分该段介质，再与“相机→反射面”的 fog 合成；不能无条件用主视线前缀替代反射方向积分。

# 9 透明 高级材质与完整合成

## 9.1 Alpha 与 additive 的雾公式

采用 premultiplied alpha。透明表面在深度 z 的未雾化预乘颜色为 `Ct_pm = alpha * Ct`，相机空间已雾化背景为 Cbg：

```math
C_{\rm src}^{pm}=T(z)C_t^{pm}+\alpha S(z),\qquad
C_{\rm out}=C_{\rm src}^{pm}+(1-\alpha)C_{\rm bg}
```

这对应覆盖率模型。在 FSSS 关闭的单次散射基线下，保证 alpha=0 不改变背景，alpha=1 与同位置 opaque fog 一致。FSSS 开启后，首版透明表面没有经历相同的屏幕散射，不要求切换 opaque／transparent 后最终图完全相同。Additive 粒子只加 `T(z) * emission`，不重复添加 S；否则每增加一层粒子就会凭空增加前景雾。

M3 基线采用独立预乘 alpha 累积并针对 1x 线性 opaque 深度做遮挡剔除。复杂多层半透明与粒子**明确不实现 Weighted Blended OIT（WOIT）、MBOIT 或 WBOIT**（避免经验深度权重失序、多层高不透明度穿透、相机平移频率振铃以及 `float32-blendable`／ROV 硬件限制），唯一 OIT 方案只实现 **[AVBOIT（Adaptive Voxel-Based Order-Independent Transparency，Michał Drobot, SIGGRAPH 2025）](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf)** [S32]；透明材质通过 registry 声明 coverage、additive、thin transmission 或 refractive path。

### 9.1.1 AVBOIT 子管线与 WebGPU 实现规范

AVBOIT 与本项目体积雾 Froxel 思想同源，将半透明几何与粒子的遮挡关系转化为相机视锥体素内的对数消光积分，兼具**深度复杂度不变性（Depth-Complexity Invariance）**与**平移不变性（Shift Invariance）**：

1. **包围盒占用标记与自适应 1D Depth Warp LUT**：收集可见半透明网格与粒子发射器的视空间深度范围，在高分辨率虚拟对数深度网格（如 1024–8192 虚拟切片）中标记 Z 占用，并在 GPU 侧通过前缀和将非空切片紧凑映射到固定物理切片预算（默认 128 层；若占用超出物理切片数则在 GPU 侧迭代折半虚拟分辨率重参数化，全程零 CPU readback），生成标记了连续区间起止位的 **1D Depth Warp LUT**（防止跨空白区间错误线性插值）；同时维护低分辨率 XY×Z 占用位掩码供 Clear 与积分阶段跳过空白体素。
2. **打包 `u32` 原子消光体素化（Extinction Splatting）**：默认在 `1/8` 屏幕分辨率 × `128` 物理切片的 `storage, read_write` `array<atomic<u32>>` 缓冲中执行。片元将透射率转为非负消光 $\tau = -\ln(1 - \alpha)$ 并按切片小数位置线性拆分写入 `Z` 与 `Z+1`（`atomicAdd`）：单色粒子／烟雾按 `8|8|8|8` 打包 4 个切片，彩色玻璃／网格按 `10|10|10` 打包 RGB 三通道（留 2 bit 吸收进位），并通过 `atomicMin` 记录每条视线首个饱和溢出切片深度 `overflowMinDepth`（避免自旋锁 CAS 开销）。
3. **视线消光前缀积分与零透射率提前剔除（Zero-Transmittance Early-Out）**：Compute Pass 沿视线遍历非空物理切片累加单色与 RGB 消光，输出 3D 透射率积分纹理；一旦消光饱和或到达 `overflowMinDepth` 即提前终止并记录 `zeroTransmittanceDepth`。对完全消光的 `16×16` 屏幕块可选通过 `drawIndirect` 绘制深度遮挡片元写入深度／Hi-Z，提前剔除浓烟后方被完全遮蔽的半透明绘制。
4. **任意顺序透明累积与体积雾协同**：半透明网格与 GPU 粒子无需 CPU／GPU 排序，光栅化时经 1D Depth Warp LUT 三线性采样 3D 透射率积分（施加 `-2.0` 切片偏移消除平面自遮挡），同时查询 `FogPrefix(S, T)` 完成片元深度雾化，将颜色、归一化权重及可选透明 motion／折射扰动／DOF 光学深度按透射率积分加权累加，最终在 Resolve 阶段与 `FoggedHDR` 合成。

## 9.2 玻璃 水与折射

保留 ClearOpaqueHDR 和 OpaqueDepth snapshot，屏幕 refraction 先计算命中和路径，再决定吸收与雾化。不能采样已经 fogged 的背景，再对整个样本重复应用 camera→glass 的 fog。

第一版使用薄玻璃／单次折射近似，表面自带 thickness 与 absorption；水面增加 Fresnel、流动法线、吸收深度和 SSR。多层折射、自反射、屏幕外背景均输出 coverage／confidence，选择已登记的 fallback。

SSR 使用独立 ReflectionSourceHDR，包括当前已重建 diffuse GI 和 direct specular；这保留了镜中金属与高光的基本表现，但命中点的 specular 仍是相机方向近似。后续比较命中点重新着色或额外反射输入。ReflectionSourceHDR 不含当前／前帧 SSR，不回灌 diffuse GI；多次镜面互反射作为另一个实验，不能无意形成反馈环。

## 9.3 高级表面材质

材质适配器把 glTF 表达转换成公共 MaterialRecord，并声明所需 lobe、coverage、normal、thickness、motion 和扩展参数。基础 MRT 只保留每像素最常用参数；额外参数由小范围 material index 访问表，或使用明确的扩展 pass。纹理槽与采样器数量按实际 WebGPU limits 设计。

SkinDiffusion 对 diffuse irradiance／radiance 做 profile-based diffusion，保留 specular，不跨 material profile 混合；在无雾的 opaque 合成前完成。薄耳透射、背光和厚度属于额外输入；A Beautiful Game 的 glTF 转换没有保留原模型全部 SSS，不能把它当作皮肤参考。[S23](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ABeautifulGame/README.md)

Clearcoat、sheen、anisotropy 与 iridescence 先保证材质参考正确，再接各自的间接光 lobe。方向表示角分辨率不足时降低质量等级并显式显示，不能假设 RGB irradiance 能恢复所有 lobes。

## 9.4 天空 环境与天气

固定 HDRI 是 M1 的稳定边界条件；动态天空、太阳方向与天气后接。天空 diffuse、specular 和可见背景分开，记录是否参与 GI miss fallback。strict_screen 的 GI miss 保持零；展示档的 IBL／probe 不与严格结果混报。

雨雪粒子、湿材质、积水和局部雾由共享天气时钟驱动，材质和介质变化发送 revision。雨滴镜头效果、眩光、色差、颗粒等放在输出端，明确是否影响质量评价，默认在数值对照中关闭。

## 9.5 后处理协同

曝光直方图、Bloom、调色、暗角和最终合成可以共享遍历或融合，但要保留独立 debug 输出。DOF 与 motion blur 可向下一帧采样调度提供重要性；首版先验证固定采样，避免同时改变多个研究变量。

UI 在最终 display transform 后绘制。Debug buffer 不套普通 tone mapping，按其物理或数值语义可视化。关闭 Bloom／FSSS／曝光变化不应改变雾前的 GI SourceRadiance；这是一项自动回归不变量。

# 10 内存 资源生命周期与性能预算

## 10.1 资源策略

FrameGraph 按读写依赖、分辨率、格式、usage 和生命周期分配纹理。短期 scratch 可以在生命周期不重叠时复用；跨帧 history、opaque snapshot 和查询回读资源不得被提前覆盖。

WebGPU 同一纹理子资源的读写与 usage scope 需要验证。默认 ping-pong；优化原地操作前提供独立证明和验证用例。实际显式资源别名能力受 WebGPU API 限制，本方案首先复用相同兼容纹理对象，不假定原生引擎式任意内存 aliasing。

资源登记表记录 `name / width / height / depthOrLayers / format / mipLevels / sampleCount / usage / historyCount / owner / lifetime`。导出的 bytes 是按描述符估算的资源占用，不称为包含浏览器和驱动开销的真实 VRAM 峰值。

## 10.2 1080p 容量示例

下列按 1920×1080、MiB=2^20 bytes 计算，不含驱动对齐、纹理资产、几何、shadow atlas 与隐藏实现开销。

| 资源 | 估算容量 | 含义 |
| - | -: | - |
| 基线 G-buffer＋depth | 55.37 MiB | 28 个物理 bytes/pixel |
| 一张全分辨率 RGBA16F | 15.82 MiB | 一对 ping-pong 为 31.64 MiB |
| 全分辨率 R32F 完整 mip 链 | 约 10.55 MiB | 近似 4/3 base；实际按每级尺寸取整 |
| 宽高各 1/2 的 RGBA16F 完整链 | 约 5.27 MiB | 可见性边界 guides 另计 |
| 宽高各 1/4 的 RGBA16F 完整链 | 约 1.32 MiB | 两份约 2.64 MiB |
| 160×90×48 的 RGBA16F froxel | 5.27 MiB／份 | 三份约 15.82 MiB；每个 history 另加一份 |
| 160×90×48 的 R32F tau_s 前缀 | 2.64 MiB | 当前帧场；如只为 opaque 生成二维值，可另测省内存版本 |
| 240×135×64 的 RGBA16F froxel | 15.82 MiB／份 | 提高 XY、Z 会很快放大体积成本 |
| 三层 RC interval 数据 | 约 11.92 MiB／份 | strides 8/16/32、directions 16/64/256，逐层 ceil |
| 上述 RC 双缓冲 | 约 23.85 MiB | 尚未包括 guides、调度、最终输出与历史 |
| 240×135×128 的 AVBOIT 体素与积分 LUT | 约 33.6 MiB（全彩色峰值） | 1080p 1/8 分辨率：打包标量消光约 3.96 MiB＋打包 RGB 消光约 15.82 MiB＋RGBA8 透射率积分约 15.82 MiB（消光缓冲积分后即可瞬态复用；仅单色模式约 19.8 MiB） |

首个桌面配置将渲染器可枚举的 render targets／signal histories 预算暂设为 256 MiB；纹理、几何、shadow atlas 单列。若超预算，先从重复 full-resolution HDR、副本、历史数量和 froxel 网格入手，而不是只压缩一个 GI buffer。

## 10.3 性能目标与起始预算

建议先选择一台明确命名的桌面设备，以 1920×1080 内部渲染、60 Hz 呈现为目标。16.67 ms 是整帧节奏；先给 GPU 稳态 P95 设 12 ms 内部目标，以留出波动空间。移动／集显另测 1280×720、30 Hz 档，不从桌面结果推导保证。

| 逻辑工作 | 起始 GPU 预算 |
| - | -: |
| 动画相关 GPU 工作／culling | 0.4 ms |
| shadow updates | 1.2 ms |
| G-buffer | 1.0 ms |
| hierarchy／classification | 0.4 ms |
| direct lighting | 0.8 ms |
| shared GI／AO 与重建 | 2.2 ms |
| sharp SSR 与重建 | 1.0 ms |
| fog field／lighting／integration | 1.0 ms |
| FSSS | 0.5 ms |
| transparency | 0.6 ms |
| AA／upscale／post | 1.2 ms |
| 机动余量 | 1.7 ms |
| 合计 | 12.0 ms |

这些数值只是任务分配与性能报警的起点，没有对应本 demo 的测量依据。实际验收使用整帧与每项 P50／P95／P99；部分 pass 融合后仍要能报告逻辑组成本。

建议提供三档固定 preset：低档 720p＋FogLite＋较少角样本；中档 1080p＋半分辨率 GI／SSR＋160×90×48 fog；高档增加方向、history validation 与辅助输入。各档最终字段必须完整展开到配置，不能只保存一个“Medium”名称。

## 10.4 避免无效优化结论

固定 ray count 不等于固定 GPU 时间：命中距离、分支、带宽与 occupancy 均会变化。屏幕处理也不天然随场景复杂度完全不变，因为 G-buffer、阴影、透明和资产仍随场景变化。

优化优先级为：消除重复来源和 full-resolution 往返 → 降低不必要精度／副本 → 共享层级与 guides → 合理采样／重建 → 根据测量决定 kernel fusion、f16 或 subgroup 优化。优化后重复同一回放与质量检查。

# 11 开放测试资产与场景构建

## 11.1 首批四个代表场景

| 场景 | 使用目的 | 接入与改造 | 逐资产许可 |
| - | - | - | - |
| Fox＋程序化走廊 | 骨骼、动态遮挡、GI 响应、接触阴影、历史验证 | 原生 GLB；1／16／64 个角色档位；红绿墙、移动灯和薄遮挡物 | 模型 CC0；rig／animation 与 glTF conversion 为 CC-BY 4.0，保留各方署名 [S21](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Fox/README.md) |
| Blender Classroom | 窗光、室内间接光、椅腿、遮挡显露、光束与局部雾 | 官方 .blend 转 glTF；统一 PBR 材质、灯光和米制尺度；保留质量／Web 两版 | 官方 demo 标 CC0，作者 Christophe Seux [S22](https://www.blender.org/download/demo-files/) |
| A Beautiful Game | 粗糙／光滑反射、玻璃、transmission、volume、材质完整性 | 原生 GLB；单独动画棋子；加可控光源与雾层 | 原模型与该 glTF 转换均 CC-BY 4.0 [S23](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ABeautifulGame/README.md) |
| ORCA Bistro | 重场景、室内外跨度、复杂遮挡、湿地反射、长视距 | 官方 FBX／Falcor scene 转 glTF；室内、室外分别做 profile | ORCA 官方 CC-BY 4.0 [S24](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) |

Fox 的动画可用于 Survey／Walk／Run 回放；另加“两只 Fox 共享材质但骨架相位不同”的专门 motion 用例。A Beautiful Game 的 baked AO 贴图独立开关，不能与实时 AO 在相同尺度反复相乘。[S21](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Fox/README.md) [S23](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ABeautifulGame/README.md)

这些是开放许可资产，不意味着仓库内全部模型都使用同一许可。Khronos 当前 Sponza 的模型许可证为 Cryengine Limited License，metadata 才是 CC-BY 4.0，因此不把该版本作为默认可分发包。[S25](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Sponza/LICENSE.md)

## 11.2 材质与形变小资产

| 资产 | 用途 | 许可 |
| - | - | - |
| TransmissionTest | transmission、alpha、metallic、roughness 组合 | CC0-1.0 [S26](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/TransmissionTest/README.md) |
| ClearCoatTest | 清漆独立法线与粗糙度、局部 coating | CC-BY 4.0 [S27](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ClearCoatTest/README.md) |
| MorphStressTest | position／normal morph、前帧形变与历史 | CC-BY 4.0 [S28](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/MorphStressTest/README.md) |

不为首版寻找复杂皮肤模型；先使用程序化薄片、耳形曲面和多材质边界测试 SkinDiffusion。后续加入具体角色时重新记录其来源、许可与适配范围。

## 11.3 Asset cooking 流程

1. 保存源 URL、版本／commit、压缩包 SHA-256、原许可与作者署名。

2. 将单位、轴向、相机和灯光统一；移除重复／未使用资源，保留命名映射。

3. 将材质转换成共同 PBR 子集；程序化纹理可以烘焙，禁止把原场景 GI 烘进 baseColor 后仍标记全动态。

4. 分别生成 quality 与 web 变体；记录三角形、材质、纹理、geometry、transfer 的字节统计。

5. KTX2 压缩与 meshopt／Draco 由固定工具版本产生；针对 adapter 选择受支持的纹理格式。

6. 输出 GLB／外置纹理、scene manifest、camera replay、attribution 文件和转换日志。

7. 在最小 glTF viewer 与本管线的 direct-only 模式分别检查材质、法线、透明和动画，再加入 GI。

资产与 decoder 可由同一静态服务器提供，避免把第三方 CDN 的网络、CORS 或版本变化混入 benchmark。只有在开发 SharedArrayBuffer／worker 路径确实需要时设置跨源隔离；它不被当作提高 GPU 时间戳精度的方法。

## 11.4 Web 变体预算

以下是派生资产目标，不是原场景的测量值。

| 档位 | 可见三角形目标 | 常规纹理尺寸 | 初次传输目标 | 默认行为 |
| - | -: | - | -: | - |
| 轻量 | ≤100k | 512–1k | ≤10 MB | 默认进入 Fox／程序化房间 |
| 中等 | 300k–800k | 1k–2k | 30–80 MB | 用户选择 Classroom／棋盘 |
| 重场景 | 1M–3M | 1k–2k，少量 4k | 100–250 MB | 显示资源大小后主动加载 Bistro |

A/B 必须使用同一资产变体、LOD 与纹理版本；下载压缩大小不能代替 GPU texture memory。重资产与纹理解码速度单独报告，不计入稳态渲染加速。

# 12 程序化测试矩阵

所有小场景采用米、固定随机种子和可序列化轨迹；每个都有静态截图点、动态回放、单信号 debug 和候选参考。场景 ID 使用 T 前缀，避免与里程碑 M 混淆。

| ID | 布置与变化 | 必须检查的结果 |
| - | - | - |
| T01 色彩反弹盒 | 4×4×3 m 房间、红绿墙、白地板、非金属球；移动白光／发光板 | 单反弹颜色传递；direct／indirect 分离；AO 不重复；纯金属不产生 Lambert diffuse |
| T02 薄墙与栅栏 | 厚度 0.01／0.05／0.20 m，细杆、孔洞、单双面 | thickness 漏光、contact shadow 宽度、第二深度层的真实贡献 |
| T03 屏外与遮蔽 | 发光物离开视口，再被墙挡住；平移和切镜 | cold／warm 历史、strict／guard-band／deep-layer 的覆盖差异；miss 不伪装成天空 |
| T04 反射材质梯度 | roughness 0.05–1、metallic 0／1、clearcoat、法线贴图 | rough／sharp 过渡、镜中金属、hit 跳变、视口边缘置信度、SSR source 是否完整 |
| T05 多灯扩展 | 1／16／64／256 个 point／spot，确定性轨道和开关 | light-list 溢出、CPU／GPU 扩展、shadow 更新量、阶跃响应 |
| T06 相机与网格变化 | 快转、平移、cut、FOV 跳变、resize、render scale 改变 | jitter／motion 一致、历史 reset、显露恢复、资源重建 |
| T07 动态几何 | 两只独立骨架 Fox 共材质、实例、morph；暂停与恢复 | 每对象前帧状态、velocity 符号与尺度、动画轮廓拖影 |
| T08 Alpha 与植被 | 程序化细叶、栅栏、风摆、cutoff 扫描 | G-buffer／shadow cutoff 一致、薄几何命中、coverage reactive |
| T09 透明阶梯与 AVBOIT | 多深度高不透明重叠卡、彩色玻璃＋后方烟雾、additive 粒子、薄玻璃、移动水面 | AVBOIT 深度复杂度不变性（3+ 层不穿透）、平移无振铃、`-2.0` 切片偏移无自遮挡、alpha 端点与雾不重复合成 |
| T10 解析雾 | 已知距离白卡、均匀吸收、指数高度雾、广角 | Beer–Lambert、零雾恒等、T 单调与范围、真实 ray length |
| T11 FSSS 轮廓 | 远处霓虹／窗、近处黑柱、雾深扫描、移动光源 | 前景泄漏、常量保持、无雾时归零、FSSS 与 Bloom 分开贡献 |
| T12 局部介质与光束 | 重叠 sphere／box、窗口栅栏、屏外 spot、雾体移动 | 创建顺序无关、只积分一次、屏外灯产生正确光束、medium history 失效 |
| T13 皮肤与材质边界 | 薄耳曲面、不同 profile、背光、粗糙 specular | diffuse diffusion 不污染 specular、不跨 profile 串色、厚度近似可见 |
| T14 后处理反馈隔离 | 同场景切换 Bloom／FSSS／DOF／MB／曝光 | 未雾化 SourceRadiance 不变；多反弹黑场不自激；没有多次 output transform |
| T15 恒定场与能量 | 全黑、常量 HDR、白墙、关闭所有灯、合法反射率扫描 | 无 NaN／Inf／负能量；无反馈增亮；过滤常量不变；关灯衰减 |
| T16 运行恢复 | 场景切换、tab 暂停恢复、device lost 模拟／重建 | 丢弃不匹配历史、资源释放、重建失败明确显示、不悄悄混入 WebGL 结果 |

T10 的候选门槛：当 reference T≥0.1 时相对误差≤1%，更低时绝对误差≤0.001；先对均匀介质验证，再评估高度与低分辨率网格误差。门槛是项目建议，必要时按格式精度记录调整理由。

数值不变量优先于任意的“美观分数”：T 在 [0,1] 且沿非负介质路径不增；零密度时 Iout=Iin；纯吸收、无介质发光时 FSSS 不模糊；alpha=0 不改背景；FSSS 关闭时检查 alpha=1 与 opaque 的一致性；常量过滤在浮点精度容差内不变。视觉泄漏、残影宽度和感知评分在 M1 基线建立后冻结阈值。

# 13 Benchmark 与参考图协议

## 13.1 四组对照

| 配置 | 与上一组的区别 | 可得出的结论 |
| - | - | - |
| A Independent | AO、SSGI、SSR、contact、fog 各自拥有基础数据和重建 | 独立组合的整帧成本与质量 |
| B Shared infrastructure | 保持同类 estimator，复用 G-buffer、Hi-Z、classification、guides、资源生命周期 | 基础设施共享的净收益 |
| C Shared representation | 进一步共用方向可见性／radiance、采样预算与协同重建 | 共享表示带来的质量／时间变化 |
| D Expanded inputs | 加 guard band、deep layer、额外投影或 probe fallback | 新信息的覆盖收益与额外成本 |

three.js 内置效果构成便利的工程 baseline，但若算法本身不同，就不能把与自研实现的全部差异归因于“统一”。至少保留一对同 estimator 的 A/B；C 的算法变化清单单独导出。

A、B、C 固定相同资产、灯光、shadow maps、输入覆盖、内部尺寸、曝光与输出处理。D 报告额外几何／光空间绘制、内存和更新时间。Presentation 作为独立最终体验列，不替代这些对照。

同时画两类 Pareto 对照：同等质量下的整帧 GPU／CPU；同等预算下的空间与动态质量。相同 ray／sample 数只是诊断，不是唯一公平标准。初始研究目标可设为同质量下 P95 整帧 GPU 改善≥15%，但这是待验证目标，不能预先宣称达到。

## 13.2 两种参考

**Screen oracle**：同样 G-buffer／source 输入、同样 miss policy 的高采样或确定性屏幕算法。用于分离采样、重建与表示压缩误差；高采样本身仍需检查收敛和 estimator 偏差。

**Scene reference**：规范化共同材质、灯光与几何的离线路径追踪。可用 Blender Cycles 生成线性 HDR，并通过两组独立采样结果的差异判断收敛。不能直接拿 Classroom 原始复杂 shader graph 与简化 glTF 材质做逐像素归因。

FSSS-A 是明确的视觉近似；先验收不变量、遮挡、动态响应和单次散射，不把它与任意多次体积路径追踪差异都视为实现 bug。FSSS-B 只有在介质参数和假设一致时做物理对照。

## 13.3 固定回放

| 参数 | 初始设置 |
| - | - |
| simulationRate | 60 Hz；simulationTime=frameIndex/60 |
| seed | 36449，即 0x8E61 |
| warmup | 资源／pipeline 准备完成后 120 帧 |
| history pre-roll | 独立 reset 后，固定回放 frame 0–119；两种历史模式使用相同场景演进 |
| measureStartFrame | replay frame 120；测量索引从 0 另行计数 |
| captureFrames | 600；长动态序列 1200 |
| repeats | 3 |
| ordering | ABBA 或固定 seed 随机顺序 |
| camera／light／animation | 同一序列化 replay，不能由实际 rAF 间隔驱动 |
| historyStart | cold 与 warm 分别测量 |
| dynamic resolution | 主对比关闭；另开专项 |

每个运行保存 camera transform／FOV／near-far、light states、动画 clip／phase、jitter sequence、曝光和实验参数。灯光阶跃测试在测量帧 120 开灯、240 关灯；标记“测量帧”与全局 simulation frame，避免预热使事件错位。

资源／pipeline 预热与 history pre-roll 分开。每次配置运行先清空上一配置状态，再按固定 replay 生成 pre-roll；warm 保留生成的效果历史，cold 在正式测量前清空所有效果历史。两者从相同 replay frame、相同相机／灯光／动画／jitter 状态开始；刚体／骨骼的前帧运动状态保持对应 replay frame 119，不能因为清空图像历史而产生假运动。Cold 的恢复过程保留在质量／动态报告中，不能先累积数十帧再声称是 cold。

固定回放保证场景和采样序列一致，不保证跨 GPU 浮点结果逐位一致。shader 编译、首次资源加载、decoder 启动属于 cold-start 报告。纹理截图／readback 与 timing 运行分开；计时期间不要每帧截图。

## 13.4 GPU CPU 与呈现分别测量

WebGPU timestamp-query 是可选能力。原生路径使用 pass timestampWrites／resolveQuerySet；时间戳返回纳秒单位，但精度可以降低，计数器也可能重置。丢弃异常差值并记录有效样本数，不从单位推断精度。[S29](https://gpuweb.github.io/gpuweb/#timestamp)

three 路径通过固定版本的 backend timing／inspector 适配。当前公开 API 包括 hasTimestamp、getTimestamp、getTimestampFrames、resolveTimestampsAsync；M0 必须验证 logical pass ID、query、frame ID 的对应关系。[S30](https://threejs.org/docs/pages/Backend.html)

| 数值 | 来源 | 不可以替代什么 |
| - | - | - |
| CPU encode／submit ms | performance.now 包围 JS 编码与提交 | GPU pass time |
| GPU group／frame ms | 已完成帧的 timestamp query | VSync 后的用户呈现间隔 |
| presentation interval | 相邻 rAF／可用呈现观察 | 纯 GPU 执行时间 |
| queue completion | onSubmittedWorkDone 等批次完成状态 | 单个 pass 的 timestamp |

采用多帧 query／readback ring，异步消费已完成结果，不每帧等待 GPU。没有 timestamp-query 时 GPU ms 显示 N/A，仍报告 CPU、呈现与质量。相邻逻辑区间包含的空隙需明确；整帧区间与各组和不强求数值完全一致。

## 13.5 指标与导出内容

| 维度 | 指标 |
| - | - |
| 空间误差 | 线性 HDR 的相对误差／SMAPE；固定 tone map 后 SSIM；GI 分量与最终图分开 |
| 间接能量 | 固定 ROI 平均值、色偏、被遮区域漏光、纯金属 diffuse 检查 |
| 动态 | 新稳态 90%／95% 响应帧数、disocclusion 恢复、残影宽度、错误历史像素 |
| 反射 | hit／miss 原因、fallback 占比、粗糙度过渡、反射内容运动 |
| Fog／FSSS | T 误差／单调性、边缘泄漏、扩散响应、密度／灯光突变历史 |
| 成本 | 整帧与逻辑组 CPU／GPU P50、P95、P99；呈现间隔与掉帧 |
| 内存 | 枚举资源按描述符估算；纹理／几何／渲染目标分别记录 |
| 环境 | 浏览器 build、OS、可获取 GPU／driver、实际 backend、device features／limits、three revision |

线性图导出为 Float32 数据加 dimensions／channel／colorspace 元数据，或明确的 EXR 编码；显示 PNG 保存固定曝光和 transform。任一相对误差指标都写明 dark-region epsilon，避免黑场比值失真。图像度量同时保留全图与特定问题 mask；不能删掉屏外或遮蔽错误后只报“好看区域”。

建议结果包目录为 `run.json`、`frames.csv`、`pass_stats.csv`、`resource_estimates.json`、`config.json`、`scene_manifest.json`、`captures/`。缺少能力的数据使用 null／N/A，不填零；所有收益结论附设备、尺寸、输入模式与配置哈希。

# 14 Web Demo 的操作与展示

## 14.1 默认进入的最小完整场景

默认启动程序化测试房间：红绿墙、白色粗糙物体、金属球、移动发光板、一只 Fox、透明薄板、局部雾盒和前景柱。每个对象的作用可在 Inspector 中显示；重场景由用户另行加载。

首页显示实际后端、内部／输出尺寸、当前模式和实验状态。提供三个预设视角：颜色反弹、镜中金属、雾中霓虹。进入 benchmark 后锁定相机、时钟、曝光和尺寸。

## 14.2 对照方式

- 分屏／拖动分界线查看 A/B，同一相机、灯光和 simulation frame。

- 相同视图快速切换 Independent、Shared infrastructure、Shared representation 与 Expanded inputs。

- 同步播放、暂停、单步；历史清空与 warm-up 按钮分开。

- GI、AO、SSR、contact、fog、FSSS、Bloom、TAA 均可单独开关；改变会影响历史的参数自动 reset 并显示原因。

- Fog 控件分别提供 extinction、albedo、phase g、density shape、single scattering、FSSS strength／spread；Bloom 独立。

- 配置以 URL hash 或 JSON 导入／导出；完整 replay 和资产 hash 在结果包中保存。

视觉分屏允许同时运行两套 pipeline，但计时对比必须分别运行，避免双倍工作、资源竞争与显示分辨率差异。实时 UI 的平均时间仅用于导航；正式报告来自固定回放。

## 14.3 Debug 视图

| 类别 | 必备视图 |
| - | - |
| Geometry | linear depth、normal、roughness、metallic、material class、coverage、motion |
| Transport | SourceRadiance、AO、indirect irradiance、方向覆盖、confidence、miss reason |
| Reflection | ReflectionSourceHDR、hit UV／distance、rough／sharp 权重、fallback 比例 |
| Temporal | history age、reprojection UV、rejection reason、reactive、variance |
| Fog | sigma_t、sigma_s／albedo、q、S、T、tau_s、froxel slice、shadow contribution |
| FSSS | 各 mip、weight sum、scatter blend、FSSS 增量、边界抑制 |
| Cost | pass timings、resolution、sample rate、light count、资源容量估算 |

任何 debug 模式都能导出当前配置和画面。未实现特性显示 unavailable 及原因，不显示一个无效开关。

# 15 工程拆分与实施顺序

## 15.1 建议模块

以下是未来 demo 仓库的建议结构，并非本次已创建的代码。

| 模块路径 | 职责 |
| - | - |
| src/app/ | 页面状态、场景选择、控制面板、配置与 URL |
| src/platform/ | WebGPU 能力检查、three backend 适配、device lost、timing |
| src/scene/ | glTF／procedural scenes、材质归一、前帧 transform／pose、replay |
| src/render/graph/ | 逻辑依赖、资源池、history registry、debug export |
| src/render/gbuffer/ | unlit MRT、motion、alpha mask、decals |
| src/render/lighting/ | light lists、shadow atlas、direct diffuse／specular、source construction |
| src/render/transport/ | 统一接口、SSILVB backend、RC backend、miss policy |
| src/render/reflection/ | ReflectionSourceHDR、SSR、hit validation、fallback |
| src/render/reconstruction/ | guides、temporal validation、spatial filters、TAA／TAAU |
| src/render/fog/ | media、lighting、prefix integration、FSSS、透明查询 |
| src/render/materials/ | SkinDiffusion、clearcoat、transmission、water、hair cards |
| src/render/post/ | exposure、Bloom、DOF、motion blur、output transform |
| src/benchmark/ | deterministic runner、metrics、capture、CSV／JSON export |
| assets/manifests/ 与 assets/notices/ | 来源、版本、派生资产与署名 |
| tools/cook/ 与 tools/reference/ | 离线转换、参考渲染、图像度量 |

各效果不直接读取任意全局 SceneColor；通过 FrameSignals 申请语义资源。FrameGraph 是本项目自己的逻辑调度层，由适配器提交到 three 公共 API，不假定 three 已提供完全相同的 graph 系统。

## 15.2 三个最小接口

```ts
type HistoryGrid = 'jittered_raster' | 'stable_output' | 'froxel_world';

interface SignalContract {
  name: string;
  domain: 'scene_linear' | 'display' | 'geometry' | 'transport';
  sizeClass: 'render' | 'half' | 'quarter' | 'froxel' | 'display';
  historyGrid?: HistoryGrid;
  sourceRevision: number;
}

interface HistoryState {
  frameId: number;
  renderSize: [number, number];
  jitterUV: [number, number];
  exposureScale: number;
  cameraRevision: number;
  lightingRevision: number;
  mediumRevision: number;
  resetReason: string | null;
}

interface TransportBackend {
  id: 'ssilvb' | 'radiance_cascades';
  declareInputs(): SignalContract[];
  declareOutputs(): SignalContract[];
  invalidate(reason: string): void;
}
```

此处是数据接口草案，不是可直接运行的 three API 包装。实际 pass 还需 `reads／writes／extent／usage／timingGroup／qualityProfile`；motion、radiance 和 fog 的数值语义以第 4、8 章为准。

## 15.3 分阶段交付与门槛

| 阶段 | 可审查交付物 | 必须通过的 gate |
| - | - | - |
| M0 能力与合同 | 固定版本、4 MRT、compute／mip ping-pong、motion debug、计时样例、manifest／replay schema | 实际 WebGPU；无 validation error；静态 motion／jitter 正确；query frame 归属清楚；不用 CPU readback 串接 pass |
| M1 完整直接光 | opaque／mask PBR、direct、shadow、天空、HDR／output、最小房间与 Fox | 颜色／单位／法线正确；参考材质一致；没有双重曝光；可保存 replay 和资源表 |
| M2 共享传输 | 同 estimator A/B、AO＋单反弹 diffuse、ReflectionSourceHDR、rough／sharp spec、短历史 | T01–T08；镜中金属正确；GI 无重复 AO；contact 在 source 前；完整报告 shared 基础成本 |
| M3 雾与 FSSS | FogLite／FogVolume、局部体积、FSSS-A、基础透明／粒子 | T09–T12、T15；纯吸收不模糊；无重复 fog；按片元深度合成；灯光突变响应 |
| M4 完整动态表现 | skin／morph／instances 稳定、扩展材质、玻璃／水、SSS、后处理、透明散射扩展 | T07–T14；特性矩阵与 unsupported 清单真实；动态与曝光／DOF／MB 分项消融 |
| M5 规模与研究 | 四个主场景、固定预算曲线、RC／deep layer／guard band／多反弹实验 | 同输入和扩展输入分报；资源在预算内；达到命名硬件上的 P95 目标才宣布通过 |

测试场景按 feature tags 拆成子用例；每个 gate 只要求当阶段已承诺的功能。M2 的 T02／T03 先测 strict_screen，deep layer／guard band 子用例到 M5；T04 的 clearcoat 到 M4；M3 的 T09 先测 alpha／additive 与 fog，折射玻璃／水面到 M4。报告保留 skipped 与原因，不能把未实现子用例记为 passed。

M0 后，资产 cooking／reference 和 FogLite 的解析验证可以并行；共享 transport 与 fog 的主接入都遵守已冻结的 FrameSignals。M2、M3 各自通过后合并全特性场景，避免一次引入多套未验收历史。

可并行任务的边界：渲染基础设施负责合同和公共资源；transport 负责 GI／reflection；fog 负责介质与 FSSS；scene／benchmark 独立负责确定性数据和参考。接口变更需要更新 schemaVersion 和对应测试，不能各模块私自改 velocity 或颜色空间。

## 15.4 M0 决策点

若 four-MRT unlit material、完整 motion 或 compute 资源流在选定 three 公共 API 下无法成立，记录最小复现与缺失能力，选择：缩小第一版材质覆盖，或整体采用原生 WebGPU renderer。不要长期维护半套 three 私有资源、半套自有 GPU command 的隐式依赖。

若 GPU timestamp 不可用，画质与功能工作继续，性能证据切换到有该能力的命名设备；不能因此伪造 GPU 时间。若某个材质只在 forward 实现，标明该材质如何参与 GI／reflection，避免在展示中暗中消失。

## 15.5 首个可运行切片的完成定义

完成 M1 后，先做一个房间的 M2＋M3：移动白光／发光板照亮红绿墙，金属球反射当前 diffuse GI，Fox 带来动态遮挡，局部雾显示有阴影的光束，FSSS 增加雾中扩散。提供所有特性的独立开关和源缓冲查看。

这个切片必须能在固定回放下导出 A/B 成本与历史响应。然后再扩展到重场景和 RC；这样第一个结果已经回答“统一管线是否有收益”，同时保留后续探索空间。

# 16 配置与结果格式示例

以下 JSON 是实施起点，非已经跑通的配置。加载器应拒绝未知字段、越界参数和不兼容能力；导出的最终配置必须是完整展开值。

## 16.1 Renderer 配置

```json
{
  "schemaVersion": 1,
  "backend": "three-webgpu",
  "threeRevision": "r187",
  "inputMode": "strict_screen",
  "comparisonMode": "shared_representation",
  "resolution": {
    "internal": [1920, 1080],
    "output": [1920, 1080],
    "devicePixelRatio": 1,
    "dynamic": false
  },
  "coordinates": {
    "units": "meters",
    "depth": "forward_zero_to_one",
    "velocity": "current_minus_previous_uv",
    "jitterOwner": "temporal_output"
  },
  "lighting": {
    "environmentDiffuse": false,
    "environmentSpecular": false,
    "shadowMaps": true,
    "contactShadows": true
  },
  "transport": {
    "backend": "ssilvb",
    "scale": 0.5,
    "missPolicy": "zero_with_confidence",
    "multiBounce": false,
    "historyMaxFrames": 8,
    "deepLayer": false,
    "guardBandPixels": 0
  },
  "reflection": {
    "enabled": true,
    "scale": 0.5,
    "source": "current_reflection_source_hdr",
    "historyMaxFrames": 4,
    "fallback": "none"
  },
  "fog": {
    "mode": "froxel",
    "tilePixels": 12,
    "depthSlices": 48,
    "historyMaxFrames": 4,
    "maxDistanceMeters": 40,
    "transmittance": "scalar",
    "scatterOpticalDepth": true
  },
  "fsss": {
    "variant": "normalized_multiscale_a",
    "enabled": true,
    "scale": 0.25,
    "mipLevels": 5,
    "strength": 0.5,
    "spreadScreenFraction": 0.02,
    "opticalDepthPower": 1.0,
    "historyMaxFrames": 0,
    "transparentSources": false
  },
  "post": {
    "taa": true,
    "bloom": false,
    "motionBlur": false,
    "depthOfField": false,
    "autoExposure": false,
    "exposureEV": 0,
    "outputTransformCount": 1
  },
  "benchmark": {
    "tickRateHz": 60,
    "seed": 36449,
    "warmupFrames": 120,
    "historyPreRollFrames": 120,
    "measureStartFrame": 120,
    "captureFrames": 600,
    "repeats": 3,
    "captureImagesDuringTiming": false
  }
}
```

roughness 阈值、每方向采样数、厚度、最大 trace distance、filter weights 等在对应算法选定后加入 schema；不能作为未记录的 shader 常量影响正式比较。灯光、density、phase、相机和动画属于 scene／replay 配置。

## 16.2 Scene manifest 模板

```json
{
  "schemaVersion": 1,
  "sceneId": "classroom_web",
  "status": "planned_not_cooked",
  "source": {
    "url": "https://www.blender.org/download/demo-files/",
    "assetVersionOrCommit": null,
    "archiveSha256": null,
    "authors": ["Christophe Seux"]
  },
  "license": {
    "spdxExpression": "CC0-1.0",
    "licenseUrl": "https://www.blender.org/download/demo-files/",
    "localNoticePath": null,
    "modifications": "Planned glTF conversion and Web texture variants"
  },
  "cooked": {
    "uri": null,
    "sha256": null,
    "converterVersion": null,
    "optionsHash": null,
    "unitScale": 1,
    "upAxis": "Y",
    "triangleCount": null,
    "materialCount": null,
    "textureBytes": null,
    "geometryBytes": null,
    "transferBytes": null
  },
  "replay": {
    "uri": null,
    "sha256": null,
    "tickRateHz": 60,
    "seed": 36449,
    "historyStart": "cold"
  },
  "reference": {
    "rendererVersion": null,
    "sceneHash": null,
    "cameraHash": null,
    "convergenceCriterion": null
  }
}
```

null 表示还未制作／测量，不代表零成本。正式 benchmark 要求 cooked、replay 的 URI 与 hash 等关键字段齐全，并归档源包许可。Fox 使用多来源许可条目，不能套用 Classroom 的单许可模板。

## 16.3 结果记录的最低字段

`runId、timestampUTC、configHash、sceneHash、replayHash、gitCommit、browser、OS、GPU、threeRevision、actualBackend、enabledFeatures、limits、sizes、validSampleCount、CPU/GPU P50/P95/P99、passGroups、memoryEstimates、qualityMetrics、historyStart、notes`。

运行中发生 device lost、tab 隐藏、resize、thermal state 无法控制或 shader 编译尖峰时，标记该区间与排除理由。保留原始帧数据，不能只导出整理后的一个平均值。

# 17 设计决策清单

| 决策 | 原因与复查条件 |
| - | - |
| 首版 three WebGPU，保留整体原生迁移 | 优先复用资产／场景；M0 证据决定公共 API 是否足够 |
| SSILVB 优先，RC 插件化实验 | 先完成易解释的 AO＋diffuse 共用，避免同时承担 3D probe 插值与全管线集成风险 |
| GI 与 SSR 分开源图 | 保持 diffuse 传播语义，同时保留反射中的金属与高光 |
| 共享 guides，按信号管理 history | surface、reflection hit、fog 的动态有效性不同 |
| 一套 jitter／exposure 合同 | 避免 TAA、GI、SSR 的坐标和亮度漂移 |
| fog 使用深度可查询前缀 | 同时服务 opaque、透明、粒子和调试 |
| FSSS 独立于 Bloom | 核、来源、阈值与介质参数不同；允许算法／内存共享 |
| FSSS-A 在透明前 | 先实现明确可验收的覆盖；透明散射作为有标记的扩展 |
| 透明 OIT 唯一采用 AVBOIT，排除 WOIT | 保证多层重叠深度复杂度不变性与相机平移稳定性，仅靠 WebGPU 标准 `u32` 原子存储缓冲即可实现，无需 ROV 或 `float32-blendable` |
| 纯屏、增量输入、最终展示分配置 | 可准确归因统一处理、新信息与美术后处理的收益 |
| 先做可回放小场景，再扩重资产 | 先定位算法错误，再评价复杂画面与带宽压力 |
| 以整帧质量／时间曲线验收 | 避免仅优化孤立 GI pass，却增加阴影、历史或后处理总成本 |

# 18 资料与核实范围

调研核对日期为 2026-11-06。官方规范、源码和引擎文档用于确认接口与功能边界；本文件的资源布局、阶段、参数、公式近似与预算均为 Enjin 的建议设计。下列链接中 master／main 和在线文档可能继续变化，实施时要固定具体 release／commit。

| 编号 | 一手资料 | 本方案使用范围 |
| - | - | - |
| [S01](https://github.com/mrdoob/three.js/releases) | three.js Releases | r187 与版本冻结 |
| [S02](https://threejs.org/manual/pages/webgpu-postprocessing.html) | three.js WebGPU Post Processing | RenderPipeline、MRT、输出变换 |
| [S03](https://threejs.org/docs/pages/NodeMaterial.html) | NodeMaterial | fragmentNode 与自定义材质职责 |
| [S04](https://www.w3.org/TR/webgpu/) | WebGPU specification | attachments、格式／storage、features／limits |
| [S05](https://threejs.org/docs/pages/SSGINode.html) | SSGINode | 独立 SSGI／AO 对照 |
| [S06](https://threejs.org/docs/pages/SSRNode.html) | SSRNode | 独立反射对照 |
| [S07](https://threejs.org/docs/pages/SSSNode.html) | SSSNode | Screen-Space Shadows 的准确含义 |
| [S08](https://github.com/mrdoob/three.js/blob/master/src/nodes/accessors/VelocityNode.js) | VelocityNode source | NDC motion 约定 |
| [S09](https://arxiv.org/html/2301.11376v2) | Screen Space Indirect Lighting with Visibility Bitmask | AO／间接光共用方向可见性 |
| [S10](https://github.com/Raikiri/RadianceCascadesPaper/blob/main/RadianceCascades.tex) | Radiance Cascades 原始作者材料 | 分区间 radiance／transmittance 与级联实验 |
| [S11](https://advances.realtimerendering.com/s2025/content/s2025_stb_lighting_v1.1_notes.pdf) | HypeHype SIGGRAPH 2025 lighting notes | tile-level 光照与屏幕管线探索 |
| [S12](https://github.com/NVIDIA-RTX/NRD) | NVIDIA NRD | 分信号重建与历史语义；不作为可直接导入 WebGPU 的二进制 SDK |
| [S13](https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes?lang=en-US) | UE 5.8 Release Notes | FSSS 名称、目的与官方支持范围 |
| [S14](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Engine/UExponentialHeightFogComponent) | UExponentialHeightFogComponent API | FSSS 参数与 mip 注入描述 |
| [S15](https://dev.epicgames.com/documentation/unreal-engine/volumetric-fog-in-unreal-engine) | UE Volumetric Fog | 介质、时域与透明雾化的工程说明 |
| [S16](https://dev.epicgames.com/documentation/unreal-engine/local-fog-volumes-in-unreal-engine) | UE Local Fog Volumes | 独立局部雾与共同介质体素化的区别 |
| [S17](https://elek.pub/research.html) | Oskar Elek author research page | 2013 屏幕介质散射工作与摘要 |
| [S18](https://elek.pub/projects/CGA2013/Elek2013.pdf) | Elek et al. 2013 PDF | 进一步实现阅读；本轮未完整抓取大 PDF |
| [S19](https://elek.pub/projects/CESCG2018/Iser2018.pdf) | Iser 2018 CESCG paper | 准非均匀介质与各向异性屏幕过滤探索 |
| [S20](https://www.realtimerendering.com/advances/s2014/wronski/bwronski_volumetric_fog_siggraph2014.pdf) | Wronski SIGGRAPH 2014 | 统一视锥体积雾的基础设计 |
| [S21](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Fox/README.md) | Khronos Fox README | 动画、作者与逐部分许可 |
| [S22](https://www.blender.org/download/demo-files/) | Blender Demo Files | Classroom 来源与 CC0 |
| [S23](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ABeautifulGame/README.md) | A Beautiful Game README | transmission／volume、许可、SSS 转换边界 |
| [S24](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) | NVIDIA ORCA Bistro | 场景来源、原格式与 CC-BY 4.0 |
| [S25](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Sponza/LICENSE.md) | Khronos Sponza LICENSE | 该版本模型许可不能按 metadata 推断 |
| [S26](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/TransmissionTest/README.md) | TransmissionTest README | 材质小资产与许可 |
| [S27](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/ClearCoatTest/README.md) | ClearCoatTest README | 清漆小资产与许可 |
| [S28](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/MorphStressTest/README.md) | MorphStressTest README | 形变小资产与许可 |
| [S29](https://gpuweb.github.io/gpuweb/#timestamp) | WebGPU timestamp specification | 单位、精度、可选能力与计数器边界 |
| [S30](https://threejs.org/docs/pages/Backend.html) | three.js Backend API | 当前公开 GPU timing 入口 |
| [S31](https://github.com/mrdoob/three.js/blob/master/examples/jsm/tsl/display/TRAANode.js) | TRAANode source | velocity 转换、jitter 与内置 history 接口 |
| [S32](https://advances.realtimerendering.com/s2025/content/AVBOIT_SIG2025_MDROBOT-final.pdf) | Michał Drobot, SIGGRAPH 2025 Advances in Real-Time Rendering | Adaptive Voxel-Based OIT（AVBOIT）自适应 1D Depth Warp LUT、打包原子消光体素化与零透射率剔除 |
