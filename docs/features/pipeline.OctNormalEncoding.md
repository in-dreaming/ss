# 八面体法线编码（Octahedral Normal Encoding）技术调研

研究范围：JCGT 2014 论文、three.js PR #35480（2026-11-11），以及现代实时渲染管线中的应用

## 1. 核心结论

八面体法线编码（Octahedral Normal Encoding，简称 Oct）是一项非常值得引入现代游戏引擎的基础技术。 它不是什么新的实验性算法，而是已经过长期研究、适合生产环境的单位方向向量压缩方法。

其核心思想是：将三维单位向量映射成二维坐标，在减少存储量的同时，尽可能保留方向精度。

主要价值有三个：

- 更高精度： 相同位宽下，通常比直接量化 XYZ 三个分量具有更低的角度误差，尤其有利于镜面反射、SSR 等对法线误差敏感的算法。
- 更低带宽： 原本需要 3 个 FP32 的法线，可以使用 2 个 8 位、12 位或 16 位分量存储。
- 适合 GPU： 编解码主要依赖绝对值、加减乘除、比较和归一化，不需要昂贵的三角函数。

这次提供的两个链接分别代表：

| 来源                                                                                         | 主要意义                                        |
| ------------------------------------------------------------------------------------------ | ------------------------------------------- |
| [JCGT 2014 论文](https://jcgt.org/published/0003/02/01/?utm_source=chatgpt.com)              | 系统比较单位向量编码，分析精度、速度、量化和误差                    |
| [three.js PR #35480](https://github.com/mrdoob/three.js/pull/35480?utm_source=chatgpt.com) | 将 Oct 引入 three.js 的实际 GBuffer 示例，重点解决反射质量问题 |

截至 2026 年 11 月 12 日，three.js 的这个 PR 仍处于 Open、未合并 状态。它不是在发明新编码，而是将成熟技术引入 TSL，并通过实际反射对比展示收益。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



## 2. 原理：为什么三维法线只需要两个分量？

一个单位法线满足：

\\[ x^2+y^2+z^2=1 \\]

三个分量并不独立。理论上只需要两个自由度，就可以表示三维单位球面上的任意方向。

八面体编码采用 L1 归一化：

\\[ \mathbf{p}=\frac{\mathbf{n}}{|n_x|+|n_y|+|n_z|} \\]

然后将八面体下半球的区域折叠到二维正方形中。

[Octahedron unit-vector encoding](https://images.openai.com/static-rsc-4/iVfMQ84OWTutLk9pPB5wHQ4RHxDJMXu_1zSEEccTYt6sperT6esaPKxuzX6zlMsuihlaEq76nB1MuxBdLxvYALPCE8RHZ6t_-5441sTSyAcCMSCiKGdsHbo8pCwZqYZsxZKlRh9GP53JvsUnchok0YTSZbqpnlkTfCDItxPshbY?purpose=inline)

[brashandplucky.com](https://brashandplucky.com/2022/07/07/octahedron-unitvector-encoding.html?utm_source=chatgpt.com)

映射流程：单位球面 → 八面体表面 → 二维正方形。对应论文 Figure 3。

最终获得两个坐标 \\((u,v)\\)，通常落在 \\([-1,1]^2\\)。

编码时：

1. 利用 L1 范数将法线映射到八面体。
2. 保留 XY 坐标。
3. 将负 Z 半球折叠到正方形的外侧区域。
4. 将 XY 量化为 UNORM、SNORM 或其他格式。

解码则利用：

\\[ z=1-|u|-|v| \\]

恢复第三分量，并在必要时展开折叠区域，最后归一化成单位向量。

这种方法不只是简单地丢弃 Z，而是把完整的球面信息重新参数化，所以能够保留正负 Z 的方向信息。

## 3. 精度分析：到底比传统编码好多少？

### 3.1 原论文的实测数据

JCGT 论文采用随机单位向量，通过编码、量化、解码，再测量恢复向量与原始向量之间的角度误差。

这里的 Oct(8+8) 表示两个分量各使用 8 bit，总共 16 bit。

| 编码方式               | 总位宽    | 平均误差     | 最大误差     |
| ------------------ | ------ | -------- | -------- |
| XYZ SNORM8×3       | 24 bit | 0.17015° | 0.38588° |
| Oct(8+8)           | 16 bit | 0.33709° | 0.94424° |
| Oct(8+8) Precise   | 16 bit | 0.31485° | 0.63575° |
| Oct(12+12)         | 24 bit | 0.02091° | 0.05874° |
| Oct(12+12) Precise | 24 bit | 0.01953° | 0.03928° |
| Oct(16+16)         | 32 bit | 0.00131° | 0.00370° |
| Oct(16+16) Precise | 32 bit | 0.00122° | 0.00246° |

数据来自论文 Table 1。Precise 表示使用更精确的离线量化选择方法，而不是更复杂的解码。

[image](https://www.google.com/s2/favicons?domain=https://jcgt.org\&sz=32)

Journal of Computer Graphics Techniques+2

关键观察：

同为 24 bit，Oct(12+12) 相比 XYZ SNORM8×3，平均角度误差降低约 8.1 倍。

但同样需要注意，Oct(8+8) 虽然占用更少空间，其误差实际上比 XYZ SNORM8×3 更大。

这说明八面体编码并不是无条件更精确。它真正的优势是更高的 每 bit 有效方向精度。

### 3.2 three.js PR 的实际对比

PR 使用了另一组特别有意义的测试：

| 格式              | 实际 GBuffer | 平均误差    | 最大误差    |
| --------------- | ---------- | ------- | ------- |
| RGB8 (存于 RGBA8) | 32 bpp     | 0.17°   | 0.38°   |
| Oct RG16F       | 32 bpp     | 0.011°  | 0.040°  |
| Oct RG16 SNORM  | 32 bpp     | 0.0013° | 0.0037° |

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1

平均角度误差（°）

0°0.045°0.09°0.135°0.18°RGB8Oct RG16FOct RG16 SNORM

数据来自 PR #35480。柱越短表示方向误差越小。

这里有两个很重要的细节。

首先，PR 标题的「100x higher fidelity」不是说法线质量可以肉眼提升 100 倍，而是说其最大角度误差大约降低了两个数量级。视觉效果受粗糙度、光照和反射算法影响，并不是线性关系。

其次，WebGPU 的颜色附件通常采用 RGBA8，而不是 RGB8，所以三个有效法线通道虽然只占 24 bit，实际附件仍占用 32 bpp。

因此，这个 PR 的核心价值不是节省带宽，而是：

在保持 32 bpp 的前提下，用 RG16_SNORM 大幅提高方向精度。

### 3.3 为什么 RG16F 不如 RG16_SNORM？

这是这个 PR 最值得关注的技术细节之一。

两者都是每通道 16 bit，但存储原理不同。

| 属性        | FP16         | SNORM16        |
| --------- | ------------ | -------------- |
| 编码类型      | 半精度浮点        | 有符号归一化整数       |
| 精度分布      | 非均匀，接近 0 更密集 | 在 [-1,1] 内近似均匀 |
| 指数位       | 有            | 无              |
| 适合表示八面体坐标 | 可用           | 更适合            |
| GPU 格式支持  | 较广泛          | 取决于 API/设备能力   |

Oct 坐标是一个有界的二维参数空间，不需要浮点数的动态范围。

因此使用 FP16 时，相当于为很小的数值分配了过多精度，却牺牲其他区域的精度；SNORM16 则更符合这种参数化的需求。

对这种有固定范围的几何属性，归一化整数通常比同位宽浮点数更值得优先尝试。

## 4. three.js PR #35480 源码分析

我检查了该 PR 的核心编码模块、对比示例以及测试代码。

### 4.1 主要修改

PR 新增了：

`examples/jsm/tsl/utils/OctahedralNormal.js`

提供两个 TSL 函数：

- `packNormalToOctahedral()`
- `unpackOctahedralToNormal()`

其编码实现与论文的标准 Oct 映射基本一致，解码则采用 Rune Stubbe 提供的优化版本。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



示例文件为：

[webgpu_postprocessing_normals_octahedral.html](https://github.com/bhouston/three.js/blob/octahedral-normals-example/examples/webgpu_postprocessing_normals_octahedral.html?utm_source=chatgpt.com)

这个示例同时写入全精度参考法线、RGB8 法线与 Oct 法线，再通过延迟着色重建反射结果。它提供反射、角度误差热力图和解码法线视图，并支持左右对比及格式切换。

PR 的渲染流程

Geometry Pass

View-space Normal

Reference

FP32

RGB8

RGBA8

Oct

RG16 SNORM / F

Deferred Reflection Pass

Decode → Reflect → Environment Lookup

质量比较

反射画面 / 角度误差 / 法线可视化

### 4.2 它还修复了一个 MRT 管线缓存问题

PR 除了新增 Oct 编码，也修改了 `WebGPUBackend` 的 RenderPipeline 检查逻辑。

此前判断管线是否需要更新时，没有完整检查所有 MRT 颜色附件格式。改变非第一个附件的格式可能复用错误的 pipeline，触发 WebGPU validation error。

这说明此次修改并不只涉及一个 Shader 工具函数，还需要让渲染后端正确处理 GBuffer 格式变化。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### 4.3 设备兼容性

PR 采用能力检测：

`texture-formats-tier1` 可用时选择 RG16_SNORM，否则退回 RG16F。

这一点符合当前 WebGPU 的格式能力设计：`rg16snorm` 作为 render attachment 需要 `texture-formats-tier1` 特性，而 `rg16float` 可以作为更通用的回退格式。

[image](https://www.google.com/s2/favicons?domain=https://developer.mozilla.org\&sz=32)

MDN+1



如果采用 WebGL 2，则不能仅仅检测 `EXT_texture_norm16`。要把 RG16_SNORM 当作颜色附件写入，还需要 `EXT_render_snorm`。

[image](https://www.google.com/s2/favicons?domain=https://registry.khronos.org\&sz=32)

Khronos Registry+1



## 5. 更值得研究的改进：Precise Oct Encoding

JCGT 论文还提供了一个值得引入资产构建管线的变体：Precise Encoding（OctP）。

普通编码的量化策略是把两个坐标分别舍入到最近整数。

然而，二维坐标距离最近，不意味着解码后的三维方向距离最近。

Precise Encoding 会检查量化网格附近的四种 floor/ceil 组合，选择最终角度误差最小的编码结果。

2025 年 Liam Tyler 的独立分析得到以下结果：

| 格式                | 平均误差    | 最大误差    |
| ----------------- | ------- | ------- |
| Oct 8+8           | 0.3505° | 0.9465° |
| Oct 8+8 Precise   | 0.3277° | 0.6316° |
| Oct 10+10         | 0.0874° | 0.2358° |
| Oct 10+10 Precise | 0.0817° | 0.1582° |

[image](https://www.google.com/s2/favicons?domain=https://liamtyler.github.io\&sz=32)

Liam's Graphics Blog

Precise 的收益主要体现在最大误差上，通常可以降低约三分之一；平均误差改善则相对有限。

而且它有一个很好的特性：只增加编码成本，不增加解码成本。

这使其适合静态 Mesh 顶点属性、预处理几何资产、Meshlet 数据等离线编码场景。

值得注意的是，Liam Tyler 的分析指出，JCGT 附带的 Precise 参考代码存在需要修正的问题，其重新测得的平均误差也比原论文高约 4%～4.5%。因此真正实现时应以独立 round-trip 测试为准，而不是直接复制全部原始代码。

[image](https://www.google.com/s2/favicons?domain=https://liamtyler.github.io\&sz=32)

Liam's Graphics Blog



## 6. 对自研游戏引擎的实际价值

结合你的自研引擎、GPU-Driven 渲染及统一 Screen-Space 渲染方向，我建议分别评估以下场景。

| 应用场景                        | 建议     | 主要原因                   |
| --------------------------- | ------ | ---------------------- |
| Deferred GBuffer            | 优先采用   | 反射与高光精度收益明确            |
| GPU-Driven Mesh 顶点          | 优先采用   | 可降低顶点带宽和缓存压力           |
| Meshlet / Mesh 压缩           | 优先采用   | 适合离线量化并配合 Precise      |
| SSAO / Bent Normal          | 推荐     | 可压缩独立方向向量              |
| SSR / SSGI / RT 共享法线        | 推荐     | 统一法线表示，改善跨 Pass 一致性    |
| 普通 Tangent-space Normal Map | 不必直接替换 | BC5 等现有双通道纹理压缩仍然很有竞争力  |
| Shader 内临时向量                | 通常不值得  | 寄存器中的向量优先考虑计算成本，而非内存位宽 |

### 6.1 推荐的 GBuffer 格式策略

格式选择器

质量优先兼容优先带宽优先

## RG16_SNORM

32 bpp

平均角度误差

## 约 0.0013°

精度等级

## 最高

建议用途：PC / 主机 / 支持该格式的 WebGPU 设备

角度误差为文献/PR 的参考值，不代表特定硬件实测。RG8 使用论文 Oct16 数据作为近似参考。

在 GBuffer 中，若原先是 RGBA8，改成 RG16_SNORM 并不会减少单像素的内存占用。

以 4K（3840×2160）为例：

| Normal Attachment  | 单帧原始大小   |
| ------------------ | -------- |
| RGBA8 / RG16_SNORM | 31.6 MiB |
| RG8_SNORM          | 15.8 MiB |
| RGBA16F            | 63.3 MiB |

这些是未考虑硬件压缩、缓存、MSAA 和其他开销的理论大小，不能直接等同于实际显存流量。

所以应当将两个目标分开：

质量优化选择 RG16_SNORM；带宽优化则需要比较 RG8、低位宽打包或与其他 GBuffer 属性合并存储。

### 6.2 对顶点及 Meshlet 压缩的价值

Oct 也非常适合你的 GPU-Driven 几何管线。

例如，一百万个顶点，假设初始法线使用三个 FP32：

| 法线格式          | 每顶点  | 总大小   |
| ------------- | ---- | ----- |
| Float32×3     | 12 B | 12 MB |
| Oct SNORM16×2 | 4 B  | 4 MB  |
| Oct SNORM8×2  | 2 B  | 2 MB  |

从 Float32×3 改成 Oct SNORM16×2，理论上单独的法线属性数据减少 66.7%。

不过要区分实际数据布局：2 B 的 RG8 顶点法线是否最终节省 2 B，取决于 interleaved vertex layout、stride 对齐与其他属性的打包方式。

另外，meshoptimizer 已经提供 `meshopt_encodeFilterOct()` 和 `meshopt_decodeFilterOct()`，可以直接用于资产压缩流程。其滤波编码通常使用 4 或 8 字节的对齐布局，不能把它理解为任意场景都能生成紧密的 2 字节 GPU 顶点属性。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



对自研引擎来说，值得采用的结构是：离线精确量化法线，运行时采用固定 GPU 顶点格式，在 Vertex Shader 或 Mesh Shader 中解码为 vec3 后再参与插值或着色。

## 7. 实现时需要特别避免的坑

1\. 零分量的符号处理。 不要直接用返回零的 `sign(0)` 处理八面体折叠。否则负 Z 极点可能错误地被编码成中心点。PR 的单元测试专门覆盖了这个问题。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



2\. 不应直接对压缩后的二维坐标进行普通插值。 Oct 映射经过了折叠，在折叠边界和方形外边界附近存在特殊拓扑。跨边界线性过滤可能产生错误法线。PR 的 GBuffer 示例全部使用 NearestFilter。对于需要过滤的法线缓冲，通常应解码、在三维空间合并，再归一化。

3\. 顶点插值要在适当阶段解码。 如果将 Oct(uv) 直接交给光栅器插值，再在 Pixel Shader 解码，结果不等价于插值原始 XYZ 法线。一般应在插值前先恢复方向，除非采用了明确设计的特殊插值算法。

4\. 不要无条件把 Normal Map 改成 Oct。 普通 tangent-space normal map 往往是正 Z 半球数据，BC5 等格式利用纹理局部相关性进行压缩。Oct 更适合 GBuffer 和独立方向向量，而不一定是所有纹理法线的最佳格式。

5\. 动态场景需要验证时间稳定性。 世界空间法线编码的量化误差不会随相机坐标系旋转而变化，因此可能有助于稳定反射；视图空间法线也可以使用 Oct，但需要结合实际 SSR/SSGI 管线验证抖动、TAA 和 reprojection 行为。

[image](https://www.google.com/s2/favicons?domain=https://knarkowicz.wordpress.com\&sz=32)

Krzysztof Narkowicz



## 8. 参考 WGSL 实现

下面是适用于 WebGPU 的基本编码、解码实现，沿用上述论文和 PR 的思路。

```

fn signNotZero(v: vec2f) -> vec2f {
    return select(
        vec2f(-1.0),
        vec2f(1.0),
        v >= vec2f(0.0)
    );
}

// 输入必须是非零方向，长度不要求为 1
fn octEncode(n: vec3f) -> vec2f {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    let p = n.xy / l1;

    let folded =
        (vec2f(1.0) - abs(p.yx)) * signNotZero(p);

    return select(p, folded, n.z < 0.0);
}

fn octDecode(e: vec2f) -> vec3f {
    var n = vec3f(
        e,
        1.0 - abs(e.x) - abs(e.y)
    );

    let t = max(-n.z, 0.0);

    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);

    return normalize(n);
}

```

GBuffer 输出可以直接使用 `vec2f` 写入 RG16_SNORM 附件，由 GPU 自动完成 SNORM 量化。

如果用于顶点数据，则需要额外定义 CPU 端的 SNORM 量化、打包与属性格式，不能简单把 RG16F 的两个浮点分量当作等价存储。

## 9. 建议开展的验证工作

我建议把它作为独立的、小型渲染基础技术预研，而不是单独建立大型研究项目。

| 实验       | 比较内容                                | 重点观察                    |
| -------- | ----------------------------------- | ----------------------- |
| E1 精度    | RGB8 / Oct8 / Oct12 / Oct16 / RG16F | Mean、P99、Max 角度误差       |
| E2 镜面反射  | 低 roughness、高曲率模型、HDRI              | Banding、方向跳变            |
| E3 时间稳定性 | 相机缓慢旋转、物体旋转、TAA                     | Shimmering、历史误差         |
| E4 带宽/算力 | GBuffer 写入、Deferred、SSR、SSGI        | GPU 耗时、显存流量、ALU         |
| E5 资产压缩  | 原始顶点 vs Oct / Precise Oct           | 大 Mesh、Meshlet 的压缩与解码效率 |

测量角度误差时，应尽可能使用高精度参考，并避免直接依赖精度不足的 `acos(dot(a,b))`。小角度可以使用更稳定的 atan2 或 asin 形式。PR 本身也专门使用了小角度稳定的误差计算方式。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



## 10. 最终建议

对于现代自研游戏引擎，我认为 Oct 应该被视为基础的单位方向编码原语，而不仅仅是 GBuffer 的一个小技巧。

最值得实现的顺序是：

- 在渲染公共模块中提供统一 Oct 编解码，并支持 SNORM8、SNORM16、FP16 等存储格式。
- 优先将高质量 GBuffer Normal 切换为 RG16_SNORM，WebGPU 不支持时回退到 RG16F。
- 将 Oct 和 Precise Oct 纳入离线几何资源压缩，结合 meshoptimizer 做带宽及顶点缓存测试。
- 为 SSR、SSGI、AO 等 Screen-Space Pass 建立统一的法线读取与解码接口。

特别是你此前考虑的统一 Screen-Space 渲染管线，Oct 可以成为跨 Pass 法线缓冲格式的候选。但仍应保持 API 抽象，让每个 Pass 根据精度、带宽和硬件支持选择不同编码，而不是强制全管线使用一个位宽。

结论：值得直接采用成熟算法并做工程验证；不需要重新研究编码数学本身。真正值得投入实验的是精度、GBuffer 组织、跨 Pass 共享、顶点布局以及 GPU 实测收益。

### 延伸阅读

[Liam Tyler — Analyzing Octahedral Encoded Normals (2025)](https://liamtyler.github.io/posts/octahedral_analysis/?utm_source=chatgpt.com)[Krzysztof Narkowicz — Octahedron Normal Vector Encoding](https://knarkowicz.wordpress.com/2014/04/16/octahedron-normal-vector-encoding/?utm_source=chatgpt.com)[meshoptimizer — 顶点压缩与 Oct Filter 实现](https://github.com/zeux/meshoptimizer?utm_source=chatgpt.com)