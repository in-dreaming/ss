# Signal contracts

Read before changing a GBuffer channel, a FrameSignal, a material or a lighting unit.

## GBuffer — 4 × RGBA, `UnsignedByteType` (UNORM8)

Defined in `src/render/three/ThreeBundle.ts`.

| attachment | rgb | a |
|---|---|---|
| G0 | unlit linear albedo | normalised view depth `clamp(-viewZ / DEPTH_SCALE, 0, 1)` |
| G1 | encoded view normal `n * 0.5 + 0.5` | roughness |
| G2 | emissive | metallic |
| G3 | per-object motion, encoded `v * 0.5 / 0.02 + 0.5` | dynamic flag; **1 for geometry** |

`DEPTH_SCALE` follows the authored camera far plane (286 m for San Miguel), so one UNORM8 code point is ~1.12 m. P3 added `ShadowDepth`, `VelocityBuffer`, `FroxelGrid` and `TransparentAccum` to graph vocabulary only, so `SCHEMA_VERSION` stays 4.

### sentinel

`G0.a == 0` means sky. `createGBufferMaterial()` reserves the first code point: `max(clamp(...), 1/255)`. Every fullscreen pass multiplies by `geometryMask = clamp(G0.a * 1e5, 0, 1)`; P17 fills sky with the environment background under `showBackground`. A near surface quantising to 0 is read as sky and gets background-filled — flat light polygons over real geometry are the signature. `G3.a == 1` across the frame means there is no sky at all, so a large zero-alpha fraction in G0 is geometry, not background.

### AO / Hi-Z

- `AOFilteredDepth.rgb` = neighbourhood-filtered normalised view depth; `.a` = AO visibility. P06/P07a/P08/P12 read `.rgb` as depth, so preserve that magnitude.
- `ConservativeHiZ.rgb` = 3-level max-reduce hierarchical depth; `.a = 1`. Compare HiZ with AO on `.r` only.

## Units and ownership

- Direct diffuse divides by π; metallic suppresses Lambert diffuse. `lightIntensity` is radiance, not a dimensionless gain.
- Exposure is applied once in P15. `History` and `GIHistory` are pre-exposure scene-linear radiance; P18 maintains both independently.
- `NoBlending` on fullscreen materials preserves RenderTarget alpha. three r187's `NodeMaterial.isOpaque()` otherwise forces `diffuseColor.a = 1.0`, destroying fog transmittance and SSR confidence.
- strict_screen isolates GI miss: `giMissFallback=0`, `reflection.fallback='none'`, `envAllowed = 1 - strictMiss`. Environment channels are independent: `background` / `diffuseIrradiance` / `specularRadiance`.
- P02 clears alpha to 0; P01 clears its depth map to 1. Reusing another pass's clear value silently changes the sentinel.

## three r187 TSL traps

- JS unary minus on a node (`-texel.x`) emits `NaN.0` WGSL. Write `.mul(-1)`.
- `addAssign` inside `Loop({...})` on an outer `toVar()` silently yields 0. Unroll taps at JS build time or use a closed form (froxel prefix uses the geometric-series identity).
- `alphaTestNode` is the **threshold** in `NodeMaterial.setupDiffuseColor()`, compared against `diffuseColor.a` (derived from `colorNode`). Supply texture alpha through `colorNode` and keep `alphaTest` as the scalar threshold.
- `scene.overrideMaterial` is ignored for NodeMaterials by the WebGPU renderer. P01 swaps per-mesh materials and restores them.
- `readSignalStats()` rounds to 5 decimals; see [gpu-evidence.md](gpu-evidence.md) for the velocity consequence.

## Contract changes

A new signal that stays in RenderGraph vocabulary keeps schema v4. Persisting it into config / manifest / replay / environment documents requires v5 plus a synchronised update of defaults, tests and probe reports. `AOFilteredDepth` and `ConservativeHiZ` must stay separate resources.
