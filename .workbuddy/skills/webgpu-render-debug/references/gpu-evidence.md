# GPU evidence

Read before writing a per-feature assertion, running an A/B, or labelling a feature `supported`.

## Precision and readback

- `readSignalStats()` rounds to 5 decimals (`Math.round(x*1e5)/1e5`, step `1e-5`). Correct replay velocity is `mean≈6e-5`, `max≈2.1e-4~4.5e-4` UV. Record both `mean` and `max` and use a `>1e-5` criterion; `mean===0`, `max===0` and `>0.001` each misjudge it. Read raw f16 pixels when a 5-decimal aggregate is too coarse.
- `readSignalStats('GBuffer')` reaches attachment 0 only. `tools/p2/verify-render.mjs:readGBufferAttachments()` overrides `readRenderTargetPixelsAsync` argument 6 (`textureIndex`) to reach G1–G3.
- `status()` is a cached snapshot; `emit()` is throttled to `frameIndex % 10`, and `stepFrame()` does not emit. Force `setPaused(true)` to refresh, then `waitForFunction` on a real frame advance. `camMotion` from `status()` is a recorded value; GPU velocity is the hard gate.
- Let frames settle after `setInputMode()` — an immediate zero velocity is a timing artefact, and OrbitControls damping residue can keep the camera moving.

## Captures and the noise floor

- `captureImage()` returns `renderer.domElement.toDataURL()` — raw canvas, no HUD. Retry 5 times with two `requestAnimationFrame` waits and validate the PNG dataURL; WebGPU has no `preserveDrawingBuffer` and a consecutive call can return empty.
- Element screenshots of `#viewport canvas` include the composited HUD. Same-config repeat noise is `meanAbsDelta 0.056–0.135` (sum-RGB) ≈ `0.019–0.045` in `diffStats` (`la=(R+G+B)/3`) terms. Use them to bound noise only.
- AA signals (`off↔msaa4 ≈0.18`, `off↔fxaa ≈0.26` in diffStats terms) sit far above that floor. PCF (~0.098) barely does: measure an edge ROI on raw canvas.

## Determinism

A2 made `u.jitter` / `u.frame` live, so same-config captures **across rAF frames** are no longer bit-identical (repeat `meanAbsDelta≈0.8`, ~2.2% changed pixels). The correct criterion is bit-identity for **the same rendered frame**: freeze with `setPaused(true)` + `stepFrame()` and capture twice without advancing. For whole-image A/B, isolate jitter-driven estimators (`transport.backend='none'`, `reflection.enabled=false`, `post.taa=false`, `fsss.enabled=false`, black preset) and restore every key and the preset afterwards. `TEMPORAL_AB_NOISE_FLOOR` tracks the P4 need for a first-class deterministic-capture mode.

## Weak effects and physical steady state

- FSSS is bright-region local: `FoggedHDR.mean` moves ~0.00057 while `.max` moves 0.039–0.11. Assert on a max-channel delta.
- A GI short-history low-pass **converging to its input in steady state is correct**. Drive a `transport.scale` 0.5→1.0 step and assert the transient lag (`L1(DR,IDI)` decays ≈0.6/frame).
- HiZ max-reduce lifts the filtered-depth mean by only ~0.007 in a smooth room. Assert monotone lift plus the `.a=1` contract rather than an absolute `>0.01`.

## False-negative catalogue

| symptom | cause |
|---|---|
| debug view shows content while GPU readback is zero | HUD overlay pixels in an element screenshot, or damping residue after an input-mode switch |
| single-toggle A/B shows no effect | coupled gate (`environmentSpecular` + `reflection.fallback` + `inputMode`); flip the whole gate |
| `pcss` identical to `hard` | unimplemented enum silently degrading; `setConfig()` now rejects it |
| assertion passes on temporal noise | jitter-driven estimators still live; isolate them |
| diff of an empty buffer | empty dataURL from `captureImage()`; validate and retry |
| `supported` with no per-feature evidence | pass declaration / config echo / variance used as proof |

## Claim bar

A feature is `supported` only when `verify-render.mjs` or `verify-runtime.mjs` carries a matching per-feature GPU readback or raw-canvas A/B assertion. `verdict=effective` means "measurable difference", not "physically correct". `verify:p2` cross-checks the truth table against those assertion names, so a bare config-echo check does not qualify.
