---
name: webgpu-render-debug
description: Debug and evidence rules for this repo's WebGPU/three.js deferred screen-space renderer. Use when (1) a frame looks wrong — white shards, overexposure, black or pure-colour frames, missing textures, sky bleeding into geometry; (2) judging whether a config switch or pass really has a GPU effect, or before labelling a feature supported; (3) adding or changing a GBuffer channel, FrameSignal, pass or TSL shader; (4) rebaselining verify:* assertions, report freshness, or reports/p2/readiness.json blockers. Evidence comes from GPU readback of every MRT attachment plus raw-canvas A/B.
---

# WebGPU Render Debug

Four words steer this skill: **tight** (a fast feedback loop), **red** (it fails on the reported symptom), **sentinel** (a code point reserved for sky), **claim** (any statement that a feature works).

A plausible screenshot, a declared pass, a config echo and image variance are *state*. GPU readback and raw-canvas A/B are *effect*.

## Evidence ladder

Ranked; settle disagreements with the higher rung.

| rung | evidence | role |
|---|---|---|
| 1 | `readSignalStats()` over all four GBuffer MRT attachments | channel semantics, units, NaN/Inf |
| 2 | `captureImage()` raw canvas, per-pixel A/B | visible effect |
| 3 | element screenshot of `#viewport canvas` | bound the HUD overlay noise floor |
| 4 | pass declaration, config echo, `status()` state, image variance | context |

## Loop

Work the steps in order. Leave a step only when its criterion holds.

### 1. Build a tight red loop

Name one command already run that drives the reported symptom and asserts that symptom specifically, instead of asserting a clean exit. Extend the smallest existing harness in `tools/p2/` rather than inventing a parallel one. Pin the frame with `setPaused(true)` + `stepFrame()` so repeats are bit-identical.

**Done when** the command is red on this bug, gives the same verdict twice, and finishes in seconds.

### 2. Bisect by pass

Walk `setDebugSignal()` along P02 → P17, capture each signal, and locate the first pass where the symptom appears. A symptom absent from `FinalHDR` but present in the presented frame is a P17 background-composite defect; a symptom already in G0 is a geometry or material defect. For a *regular* stripe/grid artifact, also A/B the owning config branch (e.g. `fog.mode=froxel` vs `analytic`) and read the storage atlas debug view: a grid picture is expected for an atlas, the defect is sampling it with a repeating `fract(uv()*grid)` coordinate. Quantify the step at the grid boundaries on a data-signal debug capture, and use a boundary that does not coincide with a real geometry edge as the gate.

**Done when** you can name the introducing pass and the signal that carries it.

### 3. Read every MRT attachment

Read G0–G3 (mean / min / max / zeroAlphaFraction), including alpha. `readSignalStats('GBuffer')` alone reaches attachment 0 only; use `readGBufferAttachments()` from `tools/p2/feature-probe.mjs`. **`G3.a` is NOT a sky flag** — the GBuffer material writes a literal 1 and the MRT clear leaves 1 on sky pixels too. To tell real sky from geometry that merely lost its depth, read the RAW UNORM8 bytes with `g0ZeroAlphaPopulation()` and ask whether `G0.a==0` pixels carry albedo: zero albedo is the black clear, non-zero albedo is the depth/sentinel collision. `skySentinelVerdict()` is the shared, scene-independent predicate.

Never gate on a population count such as `zeroAlphaFraction < 0.08`. Sky coverage belongs to the authored camera: measured Bistro 0.083, San Miguel 0.030, Sponza 0. An absolute threshold turned a correct Bistro frame red. Gate on the physical invariant, record the fraction as evidence only.

**Done when** the symptom maps to one channel, every channel contract holds, and the criterion is portable across scenes. See [signal-contracts.md](references/signal-contracts.md).

### 4. Rank falsifiable hypotheses

Write 3–5, each as "if X is the cause, changing Y removes the symptom". Change one variable per probe. Prefer hypotheses that predict a number.

**Done when** the winning hypothesis predicts the measured value, not just the visual.

### 5. Fix, with the regression assertion first

Write a per-feature GPU-readback or raw-canvas A/B assertion at a correct seam, watch it go red, apply the fix, watch it go green. Assert on GPU numbers or raw-canvas pixels.

**Done when** the assertion names the feature, carries a GPU/pixel/A-B keyword, and the original un-minimised loop is green. See [gpu-evidence.md](references/gpu-evidence.md).

### 6. Rebaseline in the same round

A fix changes the invariant the old test measured. Classify each newly failing assertion as a stale threshold or a real defect, then re-measure the noise floor, the deterministic frame and the weak-effect metric. Rerun the full chain and resync readiness.

**Done when** all `verify:*` reports share one freshness round, every assertion is green, and `sourcesHash` matches. See [verification-loop.md](references/verification-loop.md).

### 7. Audit the claims

Treat `feature-matrix.ts` reasons and `readiness.json` blocker messages as claims too. A blocker that names a root cause needs this round's GPU evidence; reword or close it when the mechanism is disproved. Keep `goSignal=false` until §15.3 has an offline reference and convergence criteria.

Worked example: readiness claimed `G3.a=1 everywhere (no sky at all)` as proof that a 26.8% zero-alpha population was geometry. A raw-byte probe measured `g3ZeroAlphaFraction=0` on three heavy scenes and `G3.a=1` on genuine sky clear, disproving the argument (the conclusion happened to be right, the reasoning was not). The root text was corrected with the new measurement and the remaining single-channel ambiguity was added as an honest blocker rather than silently deleted.

**Done when** every touched claim cites a measurement from this round, and any disproved mechanism is replaced (not just removed).

## Pointers

- [signal-contracts.md](references/signal-contracts.md) — GBuffer/FrameSignal layout, units, sky sentinel, three r187 TSL traps. Read before changing a channel, material or lighting unit.
- [gpu-evidence.md](references/gpu-evidence.md) — readback precision, raw-canvas capture, noise floor, determinism, weak effects, false-negative catalogue. Read before writing an assertion or labelling a feature supported.
- [verification-loop.md](references/verification-loop.md) — harness prerequisites and order, freshness/sourcesHash coupling, threshold rebaselining, honest gate wording. Read before rerunning `verify:*` or editing readiness.

The repo is the source of truth for exact script names, pass IDs and current numbers. This skill records only the conventions the repo cannot express.
