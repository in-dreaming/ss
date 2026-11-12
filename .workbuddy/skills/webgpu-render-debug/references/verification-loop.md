# Verification loop

Read before rerunning `verify:*` or editing `reports/p2/readiness.json`.

## Prerequisites and order

`pnpm dev` on `127.0.0.1:5189` must be up before any browser harness. Then, in order:

1. `pnpm verify:p1` — `reports/p1/verification.json` is also a freshness source, so run it first (or re-run it just before step 3 if the browser harnesses take longer than 30 min).
2. `pnpm verify:render`, `pnpm verify:runtime`, `pnpm verify:sanmiguel`, `pnpm verify:heavy` — real Chrome/WebGPU; run sequentially to avoid GPU contention. `verify:heavy` writes `reports/p2/heavy-scenes.json`, the cross-scene raw-UNORM8 sky-sentinel proof.
3. `pnpm sync:readiness` — recomputes `decision` (defect count), `verification` (incl. `heavyScenes`), `checkedAtUTC` and `sourcesHash`; semantic fields survive via `...base`.
4. `pnpm verify:p2` — twice. It writes `verification.json` at the end of `main()`, so each pass reads the previous round's file.
5. `pnpm sync:readiness` — final, so readiness is the newest artifact and its hash covers the final `verification.json`.

`verify:p2` checks that all six sources carry `checkedAtUTC` within one ≤30 min round and are not newer than the readiness snapshot. Changing `closedRenderDefects.length` requires step 3 **before** `verify:p2`: the decision's defect count is cross-checked against the array length. `sourcesHash` is not consumed by `verify:p2`, so there is no cycle. Adding a new official `verify:*` report means adding it to BOTH `sync-readiness.mjs:SOURCES` and `verify-p2.ts:sourcePaths`, otherwise freshness will silently ignore it.

**Self-bootstrap:** `verification.json` is written at the END of `verify:p2`, so the first pass after a gap reads the PREVIOUS round's file and fails `source reports are all from one <=30 min round` (one stamp hours old) even though everything else is green. Do not treat that as a defect or loosen the freshness rule: the run refreshes the file, then `sync:readiness` → `verify:p2` → `sync:readiness` converges. `readiness.verification.p2Framework` is cross-checked against `verification.json.passed`, so a sync is required between passes whenever the passed count changes.

**Port collisions:** `pnpm verify:preview` defaults to `127.0.0.1:5173`, which another Vite app may occupy. `tools/preview/verify.mjs` now fails fast when the served DOM lacks `#log`/`#scene`/`#viewport`. Start `PREVIEW_PORT=5190 pnpm preview` and set `PREVIEW_URL=http://127.0.0.1:5190/` instead of waiting out a 120 s timeout against a foreign page.

## Threshold rebaselining

A fix changes the invariant the old assertion measured. For each newly failing check decide explicitly between a stale threshold and a real defect, then re-measure the noise floor, the deterministic frame, the weak-effect metric and the steady-state physics. Recalibrate with margin and record the old value in the check's detail string (e.g. `pre-fix 0.268`). Four historical examples: PCF's `pcfRepeat===0` became wrong once `u.jitter` went live; HiZ's absolute `>0.01` lift became wrong once the hierarchy became a real max-reduce; the San Miguel `zeroAlphaFraction < 0.08` gate became wrong as soon as a second camera (Bistro, 8.3% genuine sky) was exercised; `DirectionalRadiance.mean[0] spread > 0.001` flaked (0.00121 green / 0.00098 red) because the mean sits on the weak-effect floor — replaced by a `max[0] spread > 0.002` gate with ~8x measured margin, stricter because dead jitter is bit-identical. When a threshold turns out to be camera-dependent, do NOT widen it — replace it with a physical invariant from raw pixels and promote the one-off probe to an official `verify:*` harness.

## Report honesty

- `readiness.json` blocker messages are claims. A blocker naming a root cause needs this round's GPU evidence; when the mechanism is disproved, correct the wording or close the blocker and add a `closedRenderDefects` / `closedFeatureDefects` entry with `root` + `fix`.
- `sync:readiness` rewrites `decision` and `phaseBoundary`. Keep `goSignal=false`, gates M1–M3 `partial`, and the quality-gate request `code_done_gate_open` until an offline path-traced reference and convergence criteria exist.
- One skip in `verify:p2` is expected: offline reference HDRs unavailable.
- Per-pass GPU timing is reported as `null` because three r187 exposes only an aggregate timestamp query; filling it in would fabricate a measurement.

## Repo sources

Exact script names live in `package.json`; pass IDs in `src/render/pipelines/passSpecs.ts`; current measured values in `reports/p2/*.json`; the audit trail in `reports/p2/reviews/` and `.workbuddy/memory/`. Read those rather than trusting a number copied into a document.
