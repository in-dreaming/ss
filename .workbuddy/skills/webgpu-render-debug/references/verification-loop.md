# Verification loop

Read before rerunning `verify:*` or editing `reports/p2/readiness.json`.

## Prerequisites and order

`pnpm dev` on `127.0.0.1:5189` must be up before any browser harness. Then, in order:

1. `pnpm verify:p1` — `reports/p1/verification.json` is also a freshness source, so run it first.
2. `pnpm verify:render`, `pnpm verify:runtime`, `pnpm verify:sanmiguel` — real Chrome/WebGPU; run sequentially to avoid GPU contention.
3. `pnpm sync:readiness` — recomputes `decision` (defect count), `verification`, `checkedAtUTC` and `sourcesHash`; semantic fields survive via `...base`.
4. `pnpm verify:p2` — twice. It writes `verification.json` at the end of `main()`, so each pass reads the previous round's file.
5. `pnpm sync:readiness` — final, so readiness is the newest artifact and its hash covers the final `verification.json`.

`verify:p2` checks that all five sources carry `checkedAtUTC` within one ≤30 min round and are not newer than the readiness snapshot. Changing `closedRenderDefects.length` requires step 3 **before** `verify:p2`: the decision's defect count is cross-checked against the array length. `sourcesHash` is not consumed by `verify:p2`, so there is no cycle.

## Threshold rebaselining

A fix changes the invariant the old assertion measured. For each newly failing check decide explicitly between a stale threshold and a real defect, then re-measure the noise floor, the deterministic frame, the weak-effect metric and the steady-state physics. Recalibrate with margin and record the old value in the check's detail string (e.g. `pre-fix 0.268`). Two historical examples: PCF's `pcfRepeat===0` became wrong once `u.jitter` went live; HiZ's absolute `>0.01` lift became wrong once the hierarchy became a real max-reduce.

## Report honesty

- `readiness.json` blocker messages are claims. A blocker naming a root cause needs this round's GPU evidence; when the mechanism is disproved, correct the wording or close the blocker and add a `closedRenderDefects` / `closedFeatureDefects` entry with `root` + `fix`.
- `sync:readiness` rewrites `decision` and `phaseBoundary`. Keep `goSignal=false`, gates M1–M3 `partial`, and the quality-gate request `code_done_gate_open` until an offline path-traced reference and convergence criteria exist.
- One skip in `verify:p2` is expected: offline reference HDRs unavailable.
- Per-pass GPU timing is reported as `null` because three r187 exposes only an aggregate timestamp query; filling it in would fabricate a measurement.

## Repo sources

Exact script names live in `package.json`; pass IDs in `src/render/pipelines/passSpecs.ts`; current measured values in `reports/p2/*.json`; the audit trail in `reports/p2/reviews/` and `.workbuddy/memory/`. Read those rather than trusting a number copied into a document.
