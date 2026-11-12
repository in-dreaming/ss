import type { FrameContext, GraphSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

/**
 * Cohesive, self-contained rendering feature module.
 *
 * Each feature encapsulates:
 *  - its declarative `RenderPassSpec` entries (including `PassCondition` & `optionalReads`/`historyReads`);
 *  - its private TSL uniforms;
 *  - its per-frame `update(ctx)` logic (eliminating the central god-function `P00_Update`);
 *  - its GPU pass executors.
 */
export interface RenderFeature<TSession = RenderSession> {
  readonly id: string;
  readonly passes: readonly RenderPassSpec[];
  update?(ctx: FrameContext<TSession>): void;
  createExecutors(): ReadonlyMap<string, PassExecutor<TSession>>;
}

export function makePassSpec(
  id: string,
  label: string,
  stage: RenderPassSpec['stage'],
  milestone: RenderPassSpec['milestone'],
  reads: readonly GraphSignal[],
  writes: readonly GraphSignal[],
  timingGroup: string,
  extra: Partial<RenderPassSpec> = {},
): RenderPassSpec {
  return {
    id,
    label,
    stage,
    milestone,
    reads,
    writes,
    extent: 'render',
    usage: 'color',
    timingGroup,
    qualityProfile: 'both',
    ...extra,
  };
}
