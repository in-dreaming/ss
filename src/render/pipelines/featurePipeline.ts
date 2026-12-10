import { Vector2, type Vector3 } from 'three/webgpu';
import type { Milestone } from '../../contracts/index.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { makePassSpec, type RenderFeature } from '../features/types.js';
import { guardBandScale } from '../transport/incrementalInputs.js';
import { haltonJitterUvCpu } from '../reconstruction/taa.js';
import type {
  LocalSignal,
  PassExecutor,
  PipelineDefinition,
  PipelineMaterialAdapter,
  RenderPassSpec,
  SignalFallbackPolicy,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

export const CLASS_UPDATE_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P00_Update',
  'P00 Update · modular feature uniforms + frame matrices',
  'update',
  'M0',
  [],
  [],
  'update',
);

export interface FeaturePipelineSpec<TResources> {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly milestones: readonly Milestone[];
  readonly session: RenderSession;
  readonly resourcesHandle: TResources;
  readonly features: readonly RenderFeature<RenderSession>[];
  readonly worldLightDirection: { readonly value: Vector3 };
  readonly materialAdapter: PipelineMaterialAdapter<PbrSurfaceDesc>;
  readonly localSignals?: readonly LocalSignal[] | undefined;
  readonly signalFallbacks?: Readonly<Record<string, SignalFallbackPolicy>> | undefined;
  readonly onActivate?: (() => void) | undefined;
}

/**
 * Assemble a `PipelineDefinition` from modular, self-contained `RenderFeature`s.
 *
 * Eliminates the monolithic `P00_Update` god-function: `P00_Update` updates
 * shared frame coordinates/exposure, synchronises `ResourcePool` fallback
 * bindings for conditionally skipped passes, delegates `feature.update(ctx)` to
 * each feature module, and advances camera/light frame matrices.
 */
export function assembleFeaturePipeline<TResources>(
  spec: FeaturePipelineSpec<TResources>,
): PipelineDefinition<TResources, PbrSurfaceDesc> {
  const { session, features, worldLightDirection } = spec;
  const passes: RenderPassSpec[] = [
    CLASS_UPDATE_PASS_SPEC,
    ...features.flatMap((feature) => feature.passes),
  ];

  const executors = new Map<string, PassExecutor<TResources>>();

  executors.set('P00_Update', (outerCtx) => {
    // §8.3: Synchronise 3-tier resolution targets (`displaySize` / `renderSize` / `signalSize`)
    // before computing per-frame Halton jitter & guard band.
    session.syncResolutionConfig(outerCtx.config);

    const f = session.frameUniforms;
    // §9.2: `history.frameId` tracks `frameIndex` normally and pins to the
    // deterministic seed frame when `deterministicCapture` is enabled.
    f.frame.value = outerCtx.history.frameId;
    const [renderW, renderH] = session.resolutionTiers.renderSize;
    // §8.1: Single jitter owner (`temporal_output`): Halton(2, 3) sub-pixel
    // projection jitter active iff `post.taa` is on, `deterministicCapture` is off,
    // AND the user is not inspecting an un-resolved pre-TAA raw debug buffer
    // (otherwise raw GBufferDepth / DirectSpecularRadiance / DirectionalRadiance /
    // IndirectSpecularRadiance debug views strobe at 60 Hz from ±0.5 px subpixel jitter).
    const isPreTaaDebugView = outerCtx.debugSignal !== null
      && outerCtx.debugSignal !== 'FinalHDR'
      && outerCtx.debugSignal !== 'TemporalHistory'
      && outerCtx.debugSignal !== 'post:PostHDR';
    const taaJitter = outerCtx.config.coordinates.jitterOwner === 'temporal_output'
      ? haltonJitterUvCpu(
          outerCtx.history.frameId,
          renderW,
          renderH,
          outerCtx.config.post.taa,
          session.deterministicCapture || isPreTaaDebugView,
        )
      : ([0, 0] as const);
    f.jitter.value.set(taaJitter[0], taaJitter[1]);
    f.exposure.value = outerCtx.history.exposureScale;
    f.strictMiss.value = outerCtx.config.inputMode === 'strict_screen' ? 1 : 0;

    if (outerCtx.replayFrame?.environment && outerCtx.history.exposureScale === 1) {
      f.exposure.value *= 2 ** outerCtx.replayFrame.environment.exposureEV;
    }

    // Bind fallback RenderTargets for any passes pruned by RenderGraph.compile()!
    session.applyCompiledFallbacks(outerCtx.compiledGraph);

    const sessionCtx = {
      ...outerCtx,
      resources: session,
    };
    for (const feature of features) {
      feature.update?.(sessionCtx);
    }

    session.platform.camera.layers.set(0);
    const strict = outerCtx.config.inputMode === 'strict_screen';
    session.setGuardBandScale(
      guardBandScale(
        renderW,
        renderH,
        strict ? 0 : outerCtx.config.transport.guardBandPixels,
      ),
    );
    // Stock Three.js SSGINode/SSRNode/TRAANode in `three_independent_baseline`
    // hardcode Forward-Z [0, 1] projection depth; keep Arm A safely Forward-Z
    // while all 3 custom pipelines (deferred, forward, visibility_buffer) run true Reversed-Z!
    const pipelineReversedZ = spec.id !== 'three_independent_baseline'
      && outerCtx.config.coordinates.depth === 'reversed';
    session.updateFrameMatrices(worldLightDirection.value, pipelineReversedZ);
  });

  for (const feature of features) {
    for (const [passId, exec] of feature.createExecutors()) {
      executors.set(passId, (outerCtx) => exec({ ...outerCtx, resources: session }));
    }
  }

  return {
    id: spec.id,
    label: spec.label,
    description: spec.description,
    milestones: spec.milestones,
    passes,
    localSignals: spec.localSignals,
    signalFallbacks: spec.signalFallbacks,
    materialAdapter: spec.materialAdapter,
    executors: () => executors,
    activate() {
      spec.onActivate?.();
    },
  };
}
