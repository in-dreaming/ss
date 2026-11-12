import { Vector2, type Vector3 } from 'three/webgpu';
import type { Milestone } from '../../contracts/index.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { makePassSpec, type RenderFeature } from '../features/types.js';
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
    const f = session.frameUniforms;
    f.frame.value = outerCtx.frameIndex;
    f.jitter.value = new Vector2(outerCtx.history.jitterUV[0], outerCtx.history.jitterUV[1]);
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
    session.updateFrameMatrices(worldLightDirection.value);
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
