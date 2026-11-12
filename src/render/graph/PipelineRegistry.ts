import type { PipelineDefinition } from './types.js';

/**
 * Multi-pipeline registry (SRP-like). Pipelines never mutate a shared global
 * renderer; each definition owns its own pass list, executors and optional
 * material adapter.
 */
export class PipelineRegistry {
  private readonly pipelines = new Map<string, PipelineDefinition<unknown, unknown>>();

  register<TResources = unknown, TSurface = unknown>(
    definition: PipelineDefinition<TResources, TSurface>,
  ): this {
    if (this.pipelines.has(definition.id)) {
      throw new Error(`pipeline already registered: ${definition.id}`);
    }
    this.pipelines.set(definition.id, definition as PipelineDefinition<unknown, unknown>);
    return this;
  }

  get<TResources = unknown, TSurface = unknown>(
    id: string,
  ): PipelineDefinition<TResources, TSurface> {
    const definition = this.pipelines.get(id);
    if (!definition) throw new Error(`unknown pipeline: ${id}`);
    return definition as PipelineDefinition<TResources, TSurface>;
  }

  list(): Array<{
    id: string;
    label: string;
    description: string;
    milestones: readonly string[];
    passCount: number;
  }> {
    return [...this.pipelines.values()].map((definition) => ({
      id: definition.id,
      label: definition.label,
      description: definition.description,
      milestones: definition.milestones,
      passCount: definition.passes.length,
    }));
  }

  has(id: string): boolean {
    return this.pipelines.has(id);
  }
}
