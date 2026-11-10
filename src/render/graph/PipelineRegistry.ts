import type { PipelineDefinition } from './types.js';

/**
 * Multi-pipeline registry (SRP-like). Pipelines never mutate a shared global
 * renderer; each definition owns its own pass list and executors.
 */
export class PipelineRegistry {
  private readonly pipelines = new Map<string, PipelineDefinition<never>>();

  register<T>(definition: PipelineDefinition<T>): this {
    if (this.pipelines.has(definition.id)) {
      throw new Error(`pipeline already registered: ${definition.id}`);
    }
    this.pipelines.set(definition.id, definition as PipelineDefinition<never>);
    return this;
  }

  get<T = unknown>(id: string): PipelineDefinition<T> {
    const definition = this.pipelines.get(id);
    if (!definition) throw new Error(`unknown pipeline: ${id}`);
    return definition as unknown as PipelineDefinition<T>;
  }

  list(): Array<{ id: string; label: string; description: string; milestones: readonly string[]; passCount: number }> {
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
