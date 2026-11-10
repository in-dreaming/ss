import {
  FRAME_SIGNALS,
  SCHEMA_VERSION,
  stableStringify,
  type FeatureMatrix,
  type FrameSignal,
  type RendererConfig,
} from '../../contracts/index.js';
import type {
  CompiledGraph,
  CompiledPass,
  PassCondition,
  RenderPassSpec,
  ResourceLifetime,
} from './types.js';

/** Non-cryptographic identity hash. Used for graph/config determinism only. */
export function fnv1a32(text: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

const STAGE_ORDER = [
  'update', 'shadow', 'gbuffer', 'velocity', 'decal', 'hierarchy', 'direct', 'source',
  'transport', 'diffuse', 'reflection', 'specular', 'compose', 'medium',
  'fog', 'fsss', 'transparency', 'temporal', 'post', 'present', 'metrics',
] as const;

const MILESTONE_ORDER = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'] as const;

const SEPARATED_DEPTH_SIGNALS: readonly FrameSignal[] = ['AOFilteredDepth', 'ConservativeHiZ'];

function configValue(config: RendererConfig, path: string): unknown {
  return path.split('.').reduce<unknown>(
    (current, key) => (current && typeof current === 'object'
      ? (current as Record<string, unknown>)[key]
      : undefined),
    config,
  );
}

export function evaluateCondition(condition: PassCondition | undefined, config: RendererConfig): boolean {
  if (!condition || condition.kind === 'always') return true;
  switch (condition.kind) {
    case 'flag':
      return configValue(config, condition.path) === condition.equals;
    case 'milestoneAtMost': {
      // The demo's committed milestone ceiling is M3 (doc 2 / alignment decision).
      const ceiling = MILESTONE_ORDER.indexOf('M3');
      return MILESTONE_ORDER.indexOf(condition.milestone) <= ceiling;
    }
    case 'allOf':
      return condition.conditions.every((entry) => evaluateCondition(entry, config));
    case 'anyOf':
      return condition.conditions.some((entry) => evaluateCondition(entry, config));
  }
}

export interface CompileOptions {
  matrix?: FeatureMatrix;
  /** Extra feature ids that are unsupported on this device/session. */
  unsupportedFeatures?: readonly string[];
}

export interface GraphIssue {
  passId: string;
  code: string;
  message: string;
}

/**
 * Declarative pass graph, SRP-like: a pipeline registers passes once, the graph
 * compiles a deterministic, serialisable plan for a given (config, feature
 * matrix). No pass touches another pass's private texture; all exchange goes
 * through frozen FrameSignals.
 */
export class RenderGraph {
  readonly pipelineId: string;
  private readonly specs: RenderPassSpec[] = [];

  constructor(pipelineId: string, passes: readonly RenderPassSpec[] = []) {
    this.pipelineId = pipelineId;
    for (const pass of passes) this.register(pass);
  }

  register(pass: RenderPassSpec): this {
    if (this.specs.some((entry) => entry.id === pass.id)) {
      throw new Error(`duplicate pass id: ${pass.id}`);
    }
    for (const signal of [...pass.reads, ...pass.writes]) {
      if (!FRAME_SIGNALS.includes(signal)) {
        throw new Error(`${pass.id}: unknown FrameSignal ${signal}`);
      }
    }
    if (pass.writes.length === 0 && pass.stage !== 'present' && pass.stage !== 'metrics' && pass.stage !== 'update') {
      throw new Error(`${pass.id}: a render pass must declare at least one output signal`);
    }
    this.specs.push(pass);
    return this;
  }

  /** Static structural validation, independent of any config. */
  validate(): GraphIssue[] {
    const issues: GraphIssue[] = [];
    const producers = new Map<FrameSignal, string[]>();
    for (const spec of this.specs) {
      for (const signal of spec.writes) {
        const list = producers.get(signal) ?? [];
        list.push(spec.id);
        producers.set(signal, list);
      }
      for (const signal of spec.reads) {
        if (spec.writes.includes(signal) && !spec.usesHistory) {
          issues.push({ passId: spec.id, code: 'SELF_READ', message: `${spec.id} reads a signal it writes without usesHistory` });
        }
      }
      for (const signal of SEPARATED_DEPTH_SIGNALS) {
        if (spec.writes.includes(signal) && SEPARATED_DEPTH_SIGNALS.some((other) => other !== signal && spec.writes.includes(other))) {
          issues.push({ passId: spec.id, code: 'DEPTH_ALIAS', message: `${spec.id} must not alias AOFilteredDepth and ConservativeHiZ` });
        }
      }
    }
    for (const [signal, list] of producers) {
      if (list.length > 1) {
        issues.push({ passId: list.join('+'), code: 'MULTI_WRITER', message: `${signal} is written by ${list.length} passes` });
      }
      if (!this.specs.some((spec) => spec.reads.includes(signal)) && signal !== 'FinalHDR') {
        issues.push({ passId: list[0] ?? '?', code: 'DEAD_OUTPUT', message: `${signal} is never consumed` });
      }
    }
    for (const spec of this.specs) {
      for (const signal of spec.reads) {
        if (!producers.has(signal)) {
          issues.push({ passId: spec.id, code: 'MISSING_PRODUCER', message: `${signal} has no producer pass` });
        }
      }
    }
    return issues;
  }

  /**
   * Compile a plan: condition/filter -> dependency topological sort -> resource
   * lifetimes -> timing groups. Deterministic for a given config hash.
   */
  compile(config: RendererConfig, options: CompileOptions = {}): CompiledGraph {
    const unsupported = new Set<string>([
      ...(options.matrix?.features ?? [])
        .filter((entry) => entry.status === 'unsupported' || entry.status === 'unavailable')
        .map((entry) => entry.id),
      ...(options.unsupportedFeatures ?? []),
    ]);

    const disabled: { id: string; reason: string }[] = [];
    const active = this.specs.filter((spec) => {
      const blockedFeature = spec.requiresFeatures?.find((id) => unsupported.has(id));
      if (blockedFeature) {
        disabled.push({ id: spec.id, reason: `feature ${blockedFeature} is unsupported/unavailable` });
        return false;
      }
      if (!evaluateCondition(spec.condition, config)) {
        disabled.push({ id: spec.id, reason: 'config condition not met' });
        return false;
      }
      if (spec.qualityProfile !== 'both') {
        const strict = config.inputMode === 'strict_screen';
        if (strict && spec.qualityProfile !== 'strict_screen') {
          disabled.push({ id: spec.id, reason: 'presentation-only pass excluded in strict_screen' });
          return false;
        }
        if (!strict && spec.qualityProfile !== 'presentation') {
          disabled.push({ id: spec.id, reason: 'strict-only pass excluded outside strict_screen' });
          return false;
        }
      }
      return true;
    });

    const activeIds = new Set(active.map((spec) => spec.id));
    // Reads of signals whose producer was disabled make the consumer disabled too.
    let changed = true;
    const produced = new Set<FrameSignal>(active.flatMap((spec) => spec.writes));
    while (changed) {
      changed = false;
      for (const spec of [...active]) {
        const missing = spec.reads.filter((signal) => !produced.has(signal));
        if (missing.length > 0) {
          disabled.push({ id: spec.id, reason: `upstream signal unavailable: ${missing.join(', ')}` });
          active.splice(active.indexOf(spec), 1);
          activeIds.delete(spec.id);
          for (const signal of spec.writes) produced.delete(signal);
          changed = true;
        }
      }
    }

    // Stable topological order by (stage, longest dependency depth, id).
    const bySignal = new Map<FrameSignal, RenderPassSpec>();
    for (const spec of active) for (const signal of spec.writes) bySignal.set(signal, spec);

    const memo = new Map<string, number>();
    const visiting = new Set<string>();
    const depthOf = (spec: RenderPassSpec): number => {
      const cached = memo.get(spec.id);
      if (cached !== undefined) return cached;
      if (visiting.has(spec.id)) throw new Error(`RenderGraph cycle through ${spec.id}`);
      visiting.add(spec.id);
      let depth = 0;
      for (const signal of spec.reads) {
        const upstream = bySignal.get(signal);
        if (upstream && upstream.id !== spec.id && activeIds.has(upstream.id)) {
          depth = Math.max(depth, depthOf(upstream) + 1);
        }
      }
      visiting.delete(spec.id);
      memo.set(spec.id, depth);
      return depth;
    };

    const ordered = [...active].sort((a, b) => {
      const stage = STAGE_ORDER.indexOf(a.stage) - STAGE_ORDER.indexOf(b.stage);
      if (stage !== 0) return stage;
      const depth = depthOf(a) - depthOf(b);
      if (depth !== 0) return depth;
      return a.id.localeCompare(b.id);
    });

    const passes: CompiledPass[] = ordered.map((spec, order) => ({ ...spec, order }));

    const resources: ResourceLifetime[] = [];
    for (const spec of passes) {
      for (const signal of spec.writes) {
        const consumers = passes.filter((candidate) => candidate.reads.includes(signal));
        const indices = [spec.order, ...consumers.map((candidate) => candidate.order)];
        const aliasGroup = SEPARATED_DEPTH_SIGNALS.includes(signal) ? `SEPARATED:${signal}` : `SIGNAL:${signal}`;
        resources.push({
          signal,
          producedBy: spec.id,
          consumedBy: consumers.map((candidate) => candidate.id),
          firstUse: Math.min(...indices),
          lastUse: Math.max(...indices),
          extent: spec.extent,
          aliasGroup,
        });
      }
    }
    resources.sort((a, b) => a.signal.localeCompare(b.signal));

    const gateNotes: string[] = [];
    for (const milestone of MILESTONE_ORDER.slice(0, 4)) {
      const all = this.specs.filter((spec) => spec.milestone === milestone);
      const off = disabled.filter((entry) => all.some((spec) => spec.id === entry.id));
      if (off.length > 0) {
        gateNotes.push(`${milestone}: ${off.length}/${all.length} passes disabled (${off.map((entry) => entry.id).join(', ')})`);
      }
    }

    return {
      pipelineId: this.pipelineId,
      schemaVersion: SCHEMA_VERSION,
      configHash: fnv1a32(stableStringify(config)),
      inputMode: config.inputMode,
      passes,
      resources,
      timingGroups: [...new Set(passes.map((pass) => pass.timingGroup))],
      disabled,
      gateNotes,
    };
  }

  get specsSnapshot(): readonly RenderPassSpec[] {
    return [...this.specs];
  }
}
