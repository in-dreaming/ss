import type { HistoryState } from '../../contracts/index.js';
import type { GraphSignal } from './types.js';

export interface PoolEntry<T> {
  signal: GraphSignal;
  slots: [T, T];
  /** 0 or 1: which slot holds the current frame. */
  current: 0 | 1;
  validFrames: number;
  invalidatedBy: string | null;
  /** Optional fallback/passthrough override active when producer pass is skipped. */
  override: T | null;
}

/**
 * Logical & physical resource pool + history registry (doc 10.1 / 15.1).
 *
 * The graph owns lifetimes and fallback rules; this class owns the physical
 * GPU handles (RenderTargets / GPUTextures), ping-pong slots, history validity,
 * and fallback/alias overrides when conditional compilation disables a pass.
 */
export class ResourcePool<T> {
  private readonly entries = new Map<GraphSignal, PoolEntry<T>>();

  register(signal: GraphSignal, a: T, b: T = a): this {
    if (this.entries.has(signal)) throw new Error(`resource already registered: ${signal}`);
    this.entries.set(signal, {
      signal,
      slots: [a, b],
      current: 0,
      validFrames: 0,
      invalidatedBy: null,
      override: null,
    });
    return this;
  }

  registerSingle(signal: GraphSignal, handle: T): this {
    return this.register(signal, handle, handle);
  }

  /** Replace a single-slot handle in place (e.g. after GPU-resampled dynamic resize) and return the prior handle. */
  replaceSingle(signal: GraphSignal, handle: T): T {
    const entry = this.entry(signal);
    const prev = entry.slots[entry.current];
    entry.slots[0] = handle;
    entry.slots[1] = handle;
    entry.current = 0;
    return prev;
  }

  /**
   * Zero-copy ping-pong exchange between two single-slot signals (e.g. swapping
   * `temporal:ResolvedOpaque` and `TemporalHistory` at frame end without a
   * fullscreen GPU blit pass).
   */
  exchange(a: GraphSignal, b: GraphSignal): void {
    const entryA = this.entry(a);
    const entryB = this.entry(b);
    const handleA = entryA.slots[entryA.current];
    const handleB = entryB.slots[entryB.current];
    entryA.slots[0] = handleB;
    entryA.slots[1] = handleB;
    entryA.current = 0;
    entryB.slots[0] = handleA;
    entryB.slots[1] = handleA;
    entryB.current = 0;
  }

  has(signal: GraphSignal): boolean {
    return this.entries.has(signal);
  }

  current(signal: GraphSignal): T {
    const entry = this.entry(signal);
    return entry.slots[entry.current];
  }

  previous(signal: GraphSignal): T {
    const entry = this.entry(signal);
    return entry.slots[entry.current === 0 ? 1 : 0];
  }

  /**
   * Resolve the active readable handle for `signal`: returns the fallback/alias
   * override if set (e.g. when a pass is conditionally skipped), else `current()`.
   */
  resolve(signal: GraphSignal): T {
    const entry = this.entry(signal);
    return entry.override !== null ? entry.override : entry.slots[entry.current];
  }

  /** Bind or clear a fallback/passthrough handle for a skipped or aliased pass. */
  setOverride(signal: GraphSignal, handle: T | null): void {
    this.entry(signal).override = handle;
  }

  hasOverride(signal: GraphSignal): boolean {
    return this.entry(signal).override !== null;
  }

  clearOverrides(): void {
    for (const entry of this.entries.values()) {
      entry.override = null;
    }
  }

  /** Advance ping-pong. Returns the new write slot. */
  swap(signal: GraphSignal): T {
    const entry = this.entry(signal);
    entry.current = entry.current === 0 ? 1 : 0;
    return entry.slots[entry.current];
  }

  /**
   * Apply per-frame history state. A reset drops the previous slot's validity;
   * otherwise a frame of valid history accrues.
   */
  advance(signal: GraphSignal, history: HistoryState): void {
    const entry = this.entry(signal);
    if (history.resetReason !== null) {
      entry.validFrames = 0;
      entry.invalidatedBy = history.resetReason;
    } else if (entry.validFrames < Number.MAX_SAFE_INTEGER) {
      entry.validFrames += 1;
      entry.invalidatedBy = null;
    }
  }

  validFrames(signal: GraphSignal): number {
    return this.entry(signal).validFrames;
  }

  invalidate(signal: GraphSignal, reason: string): void {
    const entry = this.entry(signal);
    entry.validFrames = 0;
    entry.invalidatedBy = reason;
  }

  invalidateAll(reason: string): void {
    for (const entry of this.entries.values()) {
      entry.validFrames = 0;
      entry.invalidatedBy = reason;
    }
  }

  signals(): GraphSignal[] {
    return [...this.entries.keys()];
  }

  /** Dispose all unique physical handles owned by this pool. */
  disposeAll(disposeHandle: (handle: T) => void): void {
    const seen = new Set<T>();
    for (const entry of this.entries.values()) {
      for (const slot of entry.slots) {
        if (!seen.has(slot)) {
          seen.add(slot);
          disposeHandle(slot);
        }
      }
    }
    this.entries.clear();
  }

  /** Alias groups are explicit: AOFilteredDepth must never alias ConservativeHiZ. */
  snapshot(): Array<{
    signal: GraphSignal;
    current: 0 | 1;
    validFrames: number;
    invalidatedBy: string | null;
    overridden: boolean;
    aliasGroup: string;
  }> {
    const separated: readonly GraphSignal[] = ['AOFilteredDepth', 'ConservativeHiZ'];
    return [...this.entries.values()]
      .map((entry) => ({
        signal: entry.signal,
        current: entry.current,
        validFrames: entry.validFrames,
        invalidatedBy: entry.invalidatedBy,
        overridden: entry.override !== null,
        aliasGroup: separated.includes(entry.signal) ? `SEPARATED:${entry.signal}` : `SIGNAL:${entry.signal}`,
      }))
      .sort((a, b) => a.signal.localeCompare(b.signal));
  }

  private entry(signal: GraphSignal): PoolEntry<T> {
    const entry = this.entries.get(signal);
    if (!entry) throw new Error(`unregistered resource: ${signal}`);
    return entry;
  }
}
