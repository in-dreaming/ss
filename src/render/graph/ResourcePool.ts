import type { FrameSignal, HistoryState } from '../../contracts/index.js';

export interface PoolEntry<T> {
  signal: FrameSignal;
  slots: [T, T];
  /** 0 or 1: which slot holds the current frame. */
  current: 0 | 1;
  validFrames: number;
  invalidatedBy: string | null;
}

/**
 * Logical resource pool + history registry (doc 10.1 / 15.1).
 *
 * The graph owns lifetimes; this class owns the physical ping-pong slots and
 * knows when history must be discarded. It is deliberately backend-agnostic:
 * `T` is whatever handle the adapter uses (a three RenderTarget, a GPUTexture...).
 */
export class ResourcePool<T> {
  private readonly entries = new Map<FrameSignal, PoolEntry<T>>();

  register(signal: FrameSignal, a: T, b: T): this {
    if (this.entries.has(signal)) throw new Error(`resource already registered: ${signal}`);
    this.entries.set(signal, { signal, slots: [a, b], current: 0, validFrames: 0, invalidatedBy: null });
    return this;
  }

  has(signal: FrameSignal): boolean {
    return this.entries.has(signal);
  }

  current(signal: FrameSignal): T {
    return this.entry(signal).slots[this.entry(signal).current];
  }

  previous(signal: FrameSignal): T {
    const entry = this.entry(signal);
    return entry.slots[entry.current === 0 ? 1 : 0];
  }

  /** Advance ping-pong. Returns the new write slot. */
  swap(signal: FrameSignal): T {
    const entry = this.entry(signal);
    entry.current = entry.current === 0 ? 1 : 0;
    return entry.slots[entry.current];
  }

  /**
   * Apply per-frame history state. A reset drops the previous slot's validity;
   * otherwise a frame of valid history accrues.
   */
  advance(signal: FrameSignal, history: HistoryState): void {
    const entry = this.entry(signal);
    if (history.resetReason !== null) {
      entry.validFrames = 0;
      entry.invalidatedBy = history.resetReason;
    } else if (entry.validFrames < Number.MAX_SAFE_INTEGER) {
      entry.validFrames += 1;
      entry.invalidatedBy = null;
    }
  }

  validFrames(signal: FrameSignal): number {
    return this.entry(signal).validFrames;
  }

  invalidate(signal: FrameSignal, reason: string): void {
    const entry = this.entry(signal);
    entry.validFrames = 0;
    entry.invalidatedBy = reason;
  }

  /** Alias groups are explicit: AOFilteredDepth must never alias ConservativeHiZ. */
  snapshot(): Array<{
    signal: FrameSignal;
    current: 0 | 1;
    validFrames: number;
    invalidatedBy: string | null;
    aliasGroup: string;
  }> {
    const separated: FrameSignal[] = ['AOFilteredDepth', 'ConservativeHiZ'];
    return [...this.entries.values()]
      .map((entry) => ({
        signal: entry.signal,
        current: entry.current,
        validFrames: entry.validFrames,
        invalidatedBy: entry.invalidatedBy,
        aliasGroup: separated.includes(entry.signal) ? `SEPARATED:${entry.signal}` : `SIGNAL:${entry.signal}`,
      }))
      .sort((a, b) => a.signal.localeCompare(b.signal));
  }

  private entry(signal: FrameSignal): PoolEntry<T> {
    const entry = this.entries.get(signal);
    if (!entry) throw new Error(`unregistered resource: ${signal}`);
    return entry;
  }
}
