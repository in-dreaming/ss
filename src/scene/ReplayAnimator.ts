import type { Replay, ReplayFrame } from '../contracts/index.js';
import type { MeshRenderItem } from '../platform/three/createPlatform.js';

interface AnimatedEntry {
  readonly item: MeshRenderItem;
  readonly baseX: number;
  prevX: number;
}

/**
 * Drives replay-authored rigid mesh animations and writes per-frame screen-UV
 * velocity into each adapted material's `motionUniform` seam (never reaching
 * into pipeline-private `material.userData`).
 */
export class ReplayAnimator {
  private entries: AnimatedEntry[] = [];

  bind(items: readonly MeshRenderItem[]): void {
    this.entries = items.map((item) => ({
      item,
      baseX: item.mesh.position.x,
      prevX: item.mesh.position.x,
    }));
  }

  clear(): void {
    this.entries = [];
  }

  drive(
    replayFrame: ReplayFrame,
    replaySpec: Replay | null,
    frameIndex: number,
    active: boolean,
  ): void {
    if (this.entries.length === 0) return;
    const frameCount = replaySpec?.frameCount ?? 1;
    const localFrame = frameIndex % frameCount;

    for (const entry of this.entries) {
      const state = replayFrame.animations.find((a) => a.objectId === entry.item.id);
      const motion = entry.item.adapted.motionUniform;
      if (!active || state?.paused) {
        entry.item.mesh.position.x = entry.baseX;
        entry.prevX = entry.baseX;
        motion?.value.set(0, 0);
        continue;
      }

      let phase = state?.phase ?? 0;
      if (replaySpec) {
        const keys = replaySpec.animations
          .filter((a) => a.objectId === entry.item.id)
          .sort((a, b) => a.frame - b.frame);
        if (keys.length > 0) {
          let lower = keys[0]!;
          let upper = lower;
          for (const key of keys) {
            if (key.frame <= localFrame) lower = key;
            if (key.frame > localFrame) {
              upper = key;
              break;
            }
            upper = key;
          }
          const span = upper.frame - lower.frame;
          const t = span > 0 ? (localFrame - lower.frame) / span : 0;
          phase = lower.phase + (upper.phase - lower.phase) * t;
        }
      }

      const x = entry.baseX + Math.sin(phase * Math.PI * 2) * 0.8;
      entry.item.mesh.position.x = x;
      const dx = x - entry.prevX;
      entry.prevX = x;
      const uvDx = Math.max(-0.02, Math.min(0.02, dx * 0.35));
      motion?.value.set(uvDx, 0);
    }
  }
}
