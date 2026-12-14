/**
 * §6.4 / §6.5 Extended PBR MaterialRecord GPU Storage Table.
 *
 * Keeps the baseline 4-MRT GBuffer at exactly 24 B/sample while supporting
 * Clearcoat, Sheen, Anisotropy, Iridescence, SkinDiffusion profiles and
 * Hair Cards via a compact 6-bit `materialId` (`0..63`) packed in `G1.a`.
 *
 * Slot 0 is always the standard metallic-roughness PBR record (all extensions 0).
 * Slots 1..63 hold per-material extended parameters (`4 x vec4` per slot = 4 KiB).
 */
import type { WebGPURenderer } from 'three/webgpu';
import {
  StorageBufferAttribute,
  clamp,
  disposeStorageAttributes,
  storage,
  uint,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';

export const MAX_MATERIAL_RECORDS = 64;
export const MATERIAL_RECORD_STRIDE = 4; // 4 x vec4 = 16 floats per record

export interface MaterialRecordParams {
  readonly clearcoat: number;
  readonly clearcoatRoughness: number;
  readonly sheen: number;
  readonly sheenRoughness: number;
  readonly sheenColor: readonly [number, number, number];
  readonly anisotropy: number;
  readonly anisotropyRotation: number;
  readonly iridescence: number;
  readonly iridescenceIOR: number;
  readonly iridescenceThickness: number;
  readonly subsurfaceRadius: number;
  readonly subsurfaceThickness: number;
  readonly subsurfaceColor: readonly [number, number, number];
  readonly hairShift: number;
  readonly hairSecondaryTint: number;
}

export const DEFAULT_MATERIAL_RECORD: MaterialRecordParams = {
  clearcoat: 0,
  clearcoatRoughness: 0.08,
  sheen: 0,
  sheenRoughness: 0.5,
  sheenColor: [1, 1, 1],
  anisotropy: 0,
  anisotropyRotation: 0,
  iridescence: 0,
  iridescenceIOR: 1.3,
  iridescenceThickness: 300,
  subsurfaceRadius: 0,
  subsurfaceThickness: 0.15,
  subsurfaceColor: [1.0, 0.36, 0.22],
  hairShift: 0.1,
  hairSecondaryTint: 0.65,
};

export interface MaterialRecordTsl {
  /** (clearcoat, clearcoatRoughness, sheen, sheenRoughness) */
  readonly m0: TslNode;
  /** (sheenColor.rgb, anisotropy) */
  readonly m1: TslNode;
  /** (anisotropyRotation, iridescence, iridescenceIOR, iridescenceThicknessNm) */
  readonly m2: TslNode;
  /** (subsurfaceRadius, subsurfaceThickness, hairShift, hairSecondaryTint) */
  readonly m3: TslNode;
}

export interface MaterialRecordStats {
  readonly activeRecords: number;
  readonly hasSkin: boolean;
  readonly hasExtendedPbr: boolean;
  readonly hasHair: boolean;
  readonly revision: number;
}

/** Check if a surface descriptor requires a non-zero MaterialRecord slot. */
export function hasExtendedSurfaceFeatures(desc: PbrSurfaceDesc): {
  readonly needsRecord: boolean;
  readonly isSkin: boolean;
  readonly isHair: boolean;
  readonly isExtendedBrdf: boolean;
} {
  const isSkin = (desc.subsurfaceRadius ?? 0) > 0.0001 || (desc.skinProfile ?? 0) > 0;
  const isHair = desc.isHair === true;
  const isExtendedBrdf = (desc.clearcoat ?? 0) > 0.001
    || (desc.sheen ?? 0) > 0.001
    || Math.abs(desc.anisotropy ?? 0) > 0.001
    || (desc.iridescence ?? 0) > 0.001;
  return {
    needsRecord: isSkin || isHair || isExtendedBrdf || (desc.thinDiffuseTransmission ?? 0) > 0 || !!desc.materialRecordTag,
    isSkin,
    isHair,
    isExtendedBrdf,
  };
}

function recordKey(p: MaterialRecordParams): string {
  const r3 = (x: number): number => Math.round(x * 1000);
  return [
    r3(p.clearcoat), r3(p.clearcoatRoughness),
    r3(p.sheen), r3(p.sheenRoughness),
    r3(p.sheenColor[0]), r3(p.sheenColor[1]), r3(p.sheenColor[2]),
    r3(p.anisotropy), r3(p.anisotropyRotation),
    r3(p.iridescence), r3(p.iridescenceIOR), Math.round(p.iridescenceThickness),
    r3(p.subsurfaceRadius), r3(p.subsurfaceThickness),
    r3(p.hairShift), r3(p.hairSecondaryTint),
  ].join('|');
}

export class MaterialRecordDatabase {
  readonly data = new Float32Array(MAX_MATERIAL_RECORDS * MATERIAL_RECORD_STRIDE * 4);
  readonly attribute: TslStorageAttribute;
  readonly bufferRead: TslStorageNode;

  private readonly keyToSlot = new Map<string, number>();
  private nextSlot = 1;
  private skinActive = false;
  private extendedActive = false;
  private hairActive = false;
  private revisionCounter = 1;

  constructor() {
    this.attribute = new StorageBufferAttribute(
      this.data,
      4,
    );
    this.bufferRead = storage(
      this.attribute,
      'vec4',
      MAX_MATERIAL_RECORDS * MATERIAL_RECORD_STRIDE,
    ).toReadOnly();
    this.writeSlot(0, DEFAULT_MATERIAL_RECORD);
  }

  get activeCount(): number {
    return this.nextSlot;
  }

  get hasSkin(): boolean {
    return this.skinActive;
  }

  get hasExtendedPbr(): boolean {
    return this.extendedActive;
  }

  get hasHair(): boolean {
    return this.hairActive;
  }

  get revision(): number {
    return this.revisionCounter;
  }

  /** Reset table when a new scene is loaded. Slot 0 remains default standard PBR. */
  reset(): void {
    this.data.fill(0);
    this.keyToSlot.clear();
    this.nextSlot = 1;
    this.skinActive = false;
    this.extendedActive = false;
    this.hairActive = false;
    this.writeSlot(0, DEFAULT_MATERIAL_RECORD);
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
  }

  /** Register a surface descriptor and return its 5-bit `materialId` (`0..31`). */
  registerSurface(desc: PbrSurfaceDesc): number {
    const flags = hasExtendedSurfaceFeatures(desc);
    if (!flags.needsRecord) return 0;

    if (flags.isSkin) this.skinActive = true;
    if (flags.isExtendedBrdf) this.extendedActive = true;
    if (flags.isHair) this.hairActive = true;

    const params: MaterialRecordParams = {
      clearcoat: Math.max(0, Math.min(1, desc.clearcoat ?? 0)),
      clearcoatRoughness: Math.max(0.03, Math.min(1, desc.clearcoatRoughness ?? 0.08)),
      sheen: Math.max(0, Math.min(1, desc.sheen ?? 0)),
      sheenRoughness: Math.max(0.05, Math.min(1, desc.sheenRoughness ?? 0.45)),
      sheenColor: desc.sheenColor ?? [1, 1, 1],
      anisotropy: Math.max(-1, Math.min(1, desc.anisotropy ?? 0)),
      anisotropyRotation: desc.anisotropyRotation ?? 0,
      iridescence: Math.max(0, Math.min(1, desc.iridescence ?? 0)),
      iridescenceIOR: Math.max(1.0, Math.min(2.6, desc.iridescenceIOR ?? 1.35)),
      iridescenceThickness: Math.max(50, Math.min(1200, desc.iridescenceThickness ?? 380)),
      // A positive radius describes a thick subsurface medium. A leaf uses the
      // negative range to store its thin-sheet diffuse transmission in this slot.
      subsurfaceRadius: flags.isSkin
        ? Math.max(0, Math.min(.25, desc.subsurfaceRadius ?? .025))
        : -Math.min(1, Math.max(0, desc.thinDiffuseTransmission ?? 0)),
      subsurfaceThickness: Math.max(0.005, Math.min(2.0, desc.subsurfaceThickness ?? 0.12)),
      subsurfaceColor: desc.subsurfaceColor ?? [1.0, 0.36, 0.22],
      hairShift: Math.max(-0.5, Math.min(0.5, desc.hairShift ?? 0.1)),
      hairSecondaryTint: Math.max(0, Math.min(1, desc.hairSecondaryTint ?? 0.65)),
    };

    const key = desc.materialRecordTag ? JSON.stringify([desc.materialRecordTag, recordKey(params)]) : recordKey(params);
    const existing = this.keyToSlot.get(key);
    if (existing !== undefined) return existing;

    if (this.nextSlot >= MAX_MATERIAL_RECORDS) {
      console.warn(
        `[MaterialRecordDatabase] exceeded ${MAX_MATERIAL_RECORDS} slots; falling back to default PBR slot 0`,
      );
      return 0;
    }
    const slot = this.nextSlot++;
    this.keyToSlot.set(key, slot);
    this.writeSlot(slot, params);
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
    return slot;
  }

  private writeSlot(slot: number, p: MaterialRecordParams): void {
    const base = slot * MATERIAL_RECORD_STRIDE * 4;
    // m0: clearcoat, clearcoatRoughness, sheen, sheenRoughness
    this.data[base + 0] = p.clearcoat;
    this.data[base + 1] = p.clearcoatRoughness;
    this.data[base + 2] = p.sheen;
    this.data[base + 3] = p.sheenRoughness;
    // m1: sheenColor.rgb, anisotropy
    this.data[base + 4] = p.sheenColor[0];
    this.data[base + 5] = p.sheenColor[1];
    this.data[base + 6] = p.sheenColor[2];
    this.data[base + 7] = p.anisotropy;
    // m2: anisotropyRotation, iridescence, iridescenceIOR, iridescenceThicknessNm
    this.data[base + 8] = p.anisotropyRotation;
    this.data[base + 9] = p.iridescence;
    this.data[base + 10] = p.iridescenceIOR;
    this.data[base + 11] = p.iridescenceThickness;
    // m3: subsurfaceRadius, subsurfaceThickness, hairShift, hairSecondaryTint
    this.data[base + 12] = p.subsurfaceRadius;
    this.data[base + 13] = p.subsurfaceThickness;
    this.data[base + 14] = p.hairShift;
    this.data[base + 15] = p.hairSecondaryTint;
  }

  /** TSL lookup of all 4 vec4 fields for a 5-bit `materialId` (`0..31`). */
  readRecordTsl(materialId: TslNode): MaterialRecordTsl {
    const slot = uint(clamp(materialId, 0, MAX_MATERIAL_RECORDS - 1));
    const base = slot.mul(MATERIAL_RECORD_STRIDE);
    return {
      m0: this.bufferRead.element(base),
      m1: this.bufferRead.element(base.add(1)),
      m2: this.bufferRead.element(base.add(2)),
      m3: this.bufferRead.element(base.add(3)),
    };
  }

  getStats(): MaterialRecordStats {
    return {
      activeRecords: this.nextSlot,
      hasSkin: this.skinActive,
      hasExtendedPbr: this.extendedActive,
      hasHair: this.hairActive,
      revision: this.revisionCounter,
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [this.attribute]);
    this.keyToSlot.clear();
  }
}
