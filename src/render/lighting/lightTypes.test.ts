import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { ReplayFrame } from '../../contracts/index.js';
import {
  COOKIE_MAX_LOD,
  FLAG_CAST_SHADOW,
  FLAG_COOKIE_ORTHO,
  FLAG_EMISSIVE_PROXY,
  FLAG_HAS_COOKIE,
  FLAG_IS_TRI,
  FLAG_TWO_SIDED,
  LIGHT_STRIDE,
  SUN_LIGHT_ID,
  effectiveIntensity,
  LightDatabase,
  makeSun,
  type LightSpec,
} from './lightTypes.js';

const SUN = makeSun([0.4, 0.8, 0.3], [1, 1, 1], 2, 0.0045, true);

function camera(x = 0, y = 2, z = 8): PerspectiveCamera {
  const cam = new PerspectiveCamera(60, 16 / 9, 0.05, 1000);
  cam.position.set(x, y, z);
  cam.lookAt(0, 1, -8);
  cam.updateMatrixWorld(true);
  return cam;
}

function replay(lights: readonly Record<string, unknown>[]): ReplayFrame {
  return { lights: lights.map((light) => ({ frame: 0, ...light })) } as unknown as ReplayFrame;
}

const POINT: LightSpec = {
  id: 'a_point', kind: 'point', enabled: true, intensity: 3,
  color: [1, 0.8, 0.6], position: [1, 2, -8], range: 9,
};

describe('M1 §1.1 LightDatabase', () => {
  it('keeps one light buffer slot per LIGHT_STRIDE vec4 row', () => {
    expect(LIGHT_STRIDE).toBe(8);
    const db = new LightDatabase();
    db.setSceneLights([POINT]);
    const result = db.update(camera(), SUN, undefined, new Map());
    expect(result.lightCount).toBe(2);
    // v0.w is the type code; sun is sorted first (kind code 0).
    expect(db.cpuData[3]).toBe(0);
    expect(db.cpuData[LIGHT_STRIDE * 4 + 3]).toBe(1);
  });

  it('merges a legacy directional replay light INTO the sun (no double billing)', () => {
    const db = new LightDatabase();
    const specs = db.collectSpecs(SUN, replay([{
      lightId: 'legacy_sun', enabled: true, intensity: 5,
      position: [0.4, 0.8, 0.3], color: [1, 1, 1],
    }]));
    expect(specs.filter((s) => s.kind === 'directional')).toHaveLength(1);
    expect(specs[0]!.id).toBe(SUN_LIGHT_ID);
    expect(specs[0]!.intensity).toBe(5);
    // A directional replay light must not inherit the sun default shadow flag
    // when the replay omits it, and must not create a second sun.
    expect(specs).toHaveLength(1);
  });

  it('does NOT merge replay lights explicitly typed as point/spot/rect', () => {
    const db = new LightDatabase();
    const specs = db.collectSpecs(SUN, replay([{
      lightId: 'a_point', enabled: true, intensity: 4,
      position: [1, 2, -8], color: [1, 1, 1], type: 'point', range: 9,
    }]));
    expect(specs.map((s) => s.id)).toEqual([SUN_LIGHT_ID, 'a_point']);
  });

  it('honours a capacity budget and sorts deterministically', () => {
    const db = new LightDatabase();
    db.setSceneLights([
      { ...POINT, id: 'z_point' },
      { ...POINT, id: 'b_point' },
      { ...POINT, id: 'a_point' },
    ]);
    const all = db.collectSpecs(SUN, undefined);
    expect(all.map((s) => s.id)).toEqual([SUN_LIGHT_ID, 'a_point', 'b_point', 'z_point']);
    expect(db.collectSpecs(SUN, undefined, 2)).toHaveLength(2);
  });

  it('lightingRevision is WORLD-space: camera motion does not invalidate history', () => {
    const db = new LightDatabase();
    db.setSceneLights([POINT]);
    const first = db.update(camera(0, 2, 8), SUN, undefined, new Map());
    const viewBefore = db.packed.find((p) => p.spec.id === 'a_point')!.positionView.clone();
    const second = db.update(camera(6, 3, 4), SUN, undefined, new Map());
    const viewAfter = db.packed.find((p) => p.spec.id === 'a_point')!.positionView.clone();
    expect(second.changed).toBe(false);
    expect(second.revision).toBe(first.revision);
    expect(viewBefore.distanceTo(viewAfter)).toBeGreaterThan(0.01);
  });

  it('lightingRevision DOES advance on an actual light edit', () => {
    const db = new LightDatabase();
    db.setSceneLights([POINT]);
    const first = db.update(camera(), SUN, undefined, new Map());
    db.setSceneLights([{ ...POINT, intensity: 9 }]);
    const second = db.update(camera(), SUN, undefined, new Map());
    expect(second.changed).toBe(true);
    expect(second.revision).toBe(first.revision + 1);
  });

  it('rect tangent frame is right-handed: right x up = +emission axis (Critical 1)', () => {
    const db = new LightDatabase();
    db.setSceneLights([{
      id: 'a_rect', kind: 'rect', enabled: true, intensity: 4,
      color: [1, 1, 1], position: [0, 3, -8], direction: [0, -1, 0],
      width: 2, height: 1, twoSided: false,
    }]);
    db.update(camera(), SUN, undefined, new Map());
    const rect = db.packed.find((p) => p.spec.id === 'a_rect')!;
    const cross = new Vector3().crossVectors(rect.rightView, rect.upView);
    // Copying three.js's (right, up, forward) winding verbatim would yield
    // -axis and make the single-sided rect emit zero into the forward lobe.
    expect(cross.dot(rect.axisView)).toBeGreaterThan(0.99);
    expect(Math.abs(cross.length() - 1)).toBeLessThan(1e-5);
  });

  it('§1.7 packs v7 as a REAL cookie slot and v6.w as a bitfield', () => {
    const db = new LightDatabase();
    db.setSceneLights([{
      ...POINT,
      width: 2, height: 1,
      cookieId: 2, cookieOrtho: true, penumbraSoftness: 0.3,
      twoSided: true, emissiveProxyCoupled: true,
    }]);
    db.update(camera(), SUN, undefined, new Map());
    const base = db.packed.findIndex((p) => p.spec.id === 'a_point') * LIGHT_STRIDE * 4;
    const flags = db.cpuData[base + 27]!;
    expect(flags).toBe(
      FLAG_CAST_SHADOW | FLAG_TWO_SIDED | FLAG_HAS_COOKIE
      | FLAG_COOKIE_ORTHO | FLAG_EMISSIVE_PROXY,
    );
    // v7: cookieTexIndex | cookieMaxLod | cookieAspect | penumbraSoftness
    expect(db.cpuData[base + 28]).toBe(2);
    expect(db.cpuData[base + 29]).toBe(COOKIE_MAX_LOD);
    expect(db.cpuData[base + 30]).toBeCloseTo(2, 5); // aspect = halfWidth / halfHeight
    expect(db.cpuData[base + 31]).toBeCloseTo(0.3, 5);
  });

  it('§1.7 folds photometric units on the CPU (lm -> cd / nt)', () => {
    const lmPoint: LightSpec = { ...POINT, intensity: 12, unit: 'lm' };
    expect(effectiveIntensity(lmPoint)).toBeCloseTo(12 / (4 * Math.PI), 6);
    expect(effectiveIntensity({ ...POINT, intensity: 12, unit: 'cd' })).toBe(12);
    const lmRect: LightSpec = {
      ...POINT, kind: 'rect', intensity: 20, unit: 'lm', width: 2, height: 1,
    };
    expect(effectiveIntensity(lmRect)).toBeCloseTo(20 / (Math.PI * 2), 6);
    expect(effectiveIntensity({ ...lmRect, twoSided: true }))
      .toBeCloseTo(20 / (2 * Math.PI * 2), 6);
    // A 3-vertex triangle emitter has half the area of its bounding rect, so
    // the same lumen flux produces twice the surface luminance (nits) and sets FLAG_IS_TRI.
    const lmTri: LightSpec = { ...lmRect, shape: 'tri' };
    expect(effectiveIntensity(lmTri)).toBeCloseTo(2 * effectiveIntensity(lmRect), 6);
    const db = new LightDatabase();
    db.setSceneLights([lmTri]);
    db.update(camera(), SUN, undefined, new Map());
    const triIdx = db.packed.findIndex((p) => p.spec.id === lmTri.id) * LIGHT_STRIDE * 4;
    expect((db.cpuData[triIdx + 27]! & FLAG_IS_TRI)).toBe(FLAG_IS_TRI);
  });

  it('§1.7 hemisphere fill packs ground colour into v3.xyz', () => {
    const db = new LightDatabase();
    db.setSceneLights([{
      ...POINT, kind: 'hemisphere', intensity: 0.4,
      groundColor: [0.3, 0.2, 0.1],
    }]);
    db.update(camera(), SUN, undefined, new Map());
    const base = db.packed.findIndex((p) => p.spec.id === 'a_point') * LIGHT_STRIDE * 4;
    expect(db.cpuData[base + 0]).toBe(0); // global lights have no view position
    expect(db.cpuData[base + 12]).toBeCloseTo(0.3, 5);
    expect(db.cpuData[base + 13]).toBeCloseTo(0.2, 5);
    expect(db.cpuData[base + 14]).toBeCloseTo(0.1, 5);
  });
});
