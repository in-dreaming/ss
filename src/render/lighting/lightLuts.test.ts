import { describe, expect, it } from 'vitest';
import {
  ClampToEdgeWrapping,
  DataUtils,
  HalfFloatType,
  RepeatWrapping,
  RGBAFormat,
} from 'three/webgpu';
import {
  ANALYTIC_IES_SCALE,
  IES_ATLAS_HEIGHT,
  IES_ATLAS_LAYERS,
  IES_ATLAS_WIDTH,
  IES_AZIMUTH_SAMPLES,
  IES_POLAR_SAMPLES,
  buildIesAtlas,
  fillIesAtlas,
  parseIesProfile,
  parseLm63,
  updateIesAtlas,
} from './lightLuts.js';

/** Header: 1 lamp, 1200 lm, multiplier 1, 5 vertical, 1 horizontal, type C. */
const HEADER = '1 1200 1 5 1 1 2 0 0 0 1 1 0';
const VERTICAL = '0 30 60 90 180';
const HORIZONTAL = '0';
const CANDELA = '50 800 1600 200 0';
const lm63 = (body: string): string => [
  'IESNA:LM-63-1995', '[TEST] unit fixture', 'TILT=NONE', body, '',
].join('\n');

const SIMPLE = lm63([HEADER, VERTICAL, HORIZONTAL, CANDELA].join('\n'));

describe('M1 §1.6 LM-63 parser', () => {
  it('parses a minimal LM-63-1995 web, applying multiplier/ballast', () => {
    const data = parseLm63(SIMPLE);
    expect(data).not.toBeNull();
    expect(data!.lampCount).toBe(1);
    expect(data!.lumens).toBe(1200);
    expect(data!.verticalAngles).toEqual([0, 30, 60, 90, 180]);
    expect(data!.horizontalAngles).toEqual([0]);
    expect(data!.candela[0]).toEqual([50, 800, 1600, 200, 0]);
    expect(data!.photometricType).toBe(1);
  });

  it('rejects truncated / non-numeric input instead of producing a garbage web', () => {
    expect(parseLm63('IESNA:LM-63-1995\nTILT=NONE\n1 2 3')).toBeNull();
    expect(parseLm63(lm63('1 1200 1 5 1 1 2 0 0 0 1 1 0\n0 30 60'))).toBeNull();
  });

  it('consumes a TILT=INCLUDE block and applies the 0-degree factor', () => {
    // tokens: [geometryCode, nPairs, angles(2), factors(2), <13-token header>, ...]
    const withTilt = lm63([
      '1 2', '0 90', '0.5 1', HEADER, VERTICAL, HORIZONTAL, CANDELA,
    ].join('\n')).replace('TILT=NONE', 'TILT=INCLUDE');
    const data = parseLm63(withTilt);
    expect(data).not.toBeNull();
    expect(data!.tiltFactor).toBeCloseTo(0.5, 6);
    expect(data!.verticalAngles).toEqual([0, 30, 60, 90, 180]);
    expect(data!.candela[0]![0]).toBeCloseTo(25, 6); // 50 * 0.5
  });

  it('exposes photometricType so Type B/A goniometer webs can be rejected', () => {
    const typeB = lm63([
      '1 1200 1 5 1 2 2 0 0 0 1 1 0', VERTICAL, HORIZONTAL, CANDELA,
    ].join('\n'));
    const data = parseLm63(typeB);
    expect(data!.photometricType).toBe(2);
    expect(parseIesProfile(typeB)!.photometricType).toBe(2);
  });

  it('treats lumens = -1 as ABSOLUTE photometry (not a 1e-6 reference)', () => {
    const absolute = lm63([
      '1 -1 1 5 1 1 2 0 0 0 1 1 0', VERTICAL, HORIZONTAL, CANDELA,
    ].join('\n'));
    const unmasked = parseIesProfile(absolute, 'unmasked')!;
    expect(unmasked.absolutePhotometry).toBe(true);
    expect(unmasked.declaredLumens).toBe(-1);
    expect(Number.isFinite(unmasked.scale)).toBe(true);
    expect(unmasked.scale).toBeGreaterThan(0.01);
    expect(unmasked.scale).toBeLessThanOrEqual(64);
    // unmasked normalises by PEAK, so peakGain is exactly 1 there; all the
    // photometric headroom lives in iesScale instead of being clipped.
    expect(unmasked.peakGain).toBeCloseTo(1, 6);
    expect(unmasked.scale).toBeGreaterThan(1);
    // masked normalises by the spherical MEAN, so a narrow beam has a real
    // >1 directivity that the gain + iesScale pair must restore.
    const masked = parseIesProfile(absolute, 'masked')!;
    expect(masked.peakGain).toBeGreaterThan(1);
    expect(masked.scale).toBeGreaterThan(1);
  });

  it('gain is a normalised [0,1] distribution, symmetric in azimuth', () => {
    // nH=3 quadrant web -> symmetricPlane folds 0..360 into 0..90.
    const quad = lm63([
      '1 1200 1 5 3 1 2 0 0 0 1 1 0',
      VERTICAL, '0 45 90',
      [
        '50 800 1600 200 0',
        '60 700 1400 180 0',
        '70 600 1200 160 0',
      ].join(' '),
    ].join('\n'));
    const p = parseIesProfile(quad, 'masked')!;
    expect(p.gain.length).toBe(IES_POLAR_SAMPLES * IES_AZIMUTH_SAMPLES);
    let min = Infinity;
    let max = -Infinity;
    for (const g of p.gain) {
      min = Math.min(min, g);
      max = Math.max(max, g);
    }
    expect(min).toBeGreaterThanOrEqual(0);
    expect(max).toBeLessThanOrEqual(1);
    for (let polar = 0; polar < IES_POLAR_SAMPLES; polar += 17) {
      for (let a = 0; a < IES_AZIMUTH_SAMPLES / 2; a += 1) {
        const left = p.gain[polar * IES_AZIMUTH_SAMPLES + a]!;
        const right = p.gain[polar * IES_AZIMUTH_SAMPLES + (IES_AZIMUTH_SAMPLES - 1 - a)]!;
        expect(Math.abs(left - right)).toBeLessThan(1e-6);
      }
    }
  });

  it('analytic fallbacks restore their authored gain with a fixed 2x scale', () => {
    expect(ANALYTIC_IES_SCALE).toBe(2);
  });
});

describe('M1 §1.6 RGBA16F texture_2d_array IES atlas', () => {
  it('is a real 8-layer HalfFloat array texture with clamped polar / repeated azimuth', () => {
    const tex = buildIesAtlas();
    expect(tex.isDataArrayTexture).toBe(true);
    expect(tex.type).toBe(HalfFloatType);
    expect(tex.format).toBe(RGBAFormat);
    expect(tex.wrapS).toBe(ClampToEdgeWrapping);
    expect(tex.wrapT).toBe(RepeatWrapping);
    expect(tex.image.width).toBe(IES_ATLAS_WIDTH);
    expect(tex.image.height).toBe(IES_ATLAS_HEIGHT);
    expect(tex.image.depth).toBe(IES_ATLAS_LAYERS);
    expect(tex.image.data).toBeInstanceOf(Uint16Array);
    expect(tex.image.data!.length)
      .toBe(IES_ATLAS_WIDTH * IES_ATLAS_HEIGHT * IES_ATLAS_LAYERS * 4);
  });

  it('keeps every profile in its OWN layer (hardware isolation, no stacked seam)', () => {
    const data = new Uint16Array(
      IES_ATLAS_WIDTH * IES_ATLAS_HEIGHT * IES_ATLAS_LAYERS * 4,
    );
    const base = parseIesProfile(SIMPLE, 'masked')!;
    // Layer 3 gets a flat 0.25 gain; all other layers use analytic fallbacks.
    const flat = new Float32Array(IES_POLAR_SAMPLES * IES_AZIMUTH_SAMPLES).fill(0.25);
    const profiles = new Array(IES_ATLAS_LAYERS).fill(null);
    profiles[3] = { ...base, gain: flat };
    fillIesAtlas(data, profiles);
    const layerStride = IES_ATLAS_WIDTH * IES_ATLAS_HEIGHT * 4;
    const at = (layer: number, p: number, a: number): number =>
      DataUtils.fromHalfFloat(data[layer * layerStride + (a * IES_ATLAS_WIDTH + p) * 4]!);
    expect(at(3, 0, 0)).toBeCloseTo(0.25, 3);
    expect(at(3, 200, 100)).toBeCloseTo(0.25, 3);
    // Layer 0 is an analytic fallback and MUST NOT carry layer 3's flat gain
    // on either edge of the old stacked-atlas boundary.
    expect(Math.abs(at(0, 0, 0) - 0.25)).toBeGreaterThan(0.01);
    expect(Math.abs(at(2, 200, 127) - 0.25)).toBeGreaterThan(0.01);
    // Alpha marks every texel as valid, including the last layer.
    expect(DataUtils.fromHalfFloat(
      data[(IES_ATLAS_LAYERS - 1) * layerStride + 3]!,
    )).toBeCloseTo(1, 3);
  });

  it('updateIesAtlas mutates the same texture identity in place', () => {
    const tex = buildIesAtlas();
    const before = tex.image.data! as Uint16Array;
    const version = tex.version;
    const base = parseIesProfile(SIMPLE, 'masked')!;
    const zero = new Float32Array(IES_POLAR_SAMPLES * IES_AZIMUTH_SAMPLES);
    updateIesAtlas(tex, [{ ...base, gain: zero }]);
    expect(tex.image.data).toBe(before);
    expect(DataUtils.fromHalfFloat(before[0]!)).toBeCloseTo(0, 4);
    expect(tex.version).toBeGreaterThan(version);
  });
});
