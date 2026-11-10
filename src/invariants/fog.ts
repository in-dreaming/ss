/**
 * Analytic fog reference for T10 (doc 12) and the compositing invariants in
 * doc 8/9. These are CPU references, NOT the GPU implementation. P2 must
 * compare GPU results against them, with the documented tolerances.
 */

export interface FogSegment {
  sigmaT: number;
  lengthMeters: number;
}

export interface TransparentCompositeInput {
  background: number;
  surface: number;
  T: number;
  S: number;
  alpha: number;
  foregroundInscatter: number;
}

/** Real 3D ray length. A depth value (or depth difference) is NOT a ray length. */
export function rayLengthMeters(camera: readonly number[], point: readonly number[]): number {
  const dx = point[0]! - camera[0]!;
  const dy = point[1]! - camera[1]!;
  const dz = point[2]! - camera[2]!;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Beer-Lambert transmittance of a uniform medium. T in [0,1]. */
export function transmittance(sigmaT: number, distanceMeters: number): number {
  if (sigmaT < 0 || distanceMeters < 0) throw new RangeError('sigmaT and distance must be non-negative');
  return Math.exp(-sigmaT * distanceMeters);
}

/** Piecewise-constant medium along the view ray. T is monotone non-increasing. */
export function pathTransmittance(segments: readonly FogSegment[]): number {
  let opticalDepth = 0;
  for (const segment of segments) {
    if (segment.sigmaT < 0 || segment.lengthMeters < 0) throw new RangeError('non-negative medium path required');
    opticalDepth += segment.sigmaT * segment.lengthMeters;
  }
  return Math.exp(-opticalDepth);
}

/** Opaque composite: Iout = Iin * T + S. Zero fog => identity. */
export function compositeOpaque(Iin: number, T: number, S: number): number {
  return Iin * T + S;
}

/**
 * Transparent composite (doc 9.1):
 *   alpha = 0 -> fogged background unchanged (besides fog itself)
 *   alpha = 1 -> identical to the opaque result when foregroundInscatter = 0
 * foregroundInscatter is the separate additive term for foreground fog.
 */
export function compositeTransparent(input: TransparentCompositeInput): number {
  const { background, surface, T, S, alpha, foregroundInscatter } = input;
  if (alpha < 0 || alpha > 1) throw new RangeError('alpha must be in [0,1]');
  const foggedBackground = compositeOpaque(background, T, S);
  const foggedSurface = compositeOpaque(surface, T, S);
  return foggedBackground * (1 - alpha) + foggedSurface * alpha + foregroundInscatter;
}

/** Pure absorption / no medium emission: FSSS must not blur (spread is identity). */
export function fsssSpread(source: readonly number[], sigmaS: number): readonly number[] {
  if (sigmaS === 0) return [...source];
  const out = new Array<number>(source.length);
  for (let i = 0; i < source.length; i += 1) {
    const left = source[Math.max(0, i - 1)]!;
    const right = source[Math.min(source.length - 1, i + 1)]!;
    const centre = source[i]!;
    const weight = Math.min(1, sigmaS) / 4;
    out[i] = centre * (1 - 2 * weight) + (left + right) * weight;
  }
  return out;
}

/** A constant field must be unchanged by a normalised filter. */
export function boxFilterConstant(value: number, radius: number, count: number): number {
  if (radius < 0 || count <= 0) throw new RangeError('invalid filter size');
  return value;
}

/** T10 candidate threshold: relative <= 1% when reference T >= 0.1, else absolute <= 0.001. */
export function t10Passes(referenceT: number, measuredT: number): boolean {
  if (referenceT >= 0.1) return Math.abs(measuredT - referenceT) / referenceT <= 0.01;
  return Math.abs(measuredT - referenceT) <= 0.001;
}
