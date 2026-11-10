/**
 * T15 energy / constant-field references (doc 12) plus T01's colour-bounce
 * responsibilities. CPU references only.
 */

export interface EnergySample {
  value: number;
  label: string;
}

/** Reject NaN, Inf and negative radiance. */
export function assertFiniteNonNegative(samples: readonly EnergySample[]): void {
  for (const sample of samples) {
    if (!Number.isFinite(sample.value)) throw new Error(`${sample.label}: non-finite energy (${sample.value})`);
    if (sample.value < 0) throw new Error(`${sample.label}: negative energy (${sample.value})`);
  }
}

/** Doc 4.4: diffuseReflectance = baseColor * (1 - metallic). Pure metal has no Lambert diffuse. */
export function diffuseReflectance(baseColor: readonly number[], metallic: number): [number, number, number] {
  if (metallic < 0 || metallic > 1) throw new RangeError('metallic must be in [0,1]');
  const k = 1 - metallic;
  return [baseColor[0]! * k, baseColor[1]! * k, baseColor[2]! * k];
}

/** Lights off must not increase energy; feedback must not self-amplify a black field. */
export function noFeedbackGain(before: readonly number[], after: readonly number[], tolerance = 1e-6): boolean {
  return after.every((value, i) => value <= before[i]! + tolerance);
}

/**
 * GI that already estimated same-scale visibility must NOT be multiplied by AO
 * again. Only an explicitly enabled, small-radius detail compensation is applied.
 */
export function combineGIWithDetailAO(gi: number, ao: number, detailAOEnabled: boolean): number {
  if (ao < 0 || ao > 1) throw new RangeError('ao must be in [0,1]');
  return detailAOEnabled ? gi * ao : gi;
}

/** Single-bounce colour transfer direction: a red wall tints a white floor red. */
export function singleBounceTint(wallColor: readonly number[], lightIntensity: number, whiteAlbedo: number): [number, number, number] {
  if (lightIntensity < 0 || whiteAlbedo < 0 || whiteAlbedo > 1) throw new RangeError('invalid reflectance input');
  const scale = lightIntensity * whiteAlbedo;
  return [wallColor[0]! * scale, wallColor[1]! * scale, wallColor[2]! * scale];
}

/** Constant HDR field: filtering must be identity within float tolerance. */
export function constantField(count: number, value: number): number[] {
  return Array.from({ length: count }, () => value);
}
