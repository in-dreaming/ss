/**
 * §6.4 Profile-Based Separable Skin Subsurface Scattering (`SkinDiffusion` · M4 · T13).
 *
 * Strictly distinct from FogScreenScattering (FSSS) and Screen-Space Shadows (SSSNode)
 * per doc §3.4 / §9.3:
 *  - Operates ONLY on diffuse irradiance AFTER `P07b_DiffuseResolve` and BEFORE
 *    `P10_OpaqueCompose` (unfogged linear HDR).
 *  - Direct & indirect specular remain 100% unblurred.
 *  - Separable 11-tap Burley Normalized Diffusion kernel with physically-ordered
 *    chromatic mean-free-path radii (Red widest > Green medium > Blue narrowest),
 *    producing warm reddish-amber bleed across shadow terminators.
 *  - Strict material-profile & bilateral-depth boundary walls guarantee ZERO
 *    bleeding across non-skin boundaries or foreground silhouettes.
 *  - Backlit thin-ear / slab translucency using physical light-space thickness.
 */

export interface SkinDiffusionTap {
  /** Signed tap offset in units of world scatter radius `[-1, +1]`. */
  readonly offset: number;
  /** Per-channel normalized RGB Burley diffusion weight `(wR, wG, wB)`. */
  readonly weight: readonly [number, number, number];
}

/**
 * Burley 2015 Normalized Diffusion radial profile:
 *   R(r, d) = (exp(-r/d) + exp(-r/(3d))) / (8 * pi * d * r)
 * Evaluated for a 1D separable pass with channel mean-free-paths
 * `d = [1.0, 0.42, 0.18]` (human dermis: red scatters farthest, blue shortest).
 * Every RGB channel is independently normalized so sum(w_c) === 1.0 (exact
 * white-furnace energy conservation on uniformly lit skin).
 */
export const SKIN_DIFFUSION_OFFSETS: readonly number[] = [
  0,
  -0.12, 0.12,
  -0.28, 0.28,
  -0.48, 0.48,
  -0.72, 0.72,
  -1.00, 1.00,
];

export const SKIN_CHANNEL_MEAN_FREE_PATH: readonly [number, number, number] = [
  0.42, // Red (widest dermis scatter)
  0.17, // Green (medium)
  0.075, // Blue (narrowest epidermis)
];

function burley1D(absR: number, d: number): number {
  const r = Math.max(absR, 0.02);
  return Math.exp(-r / d) + Math.exp(-r / (3 * d));
}

export function buildSkinDiffusionKernel(): readonly SkinDiffusionTap[] {
  const raw: Array<[number, number, number]> = [];
  const sums: [number, number, number] = [0, 0, 0];

  for (let i = 0; i < SKIN_DIFFUSION_OFFSETS.length; i += 1) {
    const off = SKIN_DIFFUSION_OFFSETS[i]!;
    const absR = Math.abs(off);
    // Spacing weight (trapezoidal integration step along non-uniform tap grid)
    const span = i === 0 ? 0.14 : (absR < 0.2 ? 0.14 : absR < 0.4 ? 0.18 : absR < 0.6 ? 0.22 : 0.26);
    const wR = burley1D(absR, SKIN_CHANNEL_MEAN_FREE_PATH[0]) * span;
    const wG = burley1D(absR, SKIN_CHANNEL_MEAN_FREE_PATH[1]) * span;
    const wB = burley1D(absR, SKIN_CHANNEL_MEAN_FREE_PATH[2]) * span;
    raw.push([wR, wG, wB]);
    sums[0] += wR;
    sums[1] += wG;
    sums[2] += wB;
  }

  return SKIN_DIFFUSION_OFFSETS.map((offset, i) => ({
    offset,
    weight: [
      raw[i]![0] / sums[0],
      raw[i]![1] / sums[1],
      raw[i]![2] / sums[2],
    ] as const,
  }));
}

export const SKIN_DIFFUSION_KERNEL: readonly SkinDiffusionTap[] = buildSkinDiffusionKernel();

/**
 * CPU oracle for backlit thin-ear / slab translucency (`T13`):
 *   I_trans = exp(-thickness / mfp_rgb) * pow(clamp(dot(V, -normalize(L + N * distortion)), 0, 1), power)
 */
export function evalBacklitTranslucencyCpu(args: {
  readonly N: readonly [number, number, number];
  readonly V: readonly [number, number, number];
  readonly L: readonly [number, number, number];
  readonly thicknessMeters: number;
  readonly lightRadiance: readonly [number, number, number];
  readonly distortion?: number;
  readonly power?: number;
}): [number, number, number] {
  const distortion = args.distortion ?? 0.35;
  const power = args.power ?? 2.4;
  const hx = args.L[0] + args.N[0] * distortion;
  const hy = args.L[1] + args.N[1] * distortion;
  const hz = args.L[2] + args.N[2] * distortion;
  const invLen = 1 / Math.max(Math.hypot(hx, hy, hz), 1e-8);
  const vDotNegH = Math.max(
    0,
    -(args.V[0] * hx * invLen + args.V[1] * hy * invLen + args.V[2] * hz * invLen),
  );
  const phase = vDotNegH ** power;
  // Back-facing wrap so thin ears glow when lit from behind (NdotL < 0.25)
  const ndotl = args.N[0] * args.L[0] + args.N[1] * args.L[1] + args.N[2] * args.L[2];
  const backWrap = Math.max(0, Math.min(1, 0.5 - ndotl * 0.65));
  const thickness = Math.max(0.005, args.thicknessMeters);
  // Dermis absorption mean-free-paths in metres: red penetrates deepest (~0.09m visual thin ear scale)
  const mfp: readonly [number, number, number] = [0.095, 0.032, 0.016];
  const gain = (phase * 0.75 + 0.25) * backWrap;
  return [
    args.lightRadiance[0] * Math.exp(-thickness / mfp[0]) * gain,
    args.lightRadiance[1] * Math.exp(-thickness / mfp[1]) * gain,
    args.lightRadiance[2] * Math.exp(-thickness / mfp[2]) * gain,
  ];
}

/**
 * CPU boundary-bleed oracle: simulates 1D SkinDiffusion across a sharp boundary
 * between a brightly lit skin region (`profileId=1`) and an adjacent dark
 * non-skin region (`profileId=0`). Non-skin pixels must receive STRICTLY 0
 * bleed, and skin pixels at the edge must conserve energy without darkening.
 */
export function simulateSkinBoundary1D(
  pixels: readonly { readonly irradiance: readonly [number, number, number]; readonly isSkin: boolean; readonly profileId: number; readonly depth: number }[],
  radiusPixels: number,
): Array<[number, number, number]> {
  return pixels.map((center, idx) => {
    if (!center.isSkin) {
      return [center.irradiance[0], center.irradiance[1], center.irradiance[2]];
    }
    let accR = 0; let accG = 0; let accB = 0;
    let wSumR = 0; let wSumG = 0; let wSumB = 0;
    for (const tap of SKIN_DIFFUSION_KERNEL) {
      const ti = Math.max(0, Math.min(pixels.length - 1, Math.round(idx + tap.offset * radiusPixels)));
      const neighbor = pixels[ti]!;
      const sameMaterial = neighbor.isSkin && neighbor.profileId === center.profileId ? 1 : 0;
      const depthSim = Math.exp(-Math.abs(neighbor.depth - center.depth) * 18);
      const gate = sameMaterial * depthSim;
      const wr = tap.weight[0] * gate;
      const wg = tap.weight[1] * gate;
      const wb = tap.weight[2] * gate;
      accR += neighbor.irradiance[0] * wr;
      accG += neighbor.irradiance[1] * wg;
      accB += neighbor.irradiance[2] * wb;
      wSumR += wr;
      wSumG += wg;
      wSumB += wb;
    }
    return [
      wSumR > 1e-6 ? accR / wSumR : center.irradiance[0],
      wSumG > 1e-6 ? accG / wSumG : center.irradiance[1],
      wSumB > 1e-6 ? accB / wSumB : center.irradiance[2],
    ];
  });
}
