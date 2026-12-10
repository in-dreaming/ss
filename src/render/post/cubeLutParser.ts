/**
 * §13.3.2 — Standard Adobe / DaVinci Resolve `.cube` 3D LUT Parser & Tetrahedral Resampler.
 *
 * Supports `17³`, `32³`, `33³`, `65³` (and any valid `LUT_3D_SIZE N in [2, 65]`),
 * `TITLE`, `DOMAIN_MIN`, `DOMAIN_MAX`, comments (`#`), and Windows/Unix line endings.
 * Resamples arbitrary sizes into a `33×33×33` RGBA32F table via float64 Tetrahedral
 * interpolation for direct GPU consumption in `P16h_ColorLutBake`.
 */

export const EXTERNAL_LUT_GPU_DIM = 33;
export const EXTERNAL_LUT_GPU_TEXELS = EXTERNAL_LUT_GPU_DIM * EXTERNAL_LUT_GPU_DIM * EXTERNAL_LUT_GPU_DIM;

export interface ParsedCubeLut {
  readonly title: string;
  readonly size: number;
  readonly domainMin: readonly [number, number, number];
  readonly domainMax: readonly [number, number, number];
  /** RGB triplets in Adobe `.cube` order: Red fastest, then Green, then Blue (`idx = (b*N + g)*N + r`). */
  readonly data: Float32Array;
}

/**
 * Parse standard Adobe / Resolve `.cube` 3D LUT text.
 * Throws a descriptive error if headers are invalid or triplet count mismatches `size^3`.
 */
export function parseCubeLut(text: string): ParsedCubeLut {
  const lines = text.split(/\r?\n/);
  let title = 'Untitled';
  let size = 0;
  let domainMin: [number, number, number] = [0, 0, 0];
  let domainMax: [number, number, number] = [1, 1, 1];
  const values: number[] = [];

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx += 1) {
    const raw = lines[lineIdx]!.trim();
    if (!raw || raw.startsWith('#')) continue;

    if (raw.startsWith('TITLE')) {
      const m = raw.match(/^TITLE\s+"([^"]*)"/) ?? raw.match(/^TITLE\s+(.+)$/);
      if (m && m[1]) title = m[1].trim();
      continue;
    }
    if (raw.startsWith('LUT_3D_SIZE')) {
      const parts = raw.split(/\s+/);
      const n = Number(parts[1]);
      if (!Number.isInteger(n) || n < 2 || n > 65) {
        throw new Error(`Invalid LUT_3D_SIZE "${parts[1]}" at line ${lineIdx + 1} (expected integer 2..65)`);
      }
      size = n;
      continue;
    }
    if (raw.startsWith('LUT_1D_SIZE')) {
      throw new Error(`1D .cube LUTs are unsupported at line ${lineIdx + 1}; supply a 3D .cube LUT (LUT_3D_SIZE)`);
    }
    if (raw.startsWith('DOMAIN_MIN')) {
      const p = raw.split(/\s+/).slice(1).map(Number);
      if (p.length !== 3 || p.some((v) => !Number.isFinite(v))) {
        throw new Error(`Invalid DOMAIN_MIN at line ${lineIdx + 1}`);
      }
      domainMin = [p[0]!, p[1]!, p[2]!];
      continue;
    }
    if (raw.startsWith('DOMAIN_MAX')) {
      const p = raw.split(/\s+/).slice(1).map(Number);
      if (p.length !== 3 || p.some((v) => !Number.isFinite(v))) {
        throw new Error(`Invalid DOMAIN_MAX at line ${lineIdx + 1}`);
      }
      domainMax = [p[0]!, p[1]!, p[2]!];
      continue;
    }
    if (/^[A-Za-z_]/.test(raw)) {
      // Ignore optional vendor metadata lines (e.g. LUT_3D_INPUT_RANGE)
      continue;
    }

    const parts = raw.split(/\s+/);
    if (parts.length < 3) {
      throw new Error(`Expected 3 RGB floats at line ${lineIdx + 1}, got "${raw}"`);
    }
    const r = Number(parts[0]);
    const g = Number(parts[1]);
    const b = Number(parts[2]);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      throw new Error(`Non-finite LUT triplet at line ${lineIdx + 1}`);
    }
    values.push(r, g, b);
  }

  if (size < 2) {
    throw new Error('Missing LUT_3D_SIZE header in .cube file');
  }
  const expected = size * size * size;
  const actual = values.length / 3;
  if (actual !== expected) {
    throw new Error(`Expected ${expected} RGB triplets for LUT_3D_SIZE ${size}, found ${actual}`);
  }

  return {
    title,
    size,
    domainMin,
    domainMax,
    data: new Float32Array(values),
  };
}

function sampleCubeVertex(lut: ParsedCubeLut, r: number, g: number, b: number): [number, number, number] {
  const n = lut.size;
  const idx = ((b * n + g) * n + r) * 3;
  return [lut.data[idx]!, lut.data[idx + 1]!, lut.data[idx + 2]!];
}

/**
 * Exact 6-tetrahedra barycentric (Sakamoto) 3D LUT evaluation on CPU (float64).
 * Preserves the exact `R=G=B` achromatic diagonal without trilinear cube-face skew.
 */
export function sampleCubeLutTetrahedralCpu(
  lut: ParsedCubeLut,
  rgb: readonly [number, number, number],
): [number, number, number] {
  const n = lut.size;
  const spanR = Math.max(lut.domainMax[0] - lut.domainMin[0], 1e-6);
  const spanG = Math.max(lut.domainMax[1] - lut.domainMin[1], 1e-6);
  const spanB = Math.max(lut.domainMax[2] - lut.domainMin[2], 1e-6);

  const uR = Math.min(1, Math.max(0, (rgb[0] - lut.domainMin[0]) / spanR)) * (n - 1);
  const uG = Math.min(1, Math.max(0, (rgb[1] - lut.domainMin[1]) / spanG)) * (n - 1);
  const uB = Math.min(1, Math.max(0, (rgb[2] - lut.domainMin[2]) / spanB)) * (n - 1);

  const r0 = Math.min(n - 1, Math.floor(uR));
  const g0 = Math.min(n - 1, Math.floor(uG));
  const b0 = Math.min(n - 1, Math.floor(uB));
  const r1 = Math.min(n - 1, r0 + 1);
  const g1 = Math.min(n - 1, g0 + 1);
  const b1 = Math.min(n - 1, b0 + 1);

  const fr = uR - r0;
  const fg = uG - g0;
  const fb = uB - b0;

  const c000 = sampleCubeVertex(lut, r0, g0, b0);
  const c111 = sampleCubeVertex(lut, r1, g1, b1);

  let cA: [number, number, number];
  let cB: [number, number, number];
  let w0: number;
  let wA: number;
  let wB: number;
  let w1: number;

  if (fr >= fg) {
    if (fg >= fb) {
      // r >= g >= b
      cA = sampleCubeVertex(lut, r1, g0, b0);
      cB = sampleCubeVertex(lut, r1, g1, b0);
      w0 = 1 - fr; wA = fr - fg; wB = fg - fb; w1 = fb;
    } else if (fr >= fb) {
      // r >= b > g
      cA = sampleCubeVertex(lut, r1, g0, b0);
      cB = sampleCubeVertex(lut, r1, g0, b1);
      w0 = 1 - fr; wA = fr - fb; wB = fb - fg; w1 = fg;
    } else {
      // b > r >= g
      cA = sampleCubeVertex(lut, r0, g0, b1);
      cB = sampleCubeVertex(lut, r1, g0, b1);
      w0 = 1 - fb; wA = fb - fr; wB = fr - fg; w1 = fg;
    }
  } else {
    if (fb > fg) {
      // b > g > r
      cA = sampleCubeVertex(lut, r0, g0, b1);
      cB = sampleCubeVertex(lut, r0, g1, b1);
      w0 = 1 - fb; wA = fb - fg; wB = fg - fr; w1 = fr;
    } else if (fb > fr) {
      // g >= b > r
      cA = sampleCubeVertex(lut, r0, g1, b0);
      cB = sampleCubeVertex(lut, r0, g1, b1);
      w0 = 1 - fg; wA = fg - fb; wB = fb - fr; w1 = fr;
    } else {
      // g > r >= b
      cA = sampleCubeVertex(lut, r0, g1, b0);
      cB = sampleCubeVertex(lut, r1, g1, b0);
      w0 = 1 - fg; wA = fg - fr; wB = fr - fb; w1 = fb;
    }
  }

  return [
    w0 * c000[0] + wA * cA[0] + wB * cB[0] + w1 * c111[0],
    w0 * c000[1] + wA * cA[1] + wB * cB[1] + w1 * c111[1],
    w0 * c000[2] + wA * cA[2] + wB * cB[2] + w1 * c111[2],
  ];
}

/**
 * Pack any parsed `.cube` LUT (`17³ / 32³ / 33³ / 65³`) into a `33×33×33` RGBA32F
 * array ready for GPU `StorageBufferAttribute` upload. Native `33³` with `[0,1]`
 * domain is copied bit-exact; other sizes use float64 tetrahedral resampling.
 */
export function packCubeLutToGpu33(lut: ParsedCubeLut, target?: Float32Array): Float32Array {
  const out = target ?? new Float32Array(EXTERNAL_LUT_GPU_TEXELS * 4);
  const dim = EXTERNAL_LUT_GPU_DIM;
  const nativeExact = lut.size === dim
    && lut.domainMin[0] === 0 && lut.domainMin[1] === 0 && lut.domainMin[2] === 0
    && lut.domainMax[0] === 1 && lut.domainMax[1] === 1 && lut.domainMax[2] === 1;

  if (nativeExact) {
    for (let i = 0; i < EXTERNAL_LUT_GPU_TEXELS; i += 1) {
      out[i * 4] = lut.data[i * 3]!;
      out[i * 4 + 1] = lut.data[i * 3 + 1]!;
      out[i * 4 + 2] = lut.data[i * 3 + 2]!;
      out[i * 4 + 3] = 1;
    }
    return out;
  }

  let ptr = 0;
  for (let b = 0; b < dim; b += 1) {
    const fb = b / (dim - 1);
    for (let g = 0; g < dim; g += 1) {
      const fg = g / (dim - 1);
      for (let r = 0; r < dim; r += 1) {
        const fr = r / (dim - 1);
        const [or, og, ob] = sampleCubeLutTetrahedralCpu(lut, [fr, fg, fb]);
        out[ptr] = or;
        out[ptr + 1] = og;
        out[ptr + 2] = ob;
        out[ptr + 3] = 1;
        ptr += 4;
      }
    }
  }
  return out;
}

/** Fill a `33×33×33` RGBA32F array with the exact identity 3D LUT. */
export function fillIdentityCubeLut33(target?: Float32Array): Float32Array {
  const out = target ?? new Float32Array(EXTERNAL_LUT_GPU_TEXELS * 4);
  const dim = EXTERNAL_LUT_GPU_DIM;
  let ptr = 0;
  for (let b = 0; b < dim; b += 1) {
    const fb = b / (dim - 1);
    for (let g = 0; g < dim; g += 1) {
      const fg = g / (dim - 1);
      for (let r = 0; r < dim; r += 1) {
        out[ptr] = r / (dim - 1);
        out[ptr + 1] = fg;
        out[ptr + 2] = fb;
        out[ptr + 3] = 1;
        ptr += 4;
      }
    }
  }
  return out;
}

/**
 * Generate a valid Adobe `.cube` text string (useful for unit tests and demos).
 */
export function generateCubeLutText(
  title: string,
  size: number,
  transform: (r: number, g: number, b: number) => readonly [number, number, number],
): string {
  const lines: string[] = [
    `TITLE "${title}"`,
    `LUT_3D_SIZE ${size}`,
    'DOMAIN_MIN 0.0 0.0 0.0',
    'DOMAIN_MAX 1.0 1.0 1.0',
  ];
  for (let b = 0; b < size; b += 1) {
    const fb = b / (size - 1);
    for (let g = 0; g < size; g += 1) {
      const fg = g / (size - 1);
      for (let r = 0; r < size; r += 1) {
        const fr = r / (size - 1);
        const [or, og, ob] = transform(fr, fg, fb);
        lines.push(`${or.toFixed(6)} ${og.toFixed(6)} ${ob.toFixed(6)}`);
      }
    }
  }
  return `${lines.join('\n')}\n`;
}
