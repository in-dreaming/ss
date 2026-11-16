/**
 * Shared engine for feature A/B regression on real Chrome/WebGPU.
 *
 * A config switch can look wired (compiles, updates status, changes a uniform)
 * and still have ZERO effect on the rendered image. Screenshot statistics alone
 * cannot tell a no-op from a real effect, so every case records BOTH:
 *   - per-pixel image diff (localised change, not just a mean shift)
 *   - GPU readback of the semantic signal the feature is supposed to own
 *
 * This is a read-only harness: it never writes shared reports. Callers own
 * their own report path and their own screenshot prefix.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import path from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';

export const DEFAULT_URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
export const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
export const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

export async function openRuntime({ viewport = { width: 1440, height: 900 } } = {}) {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    if (/favicon\.ico/.test(text)) return;
    errors.push(text);
  });
  await page.goto(DEFAULT_URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined, { timeout: 180_000 },
  );
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().frameIndex >= 8,
    undefined, { timeout: 120_000 },
  );
  return { browser, page, errors };
}

/** Replace one config subtree; `null` resets the whole config to `baseline`. */
export async function setPart(page, part, value) {
  await page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
}

/** Replace the entire config object (used to restore a fixed baseline). */
export async function setConfig(page, next) {
  await page.evaluate((value) => window.__P2_RUNTIME.setConfig(value), next);
}

export async function getConfig(page) {
  return page.evaluate(() => window.__P2_RUNTIME.getConfig());
}

export async function readSignal(page, signal) {
  return page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), signal);
}

export async function readSignals(page, signals) {
  return page.evaluate(async (list) => {
    const out = {};
    for (const s of list) out[s] = await window.__P2_RUNTIME.readSignalStats(s);
    return out;
  }, signals);
}

export async function capture(page, file) {
  await mkdir(path.dirname(file), { recursive: true });
  await page.locator('#viewport canvas').screenshot({ path: file });
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const rgb = [0, 0, 0];
  let sum = 0;
  let sumSq = 0;
  let nonBlack = 0;
  const pixels = info.width * info.height;
  for (let i = 0; i < data.length; i += info.channels) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    rgb[0] += r; rgb[1] += g; rgb[2] += b;
    const l = (r + g + b) / 3;
    sum += l; sumSq += l * l;
    if (l > 12) nonBlack += 1;
  }
  const mean = sum / pixels;
  return {
    file,
    width: info.width,
    height: info.height,
    rgb: rgb.map((v) => Math.round(v / pixels * 100) / 100),
    mean: Math.round(mean * 100) / 100,
    stddev: Math.round(Math.sqrt(Math.max(0, sumSq / pixels - mean * mean)) * 100) / 100,
    nonBlackFraction: Math.round(nonBlack / pixels * 1000) / 1000,
  };
}

/** Per-pixel A/B diff. A mean shift and a localised effect can share a delta. */
export async function diff(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height
    || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 };
  }
  const ch = a.info.channels;
  const pixels = a.info.width * a.info.height;
  let sum = 0, changed = 0, strong = 0;
  for (let i = 0; i < pixels; i += 1) {
    const p = i * ch;
    const la = (a.data[p] + a.data[p + 1] + a.data[p + 2]) / 3;
    const lb = (b.data[p] + b.data[p + 1] + b.data[p + 2]) / 3;
    const d = Math.abs(la - lb);
    sum += d;
    if (d > 6) changed += 1;
    if (d > 20) strong += 1;
  }
  const r = (x) => Math.round(x * 1000) / 1000;
  return {
    comparable: true,
    meanAbsDiff: Math.round(sum / pixels * 100) / 100,
    changedFraction: r(changed / pixels),
    strongFraction: r(strong / pixels),
  };
}

/**
 * SIGNED per-pixel A/B (B relative to A) on raw-canvas PNGs.
 *
 * `diff()` only reports |a-b|: a feature that makes the image DARKER looks
 * exactly like one that makes it brighter, which is how physically inverted
 * shadows / LTC lobes can pass a "|delta| > eps" gate. Use this whenever the
 * expected effect has a known direction (shadows darken, lights brighten, a
 * wider penumbra brightens shadow fringes).
 */
export async function signedDiff(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height
    || a.info.channels !== b.info.channels) {
    return { comparable: false, brighter: 0, darker: 0, meanSigned: 0 };
  }
  const ch = a.info.channels;
  const pixels = a.info.width * a.info.height;
  let brighter = 0, darker = 0, signed = 0;
  for (let i = 0; i < pixels; i += 1) {
    const p = i * ch;
    const la = (a.data[p] + a.data[p + 1] + a.data[p + 2]) / 3;
    const lb = (b.data[p] + b.data[p + 1] + b.data[p + 2]) / 3;
    const d = lb - la;
    signed += d;
    if (d > 6) brighter += 1;
    else if (d < -6) darker += 1;
  }
  // 5 decimals: a localised shadow / IES beam edge can affect < 0.1% of the
  // frame, which 3-decimal rounding silently collapses to zero.
  const r = (x) => Math.round(x * 100000) / 100000;
  return {
    comparable: true,
    brighter: r(brighter / pixels),
    darker: r(darker / pixels),
    meanSigned: Math.round(signed / pixels * 10000) / 10000,
  };
}

/** Largest absolute channel delta between two readSignalStats results. */
export function signalDelta(before, after) {
  let max = 0;
  for (let c = 0; c < 4; c += 1) {
    max = Math.max(max, Math.abs((before?.mean?.[c] ?? 0) - (after?.mean?.[c] ?? 0)));
  }
  return Math.round(max * 100000) / 100000;
}

/** Verdict for a feature toggle. `no-effect` is the failure mode we hunt. */
export function verdict(imageDiff, delta, { minImageDiff = 0.05, minSignalDelta = 0 } = {}) {
  if (!imageDiff.comparable) return 'not-comparable';
  if (imageDiff.meanAbsDiff < minImageDiff && delta <= minSignalDelta) return 'no-effect';
  if (imageDiff.changedFraction < 0.001 && imageDiff.meanAbsDiff < 0.5) return 'degenerate';
  if (delta > 50) return 'runaway';
  return 'effective';
}

/**
 * Rung-2 evidence: raw-canvas image statistics. Element screenshots include
 * the composited HUD and carry a measured noise floor, so A/B work uses
 * renderer.domElement.toDataURL() instead. WebGPU has no preserveDrawingBuffer:
 * retry with two rAF waits and validate the dataURL before decoding.
 */
export async function imageMetrics(input) {
  const { data, info } = await sharp(input).raw().toBuffer({ resolveWithObject: true });
  const ch = info.channels;
  const pixels = info.width * info.height;
  const rgb = [0, 0, 0];
  let sum = 0, sumSq = 0, nearWhite = 0, nonBlack = 0;
  for (let i = 0; i < data.length; i += ch) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    rgb[0] += r; rgb[1] += g; rgb[2] += b;
    const l = (r + g + b) / 3;
    sum += l; sumSq += l * l;
    if (l > 12) nonBlack += 1;
    if (l > 205 && Math.max(r, g, b) - Math.min(r, g, b) < 18) nearWhite += 1;
  }
  const mean = sum / pixels;
  const r3 = (x) => Math.round(x * 1000) / 1000;
  return {
    width: info.width,
    height: info.height,
    rgb: rgb.map((v) => Math.round(v / pixels * 100) / 100),
    mean: Math.round(mean * 100) / 100,
    stddev: Math.round(Math.sqrt(Math.max(0, sumSq / pixels - mean * mean)) * 100) / 100,
    nonBlackFraction: r3(nonBlack / pixels),
    nearWhiteFraction: r3(nearWhite / pixels),
  };
}

export async function captureCanvas(page, file) {
  await mkdir(path.dirname(file), { recursive: true });
  let buf = null;
  for (let attempt = 1; attempt <= 5; attempt += 1) {
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
    if (typeof url === 'string' && url.startsWith('data:image/png;base64,')
      && (url.split(',')[1]?.length ?? 0) > 100) {
      buf = Buffer.from(url.split(',')[1], 'base64');
      break;
    }
  }
  if (!buf) throw new Error('captureImage() returned no valid PNG dataURL after 5 attempts');
  await writeFile(file, buf);
  return { file, ...await imageMetrics(buf) };
}

/**
 * Rung-1 evidence: all four GBuffer MRT attachments. The public
 * readSignalStats('GBuffer') reads attachment 0 only; override the renderer's
 * readRenderTargetPixelsAsync textureIndex (argument 6) for G1-G3, restore the
 * descriptor afterwards. Same technique as verify-render.mjs.
 */
export async function readGBufferAttachments(page) {
  return page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n))
      ?? names.find((n) => /three\.webgpu|three\.core/i.test(n));
    if (!url) return { error: 'three/webgpu module URL not found' };
    let mod;
    try { mod = await import(url); } catch (e) { return { error: `module import failed: ${e}` }; }
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype
        && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    if (!Cls) return { error: 'renderer class with readRenderTargetPixelsAsync not found' };
    const proto = Cls.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'readRenderTargetPixelsAsync');
    const original = proto.readRenderTargetPixelsAsync;
    let idx = 0;
    proto.readRenderTargetPixelsAsync = function (...args) {
      args[5] = idx;
      return original.apply(this, args);
    };
    const out = {};
    try {
      for (const i of [0, 1, 2, 3]) {
        idx = i;
        out[`g${i}`] = await window.__P2_RUNTIME.readSignalStats('GBuffer');
      }
    } catch (e) {
      out.error = String(e);
    } finally {
      if (desc) Object.defineProperty(proto, 'readRenderTargetPixelsAsync', desc);
      else delete proto.readRenderTargetPixelsAsync;
    }
    return out;
  });
}

/**
 * Rung-1 evidence for the sky sentinel, on the RAW UNORM8 bytes.
 *
 * `zeroAlphaFraction` is only a population count: genuine sky coverage is a
 * property of the authored camera and varies per scene (measured Bistro 8.3%,
 * San Miguel 3.0%, Sponza 0%). An absolute `<0.08` gate therefore misreports
 * Bistro as broken. The portable, physical invariant is: every `G0.a==0`
 * pixel must carry the black MRT clear. Geometry whose normalised depth
 * quantised to 0 keeps its albedo in G0.rgb, so albedo-on-zero-alpha is the
 * sentinel collision. Aggregated stats cannot answer "what is on those
 * pixels", hence the raw buffer read of attachments 0 and 3.
 *
 * G3.a is read too, but ONLY as evidence: the GBuffer material writes a
 * literal 1 there and the MRT clear leaves it at 1 on sky pixels as well
 * (g3ZeroAlphaFraction=0 in all three heavy scenes), so it is NOT a sky flag.
 */
export async function g0ZeroAlphaPopulation(page) {
  return page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n))
      ?? names.find((n) => /three\.webgpu|three\.core/i.test(n));
    if (!url) return { error: 'three/webgpu module URL not found' };
    let mod;
    try { mod = await import(url); } catch (e) { return { error: `import failed: ${e}` }; }
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype
        && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    if (!Cls) return { error: 'renderer class not found' };
    const proto = Cls.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'readRenderTargetPixelsAsync');
    const original = proto.readRenderTargetPixelsAsync;
    let idx = 0;
    let captured = null;
    proto.readRenderTargetPixelsAsync = async function (...args) {
      args[5] = idx;
      const buf = await original.apply(this, args);
      captured = buf;
      return buf;
    };
    const buffers = {};
    try {
      for (const i of [0, 3]) {
        idx = i;
        captured = null;
        await window.__P2_RUNTIME.readSignalStats('GBuffer');
        if (!captured || !ArrayBuffer.isView(captured)) {
          return { error: `no raw UNORM8 buffer for attachment ${i}` };
        }
        buffers[i] = new Uint8Array(
          new Uint8Array(captured.buffer, captured.byteOffset, captured.byteLength),
        );
      }
    } catch (e) {
      return { error: String(e) };
    } finally {
      if (desc) Object.defineProperty(proto, 'readRenderTargetPixelsAsync', desc);
      else delete proto.readRenderTargetPixelsAsync;
    }
    const g0 = buffers[0];
    const g3 = buffers[3];
    if (g0.length !== g3.length) return { error: 'G0/G3 raw buffers have different sizes' };
    const pixels = Math.floor(g0.length / 4);
    let zero = 0, rgbSum = 0, rgbNonZero = 0, rgbMax = 0, channelMax = 0, g3AlphaSum = 0;
    let geomCount = 0, geomRgbSum = 0, geomPitchBlack = 0, g3Zero = 0;
    for (let i = 0; i < pixels; i += 1) {
      const p = i * 4;
      const r = g0[p], g = g0[p + 1], b = g0[p + 2];
      const l = (r + g + b) / 3;
      const g3a = g3[p + 3] / 255;
      if (g3a === 0) g3Zero += 1;
      if (g0[p + 3] === 0) {
        zero += 1;
        rgbSum += l;
        if (l > 4) rgbNonZero += 1;
        rgbMax = Math.max(rgbMax, l);
        channelMax = Math.max(channelMax, r, g, b);
        g3AlphaSum += g3a;
      } else {
        geomCount += 1;
        geomRgbSum += l;
        if (r <= 2 && g <= 2 && b <= 2) geomPitchBlack += 1;
      }
    }
    const r3 = (x) => Math.round(x * 1000) / 1000;
    return {
      pixels,
      zeroAlphaCount: zero,
      zeroAlphaFraction: r3(zero / pixels),
      amongZeroAlpha: {
        rgbMean: zero ? r3(rgbSum / zero) : 0,
        rgbNonZeroFraction: zero ? r3(rgbNonZero / zero) : 0,
        rgbMax: r3(rgbMax),
        channelMax,
        g3AlphaMean: zero ? r3(g3AlphaSum / zero) : 0,
      },
      amongGeometry: {
        count: geomCount,
        fraction: r3(geomCount / pixels),
        rgbMean: geomCount ? r3(geomRgbSum / geomCount) : 0,
        pitchBlackFraction: geomCount ? r3(geomPitchBlack / geomCount) : 0,
      },
      g3ZeroAlphaFraction: r3(g3Zero / pixels),
    };
  });
}

/** Scene-independent limits for the G0 sky-sentinel physical invariant. */
export const SKY_SENTINEL_LIMITS = Object.freeze({
  channelMax: 4,             // one UNORM8 code point of tolerance
  rgbNonZeroFraction: 0.01,
  rgbMean: 2,
});

/**
 * Pure predicate so the criterion itself has a fast, falsifiable red loop:
 * feed a synthetic pre-fix population (zero-alpha pixels carrying albedo) and
 * it MUST return ok=false; feed a clean sky clear and it returns ok=true.
 * `zeroAlphaFraction` is deliberately NOT a gate — sky coverage is camera
 * dependent and recorded as evidence only.
 */
export function skySentinelVerdict(pop) {
  const reasons = [];
  if (!pop || pop.error) reasons.push(`probe: ${pop?.error ?? 'missing population'}`);
  const pixels = pop?.pixels ?? 0;
  if (!(pixels > 0)) reasons.push('empty raw readback');
  const geom = pop?.amongGeometry?.count ?? 0;
  if (!(geom > 0)) reasons.push('no geometry pixels (degenerate frame)');
  const z = pop?.amongZeroAlpha;
  if (!z) reasons.push('missing amongZeroAlpha statistics');
  else {
    if (z.channelMax > SKY_SENTINEL_LIMITS.channelMax) {
      reasons.push(`channelMax=${z.channelMax} > ${SKY_SENTINEL_LIMITS.channelMax} (albedo on sky pixels)`);
    }
    if (z.rgbNonZeroFraction > SKY_SENTINEL_LIMITS.rgbNonZeroFraction) {
      reasons.push(`rgbNonZeroFraction=${z.rgbNonZeroFraction} > ${SKY_SENTINEL_LIMITS.rgbNonZeroFraction}`);
    }
    if (z.rgbMean > SKY_SENTINEL_LIMITS.rgbMean) {
      reasons.push(`rgbMean=${z.rgbMean} > ${SKY_SENTINEL_LIMITS.rgbMean}`);
    }
  }
  const detail = `pixels=${pixels} zeroAlphaCount=${pop?.zeroAlphaCount ?? '—'} `
    + `zeroAlphaFraction=${pop?.zeroAlphaFraction ?? '—'} [RECORD ONLY, sky coverage is camera dependent] `
    + `channelMax@zero=${z?.channelMax ?? '—'} rgbMean@zero=${z?.rgbMean ?? '—'} `
    + `rgbNonZero@zero=${z?.rgbNonZeroFraction ?? '—'} g3a@zero=${z?.g3AlphaMean ?? '—'} `
    + `g3ZeroAlphaFraction=${pop?.g3ZeroAlphaFraction ?? '—'} [G3.a is NOT a sky flag] `
    + `geometryFraction=${pop?.amongGeometry?.fraction ?? '—'}`;
  return { ok: reasons.length === 0, reasons, detail };
}

/**
 * Rung-2 evidence for froxel depth-slice contour banding.
 * Compares raw-canvas FogPrefix debug captures (linear transmittance) between
 * `fog.mode = 'froxel'` and `'analytic'` on the exact same camera view.
 * Real geometry silhouettes carry gradients in BOTH modes (|Δ_analytic| > 1);
 * pixels where |Δ_analytic| <= 1 yet |Δ_froxel| >= 3 are discrete depth-slice
 * stair-steps from missing inter-slice trilinear interpolation.
 */
export async function froxelSliceBanding(froxelFile, analyticFile) {
  const [fBuf, aBuf] = await Promise.all([
    sharp(froxelFile).raw().toBuffer({ resolveWithObject: true }),
    sharp(analyticFile).raw().toBuffer({ resolveWithObject: true }),
  ]);
  const W = fBuf.info.width, H = fBuf.info.height, ch = fBuf.info.channels;
  if (W !== aBuf.info.width || H !== aBuf.info.height || ch !== aBuf.info.channels) {
    return { comparable: false, contourPixels: Infinity, contourFraction: 1, maxSmoothStep: Infinity };
  }
  let contourPixels = 0;
  let maxSmoothStep = 0;
  for (let y = 2; y < H - 2; y += 1) {
    for (let x = 2; x < W - 2; x += 1) {
      const p = (y * W + x) * ch;
      const py = ((y - 1) * W + x) * ch;
      const px = (y * W + (x - 1)) * ch;
      const df = Math.max(Math.abs(fBuf.data[p] - fBuf.data[py]), Math.abs(fBuf.data[p] - fBuf.data[px]));
      const da = Math.max(Math.abs(aBuf.data[p] - aBuf.data[py]), Math.abs(aBuf.data[p] - aBuf.data[px]));
      // Also require immediate 2px vertical/horizontal neighbourhood of analytic
      // to be smooth so sub-pixel edge shifts never masquerade as slice contours.
      const py2 = ((y + 1) * W + x) * ch;
      const px2 = (y * W + (x + 1)) * ch;
      const da2 = Math.max(Math.abs(aBuf.data[py2] - aBuf.data[p]), Math.abs(aBuf.data[px2] - aBuf.data[p]));
      if (da <= 1 && da2 <= 1) {
        if (df > maxSmoothStep) maxSmoothStep = df;
        if (df >= 3) contourPixels += 1;
      }
    }
  }
  const interior = Math.max(1, (W - 4) * (H - 4));
  return {
    comparable: true,
    contourPixels,
    contourFraction: Math.round((contourPixels / interior) * 100000) / 100000,
    maxSmoothStep,
  };
}
