import { copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  COOKED,
  RAW,
  ROOT,
  exists,
  fileSize,
  log,
  nowUTC,
  sha256File,
  writeJson,
} from './util.mjs';

/**
 * P1.6 environment assets (doc 9.4 fixed HDRI baseline, doc 12 T15 constant
 * fields, doc 11 provenance). All procedural files are bit-for-bit reproducible
 * from the parameters below; the CC0 HDRI is validated by expected bytes/hash.
 *
 * Output layout:
 *   assets/cooked/environments/*.hdr          (generated, gitignored)
 *   environments/index.json                  (versioned contract data)
 *   assets/notices/environment-*.txt          (attribution / licence)
 */
const CONTRACT_SCHEMA_VERSION = 4; // mirrors SCHEMA_VERSION in src/contracts/common.ts
const OUT_DIR = path.join(COOKED, 'environments');
const RAW_DIR = path.join(RAW, 'environments');
const INDEX_URI = 'environments/index.json';
const PROCEDURAL_NOTICE = 'assets/notices/environment-procedural.txt';
const POLY_HAVEN_NOTICE = 'assets/notices/environment-poly-haven.txt';
const CC0_URL = 'https://creativecommons.org/publicdomain/zero/1.0/';
const POLY_HAVEN_LICENSE = 'https://polyhaven.com/license';

const POLY_HAVEN = {
  id: 'studio_small_09_1k',
  url: 'https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr',
  landingPage: 'https://polyhaven.com/a/studio_small_09',
  filesHash: 'ffa1de6f4c30e34f97f33af13411c4b4a08543d1',
  authors: ['Sergej Majboroda'],
  expectedBytes: 1_615_248,
  expectedSha256: 'e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45',
};

/** Radiance RGBE float -> 4 bytes. Powers of two survive the 8-bit mantissa exactly. */
function encodeRGBE(r, g, b) {
  const max = Math.max(r, g, b);
  if (!(max > 1e-32)) return [0, 0, 0, 0];
  const exponent = Math.ceil(Math.log2(max));
  const scale = 2 ** (exponent - 8);
  let R = Math.floor(r / scale);
  let G = Math.floor(g / scale);
  let B = Math.floor(b / scale);
  if (R > 255 || G > 255 || B > 255) {
    const doubled = scale * 2;
    R = Math.min(255, Math.floor(r / doubled));
    G = Math.min(255, Math.floor(g / doubled));
    B = Math.min(255, Math.floor(b / doubled));
    return [R, G, B, exponent + 1 + 128];
  }
  return [R, G, B, exponent + 128];
}

/** Matches RGBELoader's decode: f = 2^(E-136). */
function decodeRGBE(R, G, B, E) {
  if (E === 0) return [0, 0, 0];
  const f = 2 ** (E - 136);
  return [R * f, G * f, B * f];
}

/** New-style per-channel adaptive RLE used by 32-bit_rle_rgbe scanlines. */
function rleChannel(values) {
  const out = [];
  const width = values.length;
  let i = 0;
  while (i < width) {
    let run = 1;
    while (i + run < width && values[i + run] === values[i] && run < 127) run += 1;
    if (run >= 4) {
      out.push(128 + run, values[i]);
      i += run;
      continue;
    }
    const literals = [];
    while (i < width && literals.length < 128) {
      let r = 1;
      while (i + r < width && values[i + r] === values[i] && r < 4) r += 1;
      if (r >= 4) break;
      const take = Math.min(r, 128 - literals.length, width - i);
      for (let k = 0; k < take; k += 1) literals.push(values[i + k]);
      i += take;
    }
    if (literals.length === 0) {
      literals.push(values[i]);
      i += 1;
    }
    out.push(literals.length, ...literals);
  }
  return out;
}

function decodeRleChannel(data, offset, width) {
  const values = [];
  let cursor = offset;
  while (values.length < width) {
    const code = data[cursor];
    cursor += 1;
    if (code === undefined) throw new Error('truncated RGBE scanline');
    if (code > 128) {
      const count = code - 128;
      const value = data[cursor];
      cursor += 1;
      for (let k = 0; k < count; k += 1) values.push(value);
    } else {
      for (let k = 0; k < code; k += 1) {
        values.push(data[cursor]);
        cursor += 1;
      }
    }
  }
  return { values: values.slice(0, width), cursor };
}

function directionAt(x, y, width, height) {
  const theta = ((y + 0.5) / height) * Math.PI;
  const phi = ((x + 0.5) / width) * 2 * Math.PI;
  const sin = Math.sin(theta);
  return [sin * Math.cos(phi), Math.cos(theta), sin * Math.sin(phi)];
}

const mix = (a, b, t) => a.map((value, index) => value + (b[index] - value) * t);
const clamp01 = (value) => Math.min(1, Math.max(0, value));

const SUN = { azimuthDegrees: 35, elevationDegrees: 28, angularRadiusDegrees: 1.2, radiance: [48, 42, 32] };
const sunDirection = (() => {
  const az = (SUN.azimuthDegrees * Math.PI) / 180;
  const el = (SUN.elevationDegrees * Math.PI) / 180;
  return [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
})();

function gradientSky(x, y, width, height) {
  const [dx, dy, dz] = directionAt(x, y, width, height);
  const zenith = [0.18, 0.38, 0.92];
  const horizon = [0.86, 0.78, 0.64];
  const ground = [0.12, 0.11, 0.10];
  let rgb = mix(horizon, zenith, clamp01(dy) ** 0.55);
  if (dy < 0) rgb = mix(rgb, ground, clamp01(-dy * 2.2));
  const dot = dx * sunDirection[0] + dy * sunDirection[1] + dz * sunDirection[2];
  if (dot > Math.cos((SUN.angularRadiusDegrees * Math.PI) / 180)) {
    rgb = rgb.map((value, index) => value + SUN.radiance[index]);
  }
  return rgb;
}

/** Write a Radiance .hdr and return the decoded radiance statistics. */
async function writeHdr(file, width, height, sample) {
  const header = Buffer.from(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`, 'ascii');
  const chunks = [header];
  let sum = 0;
  let max = 0;
  let count = 0;
  const scanlineHeader = Buffer.from([2, 2, (width >> 8) & 0xff, width & 0xff]);
  for (let y = 0; y < height; y += 1) {
    const channels = [[], [], [], []];
    for (let x = 0; x < width; x += 1) {
      const [r, g, b] = sample(x, y, width, height);
      const [R, G, B, E] = encodeRGBE(r, g, b);
      channels[0].push(R);
      channels[1].push(G);
      channels[2].push(B);
      channels[3].push(E);
      const [dr, dg, db] = decodeRGBE(R, G, B, E);
      sum += (dr + dg + db) / 3;
      max = Math.max(max, dr, dg, db);
      count += 1;
    }
    chunks.push(scanlineHeader);
    for (const channel of channels) chunks.push(Buffer.from(rleChannel(channel)));
  }
  await writeFile(file, Buffer.concat(chunks));
  return { meanRadiance: sum / count, maxRadiance: max };
}

/** Read an existing .hdr (ours or a third party) and compute the same statistics. */
async function readHdrStats(file) {
  const data = await readFile(file);
  const text = data.subarray(0, 256).toString('ascii');
  const resolution = /-Y\s+(\d+)\s+\+X\s+(\d+)/.exec(text);
  if (!resolution) throw new Error(`${file}: missing Radiance resolution line`);
  const height = Number(resolution[1]);
  const width = Number(resolution[2]);
  const headerEnd = data.indexOf(0x0a, text.indexOf(`-Y ${height} +X ${width}`)) + 1;
  let cursor = headerEnd;
  let sum = 0;
  let max = 0;
  let count = 0;
  for (let y = 0; y < height; y += 1) {
    if (data[cursor] !== 2 || data[cursor + 1] !== 2) throw new Error(`${file}: unsupported flat RGBE scanline at row ${y}`);
    cursor += 4;
    const decoded = [];
    for (let channel = 0; channel < 4; channel += 1) {
      const result = decodeRleChannel(data, cursor, width);
      decoded.push(result.values);
      cursor = result.cursor;
    }
    for (let x = 0; x < width; x += 1) {
      const [dr, dg, db] = decodeRGBE(decoded[0][x], decoded[1][x], decoded[2][x], decoded[3][x]);
      sum += (dr + dg + db) / 3;
      max = Math.max(max, dr, dg, db);
      count += 1;
    }
  }
  return { width, height, meanRadiance: sum / count, maxRadiance: max };
}

const PROCEDURAL = [
  {
    id: 'black',
    value: 0,
    description: 'All-zero radiance field. strict_screen GI miss / black-room baseline for T15.',
    parameters: { radiance: 0 },
    sample: () => [0, 0, 0],
  },
  {
    id: 'constant_0_5',
    value: 0.5,
    description: 'Uniform 0.5 radiance field for constant-field and linear-response scanning (T15).',
    parameters: { radiance: 0.5 },
    sample: () => [0.5, 0.5, 0.5],
  },
  {
    id: 'constant_1',
    value: 1,
    description: 'Uniform unit HDR field: white-furnace / pi x L irradiance reference (T15).',
    parameters: { radiance: 1 },
    sample: () => [1, 1, 1],
  },
  {
    id: 'constant_2',
    value: 2,
    description: 'Uniform radiance above 1.0 to exercise true HDR range and energy scaling.',
    parameters: { radiance: 2 },
    sample: () => [2, 2, 2],
  },
  {
    id: 'hemisphere_split',
    value: null,
    description: 'Upper hemisphere radiance 1, lower hemisphere 0; tests directionality and diffuse/specular separation.',
    parameters: { upper: 1, lower: 0 },
    sample: (x, y, width, height) => {
      const value = directionAt(x, y, width, height)[1] > 0 ? 1 : 0;
      return [value, value, value];
    },
  },
  {
    id: 'gradient_sky',
    value: null,
    description: 'Deterministic analytic sky: zenith/horizon/ground gradient plus an HDR sun disc. Visible-background and IBL smoke test.',
    parameters: {
      sunAzimuthDegrees: SUN.azimuthDegrees,
      sunElevationDegrees: SUN.elevationDegrees,
      sunAngularRadiusDegrees: SUN.angularRadiusDegrees,
      sunRadiancePeak: SUN.radiance[0],
    },
    sample: gradientSky,
  },
];

const SIZE = { width: 256, height: 128 };

async function proceduralAsset(spec) {
  const uri = `assets/cooked/environments/${spec.id}.hdr`;
  const file = path.join(ROOT, uri);
  const stats = await writeHdr(file, SIZE.width, SIZE.height, spec.sample);
  return {
    id: spec.id,
    kind: 'procedural',
    status: 'available',
    uri,
    sha256: await sha256File(file),
    bytes: await fileSize(file),
    width: SIZE.width,
    height: SIZE.height,
    encoding: 'radiance_rgbe',
    projection: 'equirectangular',
    colorSpace: 'linear_scene_referred',
    radianceUnits: 'relative_scene_linear',
    meanRadiance: stats.meanRadiance,
    maxRadiance: stats.maxRadiance,
    source: {
      url: null,
      assetVersionOrCommit: null,
      archiveSha256: null,
      retrievedAtUTC: null,
      authors: ['Enjin screen-space project (generated geometry/fields)'],
      generator: 'tools/cook/environments.mjs',
      generatorVersion: '1.0.0',
      parameters: { ...spec.parameters, width: SIZE.width, height: SIZE.height },
    },
    license: {
      spdxExpression: 'CC0-1.0',
      licenseUrl: CC0_URL,
      localNoticePath: PROCEDURAL_NOTICE,
      modifications: 'Generated from source parameters only; no third-party data.',
      citation: null,
    },
    description: spec.description,
    notes: 'Bit-for-bit reproducible from source.parameters; radiance statistics are computed from the decoded RGBE bytes.',
  };
}

async function hdriAsset() {
  const raw = path.join(RAW_DIR, `${POLY_HAVEN.id}.hdr`);
  const uri = `assets/cooked/environments/${POLY_HAVEN.id}.hdr`;
  const file = path.join(ROOT, uri);
  if (!(await exists(raw))) {
    return {
      id: POLY_HAVEN.id,
      kind: 'hdri',
      status: 'unavailable',
      uri: null, sha256: null, bytes: null, width: null, height: null,
      encoding: 'radiance_rgbe', projection: 'equirectangular',
      colorSpace: 'linear_scene_referred', radianceUnits: 'relative_scene_linear',
      meanRadiance: null, maxRadiance: null,
      source: {
        url: POLY_HAVEN.url, assetVersionOrCommit: POLY_HAVEN.filesHash,
        archiveSha256: null, retrievedAtUTC: null, authors: [], generator: null,
        generatorVersion: null, parameters: {},
      },
      license: {
        spdxExpression: 'CC0-1.0', licenseUrl: POLY_HAVEN_LICENSE,
        localNoticePath: POLY_HAVEN_NOTICE,
        modifications: 'None; copied byte-for-byte. Download the 1k .hdr from the URL above into assets/raw/environments/.',
        citation: null,
      },
      description: 'Fixed CC0 HDRI baseline required by doc 9.4 as the stable M1 environment boundary condition.',
      notes: 'NOT DOWNLOADED. Declared unavailable so no benchmark can silently run without the fixed HDRI.',
    };
  }
  const bytes = await fileSize(raw);
  const hash = await sha256File(raw);
  if (bytes !== POLY_HAVEN.expectedBytes || hash !== POLY_HAVEN.expectedSha256) {
    throw new Error(`${POLY_HAVEN.id}: source changed (${bytes} bytes / ${hash}); update expected values deliberately`);
  }
  await copyFile(raw, file);
  const stats = await readHdrStats(file);
  const info = await stat(raw);
  return {
    id: POLY_HAVEN.id,
    kind: 'hdri',
    status: 'available',
    uri,
    sha256: hash,
    bytes,
    width: stats.width,
    height: stats.height,
    encoding: 'radiance_rgbe',
    projection: 'equirectangular',
    colorSpace: 'linear_scene_referred',
    radianceUnits: 'relative_scene_linear',
    meanRadiance: stats.meanRadiance,
    maxRadiance: stats.maxRadiance,
    source: {
      url: POLY_HAVEN.url,
      assetVersionOrCommit: `${POLY_HAVEN.filesHash} (1k .hdr)`,
      archiveSha256: hash,
      retrievedAtUTC: info.mtime.toISOString(),
      authors: POLY_HAVEN.authors,
      generator: null,
      generatorVersion: null,
      parameters: {},
    },
    license: {
      spdxExpression: 'CC0-1.0',
      licenseUrl: POLY_HAVEN_LICENSE,
      localNoticePath: POLY_HAVEN_NOTICE,
      modifications: 'None; copied byte-for-byte from the 1k HDR download.',
      citation: 'Sergej Majboroda, "Studio Small 09", Poly Haven, CC0-1.0, https://polyhaven.com/a/studio_small_09',
    },
    description: 'Fixed CC0 HDRI baseline required by doc 9.4 as the stable M1 environment boundary condition.',
    notes: 'Landing page ' + POLY_HAVEN.landingPage,
  };
}

const STRICT_CHANNELS = {
  background: true,
  diffuseIrradiance: false,
  specularRadiance: false,
  giMissFallback: false,
};
const PRESENTATION_CHANNELS = {
  background: true,
  diffuseIrradiance: true,
  specularRadiance: true,
  giMissFallback: true,
};

function bindings() {
  return [
    {
      id: 't01_strict', sceneId: 't01_color_bounce_box', inputMode: 'strict_screen',
      presetId: 'black', channels: STRICT_CHANNELS, rotationRadians: 0, intensity: 1,
      exposureEV: 0, skyMotionReprojection: true,
    },
    {
      id: 't15_constant_strict', sceneId: 't01_color_bounce_box', inputMode: 'strict_screen',
      presetId: 'constant_1', channels: STRICT_CHANNELS, rotationRadians: 0, intensity: 1,
      exposureEV: 0, skyMotionReprojection: true,
    },
    {
      id: 't01_presentation', sceneId: 't01_color_bounce_box', inputMode: 'presentation',
      presetId: 'studio_small_09_1k', channels: PRESENTATION_CHANNELS, rotationRadians: 0,
      intensity: 1, exposureEV: 0, skyMotionReprojection: true,
    },
    {
      id: 'heavy_presentation', sceneId: null, inputMode: 'presentation',
      presetId: 'studio_small_09_1k', channels: PRESENTATION_CHANNELS, rotationRadians: 0,
      intensity: 1, exposureEV: 0, skyMotionReprojection: true,
    },
  ];
}

export async function buildEnvironments() {
  await mkdir(OUT_DIR, { recursive: true });
  const assets = [];
  for (const spec of PROCEDURAL) assets.push(await proceduralAsset(spec));
  const hdri = await hdriAsset();
  assets.push(hdri);

  await writeFile(path.join(ROOT, PROCEDURAL_NOTICE), [
    'Enjin screen-space procedural environments',
    'Licence: CC0-1.0 (https://creativecommons.org/publicdomain/zero/1.0/)',
    '',
    'These equirectangular Radiance RGBE files are generated by',
    'tools/cook/environments.mjs from the parameters recorded in',
    'environments/index.json. They contain no third-party imagery.',
    '',
    'Purpose: fixed, reproducible environment boundary conditions for',
    'doc 9.4 (sky / IBL separation) and doc 12 T15 (constant field, black,',
    'HDR range, energy conservation). Do not replace them with artist-tuned',
    'HDRIs in a strict_screen benchmark without declaring the change.',
    '',
    `Generated: ${nowUTC()}`,
    '',
  ].join('\n'));

  await writeFile(path.join(ROOT, POLY_HAVEN_NOTICE), [
    'Studio Small 09 (1k HDRI) - Poly Haven',
    'Licence: CC0-1.0 / Public Domain (https://polyhaven.com/license)',
    '',
    'Author: Sergej Majboroda (All)',
    'Asset page: https://polyhaven.com/a/studio_small_09',
    `Download: ${POLY_HAVEN.url}`,
    `Poly Haven files_hash: ${POLY_HAVEN.filesHash}`,
    `Expected bytes: ${POLY_HAVEN.expectedBytes}`,
    `Expected SHA-256: ${POLY_HAVEN.expectedSha256}`,
    '',
    'Poly Haven states: "Our assets are all licensed as CC0 ... You do not',
    'need to give credit or attribution ... You can redistribute them."',
    'Attribution is recorded voluntarily for provenance, not as a licence',
    'requirement. Verified against polyhaven.com/license (not an archive index).',
    '',
    'The 1k .hdr is copied byte-for-byte; no tone or colour edits were made.',
    '',
  ].join('\n'));

  const index = {
    schemaVersion: CONTRACT_SCHEMA_VERSION,
    defaultPresetId: 'black',
    strictScreenPolicy: {
      giMissRadiance: 'zero',
      allowEnvironmentFallback: false,
      allowIblInStrictResult: false,
    },
    assets,
    bindings: bindings(),
  };
  await writeJson(INDEX_URI, index);
  for (const asset of assets) {
    log(`environment ${asset.id}: ${asset.status}, ${asset.width ?? '?'}x${asset.height ?? '?'}, ${asset.bytes ?? 0} bytes, mean ${asset.meanRadiance?.toFixed(4) ?? 'n/a'}`);
  }
  if (hdri.status !== 'available') log(`WARNING: fixed HDRI unavailable; declared as a blocker`);
  return index;
}

if (process.argv[1]?.endsWith('environments.mjs')) await buildEnvironments();
