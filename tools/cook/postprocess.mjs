import { spawn } from 'node:child_process';
import { mkdir, open, readFile, readdir, rename, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { simplify } from '@gltf-transform/functions';
import { MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';
import { COOKED, EXTRACTED, ROOT, log, readJson, writeJson } from './util.mjs';

/**
 * Asset pass (step 1 of the user's request):
 *  - LOD: gltf-transform simplify + MeshoptSimplifier for over-budget web variants.
 *  - KTX2: toktx BasisLZ/ETC1S encoding of every web-variant texture.
 *
 * Only WEB variants are rewritten. Quality variants stay lossless PNG at full
 * triangle count and remain the reference side of the comparison.
 */
const TOKTX = path.join(ROOT, 'tools', 'bin', 'ktx', 'bin', 'toktx.exe').replaceAll('\\', '/');
const TOKTX_VERSION = '4.4.2';
const WEB_VARIANTS = ['bistro/interior_web', 'bistro/exterior_web', 'sponza/web', 'san-miguel/web'];
const LOD_TARGETS = { 'sponza/web': 0.75, 'san-miguel/web': 0.5 };
const MAX_TRIANGLES = 3_000_000;
const ENCODE_CONCURRENCY = 8;
/**
 * Intermediate PNGs are moved (not deleted) out of the variant directory.
 * Keeping them makes a rebuild deterministic and avoids bulk-delete guards.
 * The directory lives directly under assets/cooked/, so finalize's per-scene
 * variant scan never mistakes it for a variant.
 */
const PNG_ARCHIVE = path.join(COOKED, '_png_sources');
const KTX2_IDENTIFIER = Buffer.from([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
/** toktx turns 1x1 PNGs into 1D KTX2 (pixelHeight=0), which three cannot transcode. */
const MIN_TEXTURE_SIZE = 4;

const flatKey = (variantKey) => variantKey.replaceAll(/[\\/]+/g, '__');
const archivedTexturesDir = (variantKey) => path.join(PNG_ARCHIVE, flatKey(variantKey), 'textures');

/** Fallback to the extracted source PNGs if an archived intermediate was lost. */
const SOURCE_TEXTURE_DIRS = {
  'bistro/interior_web': [
    path.join(EXTRACTED, 'bistro', 'png_web'),
    path.join(EXTRACTED, 'bistro', 'png_quality'),
    path.join(EXTRACTED, 'bistro', 'converted', 'BistroInterior_out'),
  ],
  'bistro/exterior_web': [
    path.join(EXTRACTED, 'bistro', 'png_web'),
    path.join(EXTRACTED, 'bistro', 'converted', 'BistroExterior_blender', 'textures'),
  ],
  'sponza/web': [path.join(EXTRACTED, 'sponza', 'main_sponza', 'textures')],
  'san-miguel/web': [path.join(EXTRACTED, 'san-miguel', 'converted')],
};

function countTriangles(gltf) {
  let total = 0;
  for (const mesh of gltf.meshes ?? []) {
    for (const primitive of mesh.primitives ?? []) {
      if (primitive.mode !== undefined && primitive.mode !== 4) continue;
      const indexAccessor = primitive.indices !== undefined ? gltf.accessors?.[primitive.indices] : null;
      const positionAccessor = gltf.accessors?.[primitive.attributes?.POSITION ?? -1];
      const count = indexAccessor?.count ?? positionAccessor?.count ?? 0;
      total += Math.floor(count / 3);
    }
  }
  return total;
}

function gltfPath(variantDir) {
  return path.join(variantDir, 'scene.gltf');
}

async function archiveSourceTextures(variantDir, variantKey) {
  const texturesDir = path.join(variantDir, 'textures');
  let entries;
  try {
    entries = await readdir(texturesDir);
  } catch {
    return 0;
  }
  const sources = entries.filter((entry) => /\.(png|jpe?g)$/i.test(entry));
  if (sources.length === 0) return 0;
  const archiveDir = archivedTexturesDir(variantKey);
  await mkdir(archiveDir, { recursive: true });
  let moved = 0;
  for (const name of sources) {
    const src = path.join(texturesDir, name);
    let dst = path.join(archiveDir, name);
    for (let attempt = 0; ; attempt += 1) {
      try {
        await rename(src, dst);
        moved += 1;
        break;
      } catch (error) {
        const retryable = error.code === 'EEXIST' || error.code === 'EPERM' || error.code === 'EACCES';
        if (!retryable || attempt >= 8) throw error;
        dst = path.join(archiveDir, `${name}.${attempt + 1}`);
      }
    }
  }
  return moved;
}

async function recountStats(variantDir, extra = {}) {
  const file = gltfPath(variantDir);
  const gltf = JSON.parse(await readFile(file, 'utf8'));
  let textureBytes = 0;
  let geometryBytes = 0;
  let textures = 0;
  let missing = 0;
  const resolve = (uri) => path.resolve(variantDir, decodeURIComponent(uri));
  for (const image of gltf.images ?? []) {
    if (!image.uri || image.uri.startsWith('data:')) continue;
    textures += 1;
    try {
      textureBytes += (await stat(resolve(image.uri))).size;
    } catch {
      missing += 1;
    }
  }
  for (const buffer of gltf.buffers ?? []) {
    if (!buffer.uri || buffer.uri.startsWith('data:')) continue;
    try {
      geometryBytes += (await stat(resolve(buffer.uri))).size;
    } catch {
      missing += 1;
    }
  }
  const stats = await readJson(path.join(variantDir, 'stats.json'));
  stats.triangles = countTriangles(gltf);
  stats.textures = textures;
  stats.missingTextures = missing;
  stats.textureBytes = textureBytes;
  stats.geometryBytes = geometryBytes;
  stats.transferBytes = textureBytes + geometryBytes + (await stat(file)).size;
  Object.assign(stats, extra);
  await writeJson(path.join(variantDir, 'stats.json'), stats);
  return stats;
}

function run(command, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    child.stderr.on('data', (chunk) => { stderr += chunk.toString(); });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${path.basename(command)} ${args.slice(-2).join(' ')} -> exit ${code}: ${stderr.slice(-400)}`));
    });
  });
}

/** Data textures must stay linear; colour/emissive maps are sRGB. */
function oetfFor(uri) {
  const name = path.basename(uri).toLowerCase();
  return /(normal|bump|height|displace|rough|metal|ao|occlusion|mask|gloss|orm|opacity|_n\.|nor_|_n\b)/.test(name)
    ? 'linear'
    : 'srgb';
}

/** Validate the KTX2 header: identifier, 2D BasisLZ dimensions and BC block alignment. */
async function ktx2Valid(file) {
  let handle;
  try {
    handle = await open(file, 'r');
  } catch {
    return false;
  }
  try {
    const header = Buffer.alloc(48);
    const { bytesRead } = await handle.read(header, 0, 48, 0);
    if (bytesRead < 48 || !header.subarray(0, 12).equals(KTX2_IDENTIFIER)) return false;
    const width = header.readUInt32LE(20);
    const height = header.readUInt32LE(24);
    // WebGPU requires the base-level width/height of a BC block-compressed format
    // (BC7 after BasisLZ/ETC1S transcode) to be a multiple of the 4x4 block size.
    // A non-aligned texture produces GPUValidationError on real hardware even
    // though the KTX2 header is otherwise valid.
    return width > 0
      && height > 0
      && width % 4 === 0
      && height % 4 === 0
      && header.readUInt32LE(44) === 1; // BasisLZ
  } finally {
    await handle.close();
  }
}

/** Find the uncompressed original next to the KTX2 or in the PNG archive. */
async function findSource(job, variantKey) {
  const stem = path.basename(job.dst, '.ktx2').toLowerCase();
  const dirs = [
    path.dirname(job.dst),
    archivedTexturesDir(variantKey),
    ...(SOURCE_TEXTURE_DIRS[variantKey] ?? []),
  ];
  for (const dir of dirs) {
    let entries;
    try {
      entries = await readdir(dir);
    } catch {
      continue;
    }
    const match = entries.find((entry) => /\.(png|jpe?g)$/i.test(entry)
      && path.basename(entry, path.extname(entry)).toLowerCase() === stem);
    if (match) return path.join(dir, match);
  }
  return null;
}

/**
 * Produce a valid 2D BC-compressible KTX2 input:
 *  - tiny placeholders (< MIN_TEXTURE_SIZE) are upscaled,
 *  - non-4-aligned sources are resized up to the next 4x4 BC block boundary.
 * The 4-aligned target is computed first, then clamped to at least
 * MIN_TEXTURE_SIZE, guaranteeing the result is both >=4 and a multiple of 4.
 * UVs are normalised, so a tiny dimension change preserves texture semantics.
 * Sources that are already >=4 and 4-aligned are reused as-is (never rewritten).
 */
async function encodingInput(source, variantKey) {
  const meta = await sharp(source).metadata();
  const width = meta.width ?? 0;
  const height = meta.height ?? 0;
  const expanded = width < MIN_TEXTURE_SIZE || height < MIN_TEXTURE_SIZE;
  const aligned = width % 4 !== 0 || height % 4 !== 0;
  if (!expanded && !aligned) {
    return { file: source, expanded: false, aligned: false };
  }
  const targetWidth = Math.max(MIN_TEXTURE_SIZE, Math.ceil(width / 4) * 4);
  const targetHeight = Math.max(MIN_TEXTURE_SIZE, Math.ceil(height / 4) * 4);
  const dir = path.join(PNG_ARCHIVE, `${flatKey(variantKey)}__aligned`, 'textures');
  await mkdir(dir, { recursive: true });
  const out = path.join(dir, `${path.basename(source, path.extname(source))}.png`);
  await sharp(source)
    .resize(targetWidth, targetHeight, { fit: 'fill', kernel: 'lanczos3' })
    .png()
    .toFile(out);
  return { file: out, expanded, aligned };
}

/**
 * Idempotent KTX2 pass. Works both on a freshly cooked PNG glTF and on an
 * already-encoded glTF: invalid headers are repaired from archived originals,
 * valid ones are reused. No bulk deletion is performed at any point.
 */
async function encodeKtx2(variantDir, variantKey) {
  const file = gltfPath(variantDir);
  const gltf = JSON.parse(await readFile(file, 'utf8'));
  const jobsByDst = new Map();
  for (const image of gltf.images ?? []) {
    const uri = image.uri;
    if (!uri || uri.startsWith('data:')) continue;
    const dst = path.resolve(variantDir, decodeURIComponent(uri).replace(/\.(png|jpe?g|ktx2)$/i, '.ktx2'));
    if (jobsByDst.has(dst)) continue;
    jobsByDst.set(dst, { dst, oetf: oetfFor(uri) });
  }
  const jobs = [...jobsByDst.values()];
  const queue = [...jobs];
  const failures = [];
  let encoded = 0;
  let expanded = 0;
  let aligned = 0;
  await Promise.all(Array.from({ length: ENCODE_CONCURRENCY }, async () => {
    while (queue.length > 0) {
      const job = queue.shift();
      if (!job) break;
      try {
        const source = await findSource(job, variantKey);
        const valid = await ktx2Valid(job.dst);
        if (!source) {
          if (!valid) failures.push(`no source PNG and no valid KTX2 for ${job.dst}`);
          continue;
        }
        const [dstInfo, srcInfo] = await Promise.all([
          stat(job.dst).catch(() => null),
          stat(source),
        ]);
        if (valid && dstInfo && dstInfo.mtimeMs >= srcInfo.mtimeMs) continue;
        const input = await encodingInput(source, variantKey);
        if (input.expanded) expanded += 1;
        if (input.aligned) aligned += 1;
        await run(TOKTX, [
          '--t2', '--genmipmap', '--bcmp', '--clevel', '2', '--qlevel', '192',
          '--assign_oetf', job.oetf, job.dst, input.file,
        ]);
        encoded += 1;
      } catch (error) {
        failures.push(error.message);
      }
    }
  }));
  if (failures.length > 0) throw new Error(`toktx failed for ${failures.length} textures: ${failures[0]}`);

  const invalid = [];
  for (const job of jobs) {
    if (!(await ktx2Valid(job.dst))) invalid.push(path.basename(job.dst));
  }
  if (invalid.length > 0) throw new Error(`${invalid.length} invalid KTX2 files remain: ${invalid.slice(0, 3).join(', ')}`);

  for (const image of gltf.images ?? []) {
    if (image.uri) image.uri = image.uri.replace(/\.(png|jpe?g)$/i, '.ktx2');
  }
  const archived = await archiveSourceTextures(variantDir, variantKey);

  const used = new Set(gltf.extensionsUsed ?? []);
  const required = new Set(gltf.extensionsRequired ?? []);
  used.add('KHR_texture_basisu');
  required.add('KHR_texture_basisu');
  gltf.extensionsUsed = [...used].sort();
  gltf.extensionsRequired = [...required].sort();
  for (const texture of gltf.textures ?? []) {
    if (texture.source === undefined) continue;
    texture.extensions = { ...(texture.extensions ?? {}), KHR_texture_basisu: { source: texture.source } };
    delete texture.source;
  }
  await writeFile(file, `${JSON.stringify(gltf, null, 2)}\n`, 'utf8');
  const stats = await recountStats(variantDir, {
    textureEncoding: `KTX2 BasisLZ/ETC1S (toktx ${TOKTX_VERSION})`,
  });
  return { jobs: jobs.length, encoded, expanded, aligned, archived, stats };
}

async function applyLod(variantDir, ratio) {
  await MeshoptSimplifier.ready;
  const file = gltfPath(variantDir);
  const before = countTriangles(JSON.parse(await readFile(file, 'utf8')));
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
  const document = await io.read(file);
  await document.transform(simplify({ simplifier: MeshoptSimplifier, ratio, error: 0.001 }));
  await io.write(file, document);
  const stats = await recountStats(variantDir, { geometrySimplified: `meshopt ratio ${ratio}` });
  log(`LOD ${path.basename(path.dirname(variantDir))}/${path.basename(variantDir)}: ${before.toLocaleString('en-US')} -> ${stats.triangles.toLocaleString('en-US')} triangles`);
  if (stats.triangles > MAX_TRIANGLES) {
    log(`  WARNING: still above the ${MAX_TRIANGLES.toLocaleString('en-US')} triangle target`);
  }
  return stats;
}

export async function postprocess() {
  for (const relative of WEB_VARIANTS) {
    const variantDir = path.join(COOKED, relative);
    let exists = false;
    try {
      await stat(gltfPath(variantDir));
      exists = true;
    } catch {
      exists = false;
    }
    if (!exists) {
      log(`skipping ${relative}: no scene.gltf`);
      continue;
    }
    const ratio = LOD_TARGETS[relative];
    // LOD is only meaningful before the first KTX2 rewrite of this variant.
    const gltf = JSON.parse(await readFile(gltfPath(variantDir), 'utf8'));
    const isEncoded = (gltf.extensionsRequired ?? []).includes('KHR_texture_basisu');
    if (ratio && !isEncoded) await applyLod(variantDir, ratio);
    const { jobs, encoded, expanded, aligned, archived, stats } = await encodeKtx2(variantDir, relative);
    log(`${relative}: ${jobs} KTX2 textures (${encoded} encoded, ${expanded} tiny upscaled, ${aligned} BC-aligned), ${archived} PNGs archived, transfer ${(stats.transferBytes / 1024 / 1024).toFixed(2)} MiB, ${stats.triangles.toLocaleString('en-US')} triangles`);
  }
}

if (process.argv[1]?.endsWith('postprocess.mjs')) await postprocess();
