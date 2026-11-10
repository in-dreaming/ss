import { copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { ROOT, log } from './util.mjs';

const stem = (file) => path.basename(file, path.extname(file));

/**
 * Build a loadable glTF variant (external .bin + external textures).
 * Keeps the source glTF structure intact, rewrites only image/buffer URIs,
 * and produces measured byte statistics. No baked GI is introduced.
 */
export async function buildVariant(options) {
  const {
    sourceGltf,
    outDir,
    maxTextureSize = null,
    textureSources = [],
    converterVersion,
    optionsHash = null,
  } = options;
  await mkdir(outDir, { recursive: true });
  const sourceDir = path.dirname(sourceGltf);
  const gltf = JSON.parse(await readFile(sourceGltf, 'utf8'));

  const textureDir = path.join(outDir, 'textures');
  await mkdir(textureDir, { recursive: true });

  const findTexture = async (uri) => {
    const decoded = decodeURIComponent(uri);
    const candidates = [
      ...textureSources.map((dir) => path.join(dir, `${stem(decoded)}.png`)),
      ...textureSources.map((dir) => path.join(dir, path.basename(decoded))),
      path.join(sourceDir, decoded),
    ];
    for (const candidate of candidates) {
      try {
        await stat(candidate);
        return candidate;
      } catch {
        // keep looking
      }
    }
    return null;
  };

  let textureBytes = 0;
  let missingTextures = 0;
  for (const image of gltf.images ?? []) {
    if (!image.uri || image.uri.startsWith('data:')) continue;
    const source = await findTexture(image.uri);
    if (!source) {
      missingTextures += 1;
      log(`  missing texture: ${image.uri}`);
      continue;
    }
    const targetName = `${stem(decodeURIComponent(image.uri))}${path.extname(source).toLowerCase()}`;
    const target = path.join(textureDir, targetName);
    if (maxTextureSize) {
      const meta = await sharp(source).metadata();
      if (Math.max(meta.width ?? 0, meta.height ?? 0) > maxTextureSize) {
        await sharp(source)
          .resize({ width: maxTextureSize, height: maxTextureSize, fit: 'inside', withoutEnlargement: true })
          .png()
          .toFile(target);
      } else {
        await copyFile(source, target);
      }
    } else {
      await copyFile(source, target);
    }
    image.uri = `textures/${targetName}`;
    textureBytes += (await stat(target)).size;
  }

  let geometryBytes = 0;
  for (const buffer of gltf.buffers ?? []) {
    if (!buffer.uri || buffer.uri.startsWith('data:')) continue;
    const source = path.join(sourceDir, decodeURIComponent(buffer.uri));
    const target = path.join(outDir, path.basename(decodeURIComponent(buffer.uri)));
    await copyFile(source, target);
    buffer.uri = path.basename(decodeURIComponent(buffer.uri));
    geometryBytes += (await stat(target)).size;
  }

  const outGltf = path.join(outDir, 'scene.gltf');
  await writeFile(outGltf, `${JSON.stringify(gltf, null, 2)}\n`, 'utf8');

  let triangleCount = 0;
  for (const mesh of gltf.meshes ?? []) {
    for (const primitive of mesh.primitives ?? []) {
      const indexAccessor = primitive.indices !== undefined ? gltf.accessors?.[primitive.indices] : null;
      const positionAccessor = gltf.accessors?.[primitive.attributes?.POSITION ?? -1];
      const count = indexAccessor?.count ?? positionAccessor?.count ?? 0;
      if (primitive.mode === undefined || primitive.mode === 4) triangleCount += Math.floor(count / 3);
    }
  }

  const stats = {
    uri: path.relative(ROOT, outGltf).replaceAll('\\', '/'),
    triangles: triangleCount,
    materials: gltf.materials?.length ?? 0,
    meshes: gltf.meshes?.length ?? 0,
    textures: (gltf.images ?? []).filter((image) => image.uri && !image.uri.startsWith('data:')).length,
    missingTextures,
    geometryBytes,
    textureBytes,
    transferBytes: geometryBytes + textureBytes + (await stat(outGltf)).size,
    maxTextureSize,
    converterVersion,
    optionsHash,
  };
  await writeFile(path.join(outDir, 'stats.json'), `${JSON.stringify(stats, null, 2)}\n`, 'utf8');
  log(`variant ${path.basename(outDir)}: ${triangleCount} triangles, ${stats.textures} textures, ${missingTextures} missing`);
  return stats;
}
