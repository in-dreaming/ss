import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, resolveRoot, sha256File } from './util.mjs';

/**
 * Hash the complete loadable transfer set of a glTF variant, not just scene.gltf.
 * quality/ and web/ variants currently have byte-identical scene.gltf files;
 * all of their differences live in external .bin and texture files.
 *
 * Algorithm: sort every declared URI by its repo-relative path, then hash the
 * concatenation of `path \0 bytes \0 fileSha256 \n`. Missing files make the
 * digest null so the caller fails loudly instead of silently accepting a subset.
 */
export const TRANSFER_SET_ALGORITHM = 'sha256-sorted-uri-v1';

const normalise = (value) => value.replaceAll('\\', '/');

function decode(uri) {
  try {
    return decodeURIComponent(uri);
  } catch {
    return uri;
  }
}

/** Resolve every external reference declared by a glTF, or the GLB itself. */
export async function transferSetFiles(relativeGltf) {
  const uri = normalise(relativeGltf);
  const gltfPath = resolveRoot(uri);
  const baseDir = path.dirname(gltfPath);
  const entries = [{ relative: uri, file: gltfPath }];

  if (path.extname(gltfPath).toLowerCase() !== '.glb') {
    const gltf = JSON.parse(await readFile(gltfPath, 'utf8'));
    const refs = [...(gltf.images ?? []), ...(gltf.buffers ?? [])]
      .map((entry) => entry?.uri)
      .filter((ref) => typeof ref === 'string' && ref.length > 0 && !ref.startsWith('data:'));
    for (const ref of refs) {
      if (ref.startsWith('file:') || ref.includes('://')) {
        throw new Error(`non-local glTF reference is not allowed in a transfer set: ${ref}`);
      }
      const file = path.resolve(baseDir, decode(ref));
      const relativeToBase = path.relative(baseDir, file);
      if (relativeToBase.startsWith('..') || path.isAbsolute(relativeToBase)) {
        throw new Error(`glTF reference escapes its variant directory: ${ref}`);
      }
      entries.push({ relative: normalise(path.relative(ROOT, file)), file });
    }
  }

  const unique = new Map();
  for (const entry of entries) unique.set(entry.relative, entry);
  return [...unique.values()].sort((a, b) => a.relative.localeCompare(b.relative));
}

export async function computeTransferSet(relativeGltf) {
  const files = await transferSetFiles(relativeGltf);
  const hash = createHash('sha256');
  const details = [];
  const missing = [];
  let totalBytes = 0;
  for (const entry of files) {
    let digest;
    let bytes;
    try {
      bytes = (await stat(entry.file)).size;
      digest = await sha256File(entry.file);
    } catch {
      missing.push(entry.relative);
      continue;
    }
    hash.update(`${entry.relative}\0${bytes}\0${digest}\n`);
    details.push({ relative: entry.relative, bytes, sha256: digest });
    totalBytes += bytes;
  }
  return {
    algorithm: TRANSFER_SET_ALGORITHM,
    sha256: missing.length === 0 ? hash.digest('hex') : null,
    fileCount: details.length,
    totalBytes,
    missing,
    files: details,
  };
}
