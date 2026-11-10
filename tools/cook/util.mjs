import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
export const RAW = path.join(ROOT, 'assets', 'raw');
export const EXTRACTED = path.join(ROOT, 'assets', 'extracted');
export const COOKED = path.join(ROOT, 'assets', 'cooked');
export const SCENES = path.join(ROOT, 'scenes');
export const REPORTS = path.join(ROOT, 'reports', 'p1');

export function resolveRoot(relative) {
  return path.join(ROOT, relative);
}

export async function sha256File(file) {
  const hash = createHash('sha256');
  await new Promise((resolve, reject) => {
    const stream = createReadStream(file);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', resolve);
  });
  return hash.digest('hex');
}

export function sha256Text(text) {
  return createHash('sha256').update(text).digest('hex');
}

export async function readJson(relativeOrAbsolute) {
  const file = path.isAbsolute(relativeOrAbsolute) ? relativeOrAbsolute : resolveRoot(relativeOrAbsolute);
  return JSON.parse(await readFile(file, 'utf8'));
}

export async function writeJson(relativeOrAbsolute, value) {
  const file = path.isAbsolute(relativeOrAbsolute) ? relativeOrAbsolute : resolveRoot(relativeOrAbsolute);
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
  return file;
}

export async function fileSize(file) {
  return (await stat(file)).size;
}

export async function exists(file) {
  try {
    await stat(file);
    return true;
  } catch {
    return false;
  }
}

export function nowUTC() {
  return new Date().toISOString();
}

export function humanBytes(bytes) {
  if (bytes === null || bytes === undefined) return 'n/a';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(index === 0 ? 0 : 2)} ${units[index]}`;
}

export function log(...args) {
  console.log('[cook]', ...args);
}

export function fail(message) {
  console.error('[cook] ERROR:', message);
  process.exitCode = 1;
}
