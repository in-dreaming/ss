import { spawnSync } from 'node:child_process';
import { readFileSync, existsSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '../..');
const outDir = path.join(root, 'reports/reference');

function findBlenderBinary() {
  const blenderRoot = path.join(root, 'tools/bin/blender');
  if (existsSync(blenderRoot)) {
    for (const entry of readdirSync(blenderRoot)) {
      const candidate = path.join(blenderRoot, entry, process.platform === 'win32' ? 'blender.exe' : 'blender');
      if (existsSync(candidate)) return candidate;
    }
  }
  return process.env['BLENDER_BIN'] ?? null;
}

const passThrough = process.argv.slice(2);
const blenderBin = findBlenderBinary();

if (!blenderBin) {
  console.error('[reference:generate] ERROR: Blender binary not found in tools/bin/blender/ (or BLENDER_BIN env).');
  process.exit(1);
}

console.log(`[reference:generate] using Blender Cycles: ${blenderBin}`);
const res = spawnSync(
  blenderBin,
  [
    '-b',
    '--python',
    path.join(__dirname, 'blender_cycles_reference.py'),
    '--',
    '--output',
    outDir,
    ...passThrough,
  ],
  { cwd: root, stdio: 'inherit', shell: false },
);

if (res.status !== 0) {
  console.error(`[reference:generate] failed with exit code ${res.status}`);
  process.exit(res.status ?? 1);
}

const manifestPath = path.join(outDir, 'manifest.json');
if (!existsSync(manifestPath)) {
  console.error(`[reference:generate] missing manifest at ${manifestPath}`);
  process.exit(1);
}

const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
const allConverged = Array.isArray(manifest.scenes)
  && manifest.scenes.length > 0
  && manifest.scenes.every((s) => s.dualSeedConvergence?.converged === true);

console.log(
  `[reference:generate] ${manifest.scenes.length} linear HDR references ready `
  + `(engine=${manifest.engine}, device=${manifest.device}, allConverged=${allConverged})`,
);
if (!allConverged) {
  console.error('[reference:generate] ERROR: dual-seed convergence check failed!');
  process.exit(1);
}
