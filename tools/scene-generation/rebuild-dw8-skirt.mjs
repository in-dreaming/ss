// Run from ss with Vite serving the checkout. ALPINE_URL selects its origin
// (default http://127.0.0.1:5189), BLENDER selects the Blender executable.
// node tools/scene-generation/rebuild-dw8-skirt.mjs [output-directory]
import { execFileSync } from 'node:child_process';
import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

const scratch = await mkdtemp(path.join(tmpdir(), 'ss-diaochan-skirt-'));
const poses = path.join(scratch, 'skinned-poses');
const firstBake = path.join(scratch, 'contact');
const output = path.resolve(process.argv[2] ?? path.join(scratch, 'release'));
const scripts = 'tools/scene-generation';
const env = { ...process.env, DW8_RAW: '1' };
delete env.DW8_FRAMES;
const options = { env, stdio: 'inherit' };

console.log('Working directory:', scratch);
execFileSync(process.execPath, [scripts + '/audit-dw8-dance.mjs', poses], options);
const blender = env.BLENDER || 'blender';
const args = ['-b', '--python-exit-code', '1', '-P'];
execFileSync(blender, [...args, scripts + '/bake-dw8-skirt.py', '--', poses, firstBake], options);
execFileSync(blender, [
  ...args, scripts + '/stabilize-dw8-skirt.py', '--', poses, firstBake, output,
], options);
console.log('Baked all 745 original poses. Cache and manifest:', output);
