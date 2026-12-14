import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('../../', import.meta.url));
const canonical = path.join(root, 'assets/character/body/eve-screen-test/ponytail');
const mode = process.argv[2] ?? '--refine';
if (!['--refine', '--solve'].includes(mode)) throw Error('Use --refine [native-dir] [output-dir] or --solve [frames] [output-dir]');
const refining = mode === '--refine';
const source = path.resolve(refining ? process.argv[3] ?? canonical : canonical);
let manifest = refining ? JSON.parse(await readFile(path.join(source, 'cache.json'), 'utf8')) : null;
const frames = refining ? manifest.frameCount : Number(process.argv[3] ?? 745);
if (!Number.isInteger(frames) || frames < 1 || frames > 745) throw Error('Expected 1-745 frames');
if (frames !== 745 && !process.argv[4]) throw Error('Specify a separate directory for a partial bake');
const output = path.resolve(process.argv[4] ?? (refining ? source : canonical));
const mime = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wgsl': 'text/plain' };
const server = createServer(async (req, res) => {
  try {
    const name = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    if (name === '/') {
      res.writeHead(200, {'Content-Type': 'text/html'});
      res.end('<!doctype html><script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>');
      return;
    }
    const file = path.resolve(root, '.' + name);
    if (!file.startsWith(path.resolve(root) + path.sep)) { res.writeHead(403).end(); return; }
    const info = await stat(file);
    if (!info.isFile()) { res.writeHead(404).end(); return; }
    res.writeHead(200, {'Content-Type': mime[path.extname(file)] ?? 'application/octet-stream', 'Content-Length':info.size});
    createReadStream(file).on('error', () => res.destroy()).pipe(res);
  } catch { res.writeHead(404).end(); }
});

let browser;
try {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  browser = await chromium.launch({channel: 'chrome', args: ['--enable-unsafe-webgpu','--ignore-gpu-blocklist','--disable-renderer-backgrounding']});
  const page = await browser.newPage();
  page.on('console', message => { if (message.type() === 'log') console.log(message.text()); });
  await page.goto('http://127.0.0.1:' + server.address().port);
  const digest = bytes => createHash('sha256').update(bytes).digest('hex');
  let data;
  if (refining) {
    data = await readFile(path.join(source, manifest.file));
    if (digest(data) !== manifest.sha256) throw Error('Native cache digest mismatch');
  } else {
    const native = await page.evaluate(async frames => {
      const { bakePonytail } = await import('/tools/scene-generation/eve-ponytail-solver.mjs');
      return bakePonytail(frames);
    }, frames);
    manifest = native.manifest;
    data = Buffer.from(native.positions, 'base64');
    manifest.sha256 = digest(data);
  }
  if (data.length !== frames * manifest.stationCount * 12 || manifest.frameCount !== frames || !manifest.v3Active)
    throw Error('Incomplete tinyNeDO ponytail bake');
  const inputs = {};
  for (const rel of ['assets/character/body/eve-screen-test/ponytail/proxy.json',
    'assets/character/body/eve-screen-test/anchors.json',
    'assets/character/body/eve-screen-test/eve-head.glb',
    'assets/character/body/metahuman_hanfu/hanfu-dancer.glb',
    'assets/character/dance/feitian-demo/wardrobe-study/feitian-garments.glb',
    'scenes/meadow_dance/dancer.mjs','scenes/meadow_dance/eve-neck.mjs',
    'scenes/meadow_dance/foot-clearance.json','scenes/meadow_dance/foot-travel.json',
    'assets/character/dance/feitian-demo/motion/clip.json',
    'assets/character/dance/feitian-demo/motion/feitian.bin',
    'assets/character/dance/feitian-demo/free-fit/physics/positions.i16.bin',
    'assets/character/dance/feitian-demo/free-fit/skin-contact/displacements.bin',
    'assets/character/dance/feitian-demo/free-fit/garment/proxy.json',
    'assets/character/dance/feitian-demo/free-fit/garment/transfer.bin',
    'assets/character/dance/feitian-demo/free-fit/garment/transfer.json',
    'assets/character/dance/feitian-demo/physics/guides.wgsl',
    'assets/character/dance/feitian-demo/physics/colliders.js',
    'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/engine.js',
    'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/mesh.js',
    'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/uniforms.js',
    ...['physics_grad','tet_grad','planar_dat','tiny_nedo_v3_super',
      manifest.precision === 'f16' ? 'tiny_nedo_v2_f16' : 'tiny_nedo_v2']
      .map(name=>'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/shaders/'+name+'.wgsl'),
    'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/weights/tiny_nedo_v3_w32.' + manifest.precision + '.bin',
    'assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/step_sequence.js',
    'tools/scene-generation/eve-hair-ribbon-contact.mjs',
    'tools/scene-generation/eve-ponytail-solver.mjs']) {
    inputs[rel] = digest(await readFile(path.join(root, rel)));
  }
  if (!refining) {manifest.inputs=inputs; manifest.browser=browser.version();}
  const half = await page.evaluate(async input => {
    const { refinePonytailMidpoints } = await import('/tools/scene-generation/eve-ponytail-solver.mjs');
    return refinePonytailMidpoints(input.manifest, input.positions);
  }, {manifest, positions: data.toString('base64')});
  const mids = Buffer.from(half.positions, 'base64');
  if (mids.length !== (frames-1)*manifest.stationCount*12) throw Error('Incomplete midpoint bake');
  manifest.midpoints={file:'midpoints.f32.bin',sampleCount:frames-1,stepSeconds:manifest.frameTime/2,
    sha256:digest(mids),nativeSha256:manifest.sha256,space:manifest.space,method:'interpolated neural centers projected against skinned geometry at the actual half-frame pose',stats:half.stats,inputs};
  await mkdir(output,{recursive:true});
  for (const [name, bytes] of [[manifest.file, data], [manifest.midpoints.file,mids], ['cache.json', JSON.stringify(manifest, null, 2) + '\n']]) {
    const tmp = path.join(output, name + '.' + process.pid + '.tmp');
    await writeFile(tmp, bytes); await rename(tmp, path.join(output, name));
  }
  console.log(output, JSON.stringify(manifest.midpoints.stats));
} finally { await browser?.close(); server.close(); }
