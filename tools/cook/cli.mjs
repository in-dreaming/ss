import { spawnSync } from 'node:child_process';
import { stat } from 'node:fs/promises';
import path from 'node:path';
import { buildVariant } from './build-gltf.mjs';
import { buildT01 } from './t01.mjs';
import { CONVERTER_VERSIONS } from './sources.mjs';
import { COOKED, EXTRACTED, ROOT, exists, fail, humanBytes, log, sha256Text } from './util.mjs';

const converterVersion = JSON.stringify(CONVERTER_VERSIONS);
const optionsHash = (extra) => sha256Text(JSON.stringify({ ...CONVERTER_VERSIONS, ...extra }));

async function check(file, label) {
  if (!(await exists(file))) {
    throw new Error(`${label} is missing: ${file}`);
  }
}

async function runPython(args) {
  const result = spawnSync('python', [path.join(ROOT, 'tools', 'cook', 'textures.py'), ...args], { stdio: 'inherit' });
  if (result.status !== 0) throw new Error(`textures.py failed with status ${result.status}`);
}

async function commandT01() {
  await buildT01();
}

const bistroDirs = () => ({
  interiorOut: path.join(EXTRACTED, 'bistro', 'converted', 'BistroInterior_out'),
  exteriorOut: path.join(EXTRACTED, 'bistro', 'converted', 'BistroExterior_out'),
  quality: path.join(EXTRACTED, 'bistro', 'png_quality'),
  web: path.join(EXTRACTED, 'bistro', 'png_web'),
});

async function texturesFor(src) {
  const { quality, web } = bistroDirs();
  await check(src, 'Bistro glTF output');
  log(`decoding Bistro DDS/TGA textures from ${path.basename(src)} (quality 2048, web 1024)`);
  await runPython(['--src', src, '--quality-out', quality, '--web-out', web, '--max-web', '1024']);
}

async function commandTexturesInterior() {
  await texturesFor(bistroDirs().interiorOut);
}

async function commandTexturesExterior() {
  await texturesFor(bistroDirs().exteriorOut);
}

async function commandTextures() {
  await commandTexturesInterior();
  await commandTexturesExterior();
}

async function buildSponza() {
  const source = path.join(EXTRACTED, 'sponza', 'main_sponza', 'NewSponza_Main_glTF_003.gltf');
  const textures = path.join(EXTRACTED, 'sponza', 'main_sponza', 'textures');
  await check(source, 'Intel Sponza glTF');
  await buildVariant({
    sourceGltf: source,
    outDir: path.join(COOKED, 'sponza', 'quality'),
    textureSources: [textures],
    converterVersion,
    optionsHash: optionsHash({ scene: 'sponza', maxTextureSize: null }),
  });
  await buildVariant({
    sourceGltf: source,
    outDir: path.join(COOKED, 'sponza', 'web'),
    maxTextureSize: 1024,
    textureSources: [textures],
    converterVersion,
    optionsHash: optionsHash({ scene: 'sponza', maxTextureSize: 1024 }),
  });
}

async function buildSanMiguel() {
  const source = path.join(EXTRACTED, 'san-miguel', 'converted', 'san-miguel-low-poly.gltf');
  await check(source, 'San Miguel glTF');
  await buildVariant({
    sourceGltf: source,
    outDir: path.join(COOKED, 'san-miguel', 'quality'),
    converterVersion,
    optionsHash: optionsHash({ scene: 'san-miguel', maxTextureSize: null }),
  });
  await buildVariant({
    sourceGltf: source,
    outDir: path.join(COOKED, 'san-miguel', 'web'),
    maxTextureSize: 1024,
    converterVersion,
    optionsHash: optionsHash({ scene: 'san-miguel', maxTextureSize: 1024 }),
  });
}

async function buildBistro() {
  const quality = path.join(EXTRACTED, 'bistro', 'png_quality');
  const web = path.join(EXTRACTED, 'bistro', 'png_web');
  await check(quality, 'Bistro PNG quality textures');
  await check(web, 'Bistro PNG web textures');
  // FBX2glTF 0.9.7 cannot convert BistroExterior.fbx; Blender 5.2 exports it.
  const profileSources = {
    BistroInterior: path.join(EXTRACTED, 'bistro', 'converted', 'BistroInterior_out', 'BistroInterior.gltf'),
    BistroExterior: path.join(EXTRACTED, 'bistro', 'converted', 'BistroExterior_blender', 'BistroExterior.gltf'),
  };
  for (const [profile, source] of Object.entries(profileSources)) {
    if (!(await exists(source))) {
      log(`skipping ${profile}: glTF not converted yet`);
      continue;
    }
    const id = profile === 'BistroInterior' ? 'interior' : 'exterior';
    for (const variant of ['quality', 'web']) {
      await buildVariant({
        sourceGltf: source,
        outDir: path.join(COOKED, 'bistro', `${id}_${variant}`),
        textureSources: [variant === 'quality' ? quality : web],
        converterVersion,
        optionsHash: optionsHash({ scene: 'bistro', profile: id, maxTextureSize: variant === 'web' ? 1024 : null }),
      });
    }
  }
}

async function commandVariants() {
  await buildSponza();
  await buildSanMiguel();
  await buildBistro();
}

async function commandPostprocess() {
  const { postprocess } = await import('./postprocess.mjs');
  await postprocess();
}

async function commandVariantsSponza() {
  await buildSponza();
}

async function commandVariantsSanMiguel() {
  await buildSanMiguel();
}

async function commandVariantsBistro() {
  await buildBistro();
}

async function commandEnvironments() {
  const { buildEnvironments } = await import('./environments.mjs');
  await buildEnvironments();
}

async function commandReplays() {
  const { buildReplays } = await import('./replays.mjs');
  await buildReplays();
}

async function commandFinalize() {
  const { finalize } = await import('./finalize.mjs');
  await finalize();
}

/** One-shot reproducible refresh of the whole P1/P1.5 preparation layer. */
async function commandRefresh() {
  await buildT01();
  await commandEnvironments();
  await commandReplays();
  await commandFinalize();
  const probe = spawnSync(process.execPath, ['tools/probe/run.mjs'], { cwd: ROOT, stdio: 'inherit' });
  if (probe.status !== 0) throw new Error('capability probe failed');
  await commandVerify();
}

/** Full asset rebuild: re-cook every variant, then LOD + KTX2, then refresh. */
async function commandRebuild() {
  await commandVariants();
  await commandPostprocess();
  await commandRefresh();
}

async function commandVerify() {
  const result = spawnSync(process.execPath, ['--import', 'tsx', 'tools/verify-p1.ts'], { cwd: ROOT, stdio: 'inherit' });
  if (result.status !== 0) throw new Error('P1 verification failed');
}

async function commandSources() {
  const { SOURCES } = await import('./sources.mjs');
  const { sha256File } = await import('./util.mjs');
  for (const source of SOURCES) {
    const file = path.join(ROOT, 'assets', 'raw', source.filename);
    if (!(await exists(file))) {
      log(`${source.id}: MISSING`);
      continue;
    }
    const bytes = (await stat(file)).size;
    const hash = await sha256File(file);
    log(`${source.id}: ${humanBytes(bytes)} expected=${source.expectedBytes} sha256=${hash}`);
  }
}

const commands = {
  sources: commandSources,
  t01: commandT01,
  textures: commandTextures,
  'textures:interior': commandTexturesInterior,
  'textures:exterior': commandTexturesExterior,
  variants: commandVariants,
  'variants:sponza': commandVariantsSponza,
  'variants:san-miguel': commandVariantsSanMiguel,
  'variants:bistro': commandVariantsBistro,
  postprocess: commandPostprocess,
  environments: commandEnvironments,
  replays: commandReplays,
  finalize: commandFinalize,
  refresh: commandRefresh,
  rebuild: commandRebuild,
  verify: commandVerify,
};

const command = process.argv[2] ?? 'sources';
if (!(command in commands)) {
  fail(`unknown command: ${command}. Available: ${Object.keys(commands).join(', ')}`);
} else {
  try {
    await commands[command]();
  } catch (error) {
    fail(error.message);
  }
}
