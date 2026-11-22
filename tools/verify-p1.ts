import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, open, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  GBUFFER_COLOR_BYTES_PER_SAMPLE,
  SCHEMA_VERSION,
  deviceCaps,
  expandConfig,
  parseEnvironmentIndex,
  parseFeatureMatrix,
  parseManifest,
  parseProceduralScene,
  parseReplay,
  parseSceneIndex,
  sampleReplay,
  validateCapabilities,
  validateEnvironment,
  validateFeatureSupport,
} from '../src/contracts/index.js';
import { computeTransferSet } from '../tools/cook/transfer-set.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const abs = (relative: string) => path.join(ROOT, relative);

type CheckStatus = 'pass' | 'fail' | 'skip';
interface CheckEntry {
  name: string;
  ok: boolean;
  detail: string;
  status: CheckStatus;
}
const checks: CheckEntry[] = [];

function check(name: string, ok: boolean, detail = ''): void {
  checks.push({ name, ok, detail, status: ok ? 'pass' : 'fail' });
}

/** An expected skip is still a recorded check. It never silently shrinks the suite. */
function skip(name: string, reason: string): void {
  checks.push({ name, ok: true, detail: reason, status: 'skip' });
}

async function readJson(relative: string): Promise<unknown> {
  return JSON.parse(await readFile(abs(relative), 'utf8'));
}

async function sha256File(relative: string): Promise<string> {
  const hash = createHash('sha256');
  await new Promise<void>((resolve, reject) => {
    const stream = createReadStream(abs(relative));
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', resolve);
  });
  return hash.digest('hex');
}

async function exists(relative: string): Promise<boolean> {
  try {
    await stat(abs(relative));
    return true;
  } catch {
    return false;
  }
}

interface CookBlocker {
  id: string;
  code: string;
  severity: 'error' | 'warning';
  scenes: string[];
  message: string;
  resolution: 'fixable_in_code' | 'external_tool' | 'human_decision' | 'deferred_to_p2';
  action: string;
}

interface CookLog {
  phase: string;
  transferSetAlgorithm: string;
  sources: Array<{ filename: string; sha256: string; sizeMatchesExpected: boolean }>;
  environments: Array<{ id: string; status: string; uri: string | null; sha256: string | null; bytes: number | null }>;
  blockers: CookBlocker[];
}

interface Variant {
  id: string;
  uri: string | null;
  sha256: string | null;
  transferSetSha256: string | null;
  transferSetFileCount: number | null;
}

/**
 * P1.5: a null uri/sha256 is either a declared expected skip or a failure.
 * Previously it made two checks disappear entirely from the report.
 */
async function verifyHash(
  name: string,
  uri: string | null,
  expected: string | null,
  options: { allowMissing?: boolean; reason?: string } = {},
): Promise<void> {
  if (!uri || !expected) {
    if (options.allowMissing && options.reason) {
      skip(`${name}: expected skip`, options.reason);
    } else {
      check(`${name}: uri and sha256 are present`, false, `uri=${uri ?? 'null'} sha256=${expected ?? 'null'}`);
    }
    return;
  }
  if (options.allowMissing) {
    check(`${name}: expected-skip is no longer applicable`, false, `${uri} exists; remove the whitelist entry`);
    return;
  }
  const fileExists = await exists(uri);
  check(`${name}: file exists`, fileExists, uri);
  if (!fileExists) return;
  const actual = await sha256File(uri);
  check(`${name}: sha256 matches manifest`, actual === expected, `${uri} (${actual.slice(0, 12)}…)`);
}

async function verifyTransferSet(name: string, variant: Variant, algorithm: string): Promise<void> {
  if (!variant.uri) {
    check(`${name}: transfer set uri is present`, false, 'null uri');
    return;
  }
  const set = await computeTransferSet(variant.uri);
  check(`${name}: all declared external files exist`, set.missing.length === 0, set.missing.slice(0, 3).join(', '));
  check(`${name}: transferSet algorithm matches cook log`, set.algorithm === algorithm, `${set.algorithm} vs ${algorithm}`);
  check(`${name}: transferSet sha256 matches manifest`, set.sha256 !== null && set.sha256 === variant.transferSetSha256,
    `${set.fileCount} files, ${set.totalBytes} bytes, hash ${set.sha256?.slice(0, 12) ?? 'null'}…`);
  check(`${name}: transferSet file count matches manifest`, set.fileCount === variant.transferSetFileCount,
    `${set.fileCount} vs ${variant.transferSetFileCount}`);
}

interface VariantGltf {
  extensionsUsed?: string[];
  extensionsRequired?: string[];
  images?: Array<{ uri?: string }>;
  textures?: Array<{ source?: number; extensions?: Record<string, { source?: number } | undefined> }>;
}

const KTX2_IDENTIFIER = Buffer.from([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Read a KTX2 header (48 bytes) or null if the file is not a KTX2. */
async function readKtx2Header(file: string): Promise<Buffer | null> {
  let handle;
  try {
    handle = await open(file, 'r');
  } catch {
    return null;
  }
  try {
    const header = Buffer.alloc(48);
    const { bytesRead } = await handle.read(header, 0, 48, 0);
    if (bytesRead < 48 || !header.subarray(0, 12).equals(KTX2_IDENTIFIER)) return null;
    return header;
  } finally {
    await handle.close();
  }
}

/**
 * A valid 2D BasisLZ KTX2 must also be BC block aligned. WebGPU requires the
 * base-level width/height of a BC format (BC7 after BasisLZ/ETC1S transcode) to
 * be a multiple of the 4x4 block size; non-aligned dims trigger GPUValidationError
 * on real hardware. A 1x1 source becomes pixelHeight=0 (1D), which three's
 * transcoder rejects.
 */
async function ktx2HeaderValid(file: string): Promise<boolean> {
  const header = await readKtx2Header(file);
  if (!header) return false;
  const width = header.readUInt32LE(20);
  const height = header.readUInt32LE(24);
  return width > 0
    && height > 0
    && width % 4 === 0
    && height % 4 === 0
    && header.readUInt32LE(44) === 1; // BasisLZ
}

/** Web variants must be genuinely GPU-compressed, not just renamed PNGs. */
async function verifyKtx2Variant(name: string, uri: string): Promise<void> {
  const gltf = JSON.parse(await readFile(abs(uri), 'utf8')) as VariantGltf;
  check(`${name}: KHR_texture_basisu is declared as required`, (gltf.extensionsRequired ?? []).includes('KHR_texture_basisu'));
  const images = gltf.images ?? [];
  check(`${name}: every image is a .ktx2 file`, images.length > 0 && images.every((image) => image.uri?.endsWith('.ktx2') === true),
    `${images.length} images`);
  const textures = gltf.textures ?? [];
  check(`${name}: every texture binds a KTX2 source`, textures.length > 0
    && textures.every((texture) => typeof texture.extensions?.KHR_texture_basisu?.source === 'number'));
  const textureDir = path.posix.join(path.posix.dirname(uri), 'textures');
  let residual = 0;
  try {
    residual = (await readdir(abs(textureDir))).filter((entry) => /\.(png|jpe?g)$/i.test(entry)).length;
  } catch {
    residual = 0;
  }
  check(`${name}: no residual PNG/JPEG textures`, residual === 0, `${residual} files`);
  const invalid: string[] = [];
  for (const image of images) {
    if (!image.uri?.endsWith('.ktx2')) continue;
    const file = abs(path.posix.join(path.posix.dirname(uri), decodeURIComponent(image.uri)));
    if (!(await ktx2HeaderValid(file))) invalid.push(image.uri);
  }
  check(`${name}: every KTX2 has a valid 2D BasisLZ header with BC block alignment`, invalid.length === 0,
    invalid.length === 0 ? `${images.length} files` : `${invalid.length} invalid: ${invalid.slice(0, 3).join(', ')}`);

  // Dedicated regression guard: BC block formats require 4-aligned base-level
  // dimensions. Kept as its own check so a future non-aligned cook is reported
  // explicitly with the offending file count, not folded into the header check.
  const unaligned: string[] = [];
  for (const image of images) {
    if (!image.uri?.endsWith('.ktx2')) continue;
    const file = abs(path.posix.join(path.posix.dirname(uri), decodeURIComponent(image.uri)));
    const header = await readKtx2Header(file);
    if (header && (header.readUInt32LE(20) % 4 !== 0 || header.readUInt32LE(24) % 4 !== 0)) {
      unaligned.push(image.uri);
    }
  }
  check(`${name}: every KTX2 base dimension is 4-aligned (BC block requirement)`, unaligned.length === 0,
    unaligned.length === 0 ? `${images.length} files, 0 unaligned` : `${unaligned.length} unaligned of ${images.length}: ${unaligned.slice(0, 3).join(', ')}`);
}

interface GlbJson {
  meshes?: Array<{ name?: string }>;
  materials?: Array<{
    name?: string;
    alphaMode?: string;
    doubleSided?: boolean;
    pbrMetallicRoughness?: { baseColorFactor?: number[]; metallicFactor?: number; roughnessFactor?: number };
    emissiveFactor?: number[];
  }>;
  scenes?: Array<{ extras?: { lightBindings?: Array<{ lightId: string; intensity: number; color: number[] }> } }>;
}

/** glTF omits values equal to the spec defaults; restore them before comparing. */
const GLTF_DEFAULTS = {
  baseColorFactor: [1, 1, 1, 1],
  metallicFactor: 1,
  roughnessFactor: 1,
  emissiveFactor: [0, 0, 0],
} as const;

async function readGlbJson(relative: string): Promise<GlbJson> {
  const buffer = await readFile(abs(relative));
  if (buffer.toString('ascii', 0, 4) !== 'glTF') throw new Error(`${relative} is not a GLB`);
  const jsonLength = buffer.readUInt32LE(12);
  return JSON.parse(buffer.toString('utf8', 20, 20 + jsonLength)) as GlbJson;
}

/** Float32 glTF storage needs a tolerance when comparing with JSON source values. */
function arrayClose(a: readonly number[] | undefined, b: readonly number[], eps = 1e-5): boolean {
  return a !== undefined && a.length === b.length && a.every((value, index) => Math.abs(value - b[index]!) <= eps);
}

async function main(): Promise<void> {
  const cookLog = await readJson('reports/p1/cook-log.json') as CookLog;
  check('cook log declares its transferSet algorithm', Boolean(cookLog.transferSetAlgorithm), cookLog.transferSetAlgorithm);
  check('cook log declares structured blockers', cookLog.blockers.length > 0, `${cookLog.blockers.length} blockers`);
  check('every blocker has a code, severity and message', cookLog.blockers.every(
    (b) => Boolean(b.id && b.code && b.message) && ['error', 'warning'].includes(b.severity),
  ));
  check('every blocker declares how it can be closed', cookLog.blockers.every(
    (b) => ['fixable_in_code', 'external_tool', 'human_decision', 'deferred_to_p2'].includes(b.resolution) && b.action.length > 0,
  ));
  check('render runtime absence is explicitly declared', cookLog.blockers.some(
    (b) => b.code === 'RENDER_RUNTIME_NOT_IMPLEMENTED' && b.resolution === 'deferred_to_p2',
  ));
  check('no unresolved fixable_in_code blockers remain', !cookLog.blockers.some((b) => b.resolution === 'fixable_in_code'),
    cookLog.blockers.filter((b) => b.resolution === 'fixable_in_code').map((b) => b.code).join(', ') || 'none');

  const index = parseSceneIndex(await readJson('scenes/index.json'));
  check('default startup scene is procedural T01', index.defaultStartupSceneId === 't01_color_bounce_box');
  check('default heavy scene is Bistro', index.defaultHeavySceneId === 'bistro_web');
  check('registered scenes include the four asset scenes + the procedural T05, T09 & T12 labs',
    index.scenes.length === 7
      && ['t01_color_bounce_box', 't05_lighting_lab', 't09_avboit_lab', 't12_volumetric_lab', 'bistro_web', 'sponza_intel_web', 'san_miguel_web']
        .every((id) => index.scenes.some((s) => s.sceneId === id)),
    index.scenes.map((s) => s.sceneId).join(', '));

  const readiness: Record<string, string> = {};
  for (const scene of index.scenes) {
    const manifest = parseManifest(await readJson(scene.manifestPath));
    readiness[scene.sceneId] = manifest.readiness;
    check(`${scene.sceneId}: notice file`, manifest.license.localNoticePath ? await exists(manifest.license.localNoticePath) : false, manifest.license.localNoticePath ?? 'missing');
    await verifyHash(`${scene.sceneId}: cooked`, manifest.cooked.uri, manifest.cooked.sha256);
    const replayMissingIsDeclared = cookLog.blockers.some((b) => b.code === 'NO_CAMERA_REPLAY' && b.scenes.includes(scene.sceneId));
    await verifyHash(`${scene.sceneId}: replay`, manifest.replay.uri, manifest.replay.sha256, {
      allowMissing: replayMissingIsDeclared,
      reason: replayMissingIsDeclared ? 'declared as NO_CAMERA_REPLAY blocker' : '',
    });
    if (!manifest.replay.uri) {
      check(`${scene.sceneId}: missing replay is declared as a blocker`, replayMissingIsDeclared, 'otherwise the suite would hide a gap');
    } else {
      const replayDir = path.posix.dirname(manifest.replay.uri);
      const replayFiles = (await readdir(abs(replayDir))).filter((name) => name.endsWith('.replay.json')).sort();
      const specs = [];
      for (const name of replayFiles) specs.push(parseReplay(await readJson(`${replayDir}/${name}`)));
      check(`${scene.sceneId}: all replay files parse with the fixed 600-frame contract`,
        specs.length > 0 && specs.every((spec) => spec.frameCount === 600 && spec.tickRateHz === 60 && spec.seed === 36449),
        replayFiles.join(', '));
      const replayIds = new Set(specs.map((spec) => spec.replayId));
      check(`${scene.sceneId}: available profiles reference a generated replay`,
        manifest.profiles.filter((p) => p.status === 'available').every((p) => p.cameraReplayId !== null && replayIds.has(p.cameraReplayId)),
        [...replayIds].join(', '));
      if (specs.some((spec) => spec.notes?.includes('PROVISIONAL'))) {
        check(`${scene.sceneId}: provisional replay is declared for human review`,
          cookLog.blockers.some((b) => b.code === 'CAMERA_REPLAY_PROVISIONAL'
            && b.scenes.includes(scene.sceneId) && b.resolution === 'human_decision'));
      }
    }
    for (const variant of manifest.variants) {
      const name = `${scene.sceneId}/${variant.id}`;
      await verifyHash(name, variant.uri, variant.sha256);
      await verifyTransferSet(name, variant, cookLog.transferSetAlgorithm);
      if (variant.uri && /(_web|\/web\/)/.test(variant.uri)) await verifyKtx2Variant(name, variant.uri);
    }
    if (scene.sceneId === 'bistro_web') {
      check('Bistro exterior profile converted with Blender', manifest.profiles.some(
        (profile) => profile.id === 'exterior' && profile.status === 'available',
      ));
    }
    check(`${scene.sceneId}: variants produced`, manifest.variants.length > 0, `${manifest.variants.length} variants`);
    check(`${scene.sceneId}: status cooked`, manifest.status === 'cooked', manifest.status);
    const localBlockers = cookLog.blockers.filter((b) => b.scenes.includes(scene.sceneId));
    const expectedReadiness = localBlockers.some((b) => b.code === 'NO_PRIMARY_VARIANT')
      ? 'unavailable'
      : (localBlockers.length > 0 ? 'degraded' : 'ready');
    check(`${scene.sceneId}: readiness matches its blockers`, manifest.readiness === expectedReadiness,
      `${manifest.readiness} vs ${expectedReadiness} (${localBlockers.map((b) => b.code).join(', ') || 'no blockers'})`);
    // T01, T05 and T09 are zero-asset procedural scenes sharing
    // scenes/procedural/manifest.json, so none has a downloaded archive.
    const proceduralScene = scene.sceneId === 't01_color_bounce_box'
      || scene.sceneId === 't05_lighting_lab'
      || scene.sceneId === 't09_avboit_lab'
      || scene.sceneId === 't12_volumetric_lab';
    check(`${scene.sceneId}: readiness is not conflated with status`,
      manifest.status !== 'cooked' || manifest.readiness !== 'ready' || proceduralScene,
      `status=${manifest.status} readiness=${manifest.readiness}`);
    check(`${scene.sceneId}: archive hash recorded`, manifest.source.archiveSha256 !== null || proceduralScene, manifest.source.archiveFilename ?? 'procedural');
    check(`${scene.sceneId}: unavailable profiles are declared`, manifest.profiles.every(
      (profile) => profile.status !== 'unavailable' || Boolean(profile.reason),
    ));
  }
  check('no unavailable scene is enabled in the index', index.scenes.every(
    (scene) => readiness[scene.sceneId] !== 'unavailable' || !scene.enabled,
  ));

  const procedural = parseProceduralScene(await readJson('scenes/procedural/T01.scene.json'));
  check('T01 room is 4x3x4 m', procedural.bounds.size[0] === 4 && procedural.bounds.size[1] === 3 && procedural.bounds.size[2] === 4);
  check('T01 has red wall, green wall and pure metal', ['wall_left_red', 'wall_right_green', 'metal_sphere'].every((id) => procedural.objects.some((o) => o.id === id)));
  const glb = await readFile(abs('assets/cooked/procedural/T01.glb'));
  check('T01 GLB magic', glb.toString('ascii', 0, 4) === 'glTF', `${glb.length} bytes`);
  const glbJson = await readGlbJson('assets/cooked/procedural/T01.glb');
  const meshIds = procedural.objects
    .filter((object) => object.material && object.kind !== 'fog_box')
    .map((object) => object.id)
    .sort();
  const glbMeshNames = (glbJson.meshes ?? []).map((mesh) => mesh.name ?? '').sort();
  check('T01 GLB mesh set matches scene.json', JSON.stringify(meshIds) === JSON.stringify(glbMeshNames),
    `${glbMeshNames.length} meshes`);
  for (const object of procedural.objects) {
    if (!object.material || object.kind === 'fog_box') continue;
    const material = glbJson.materials?.find((entry) => entry.name === `${object.id}_mat`);
    const pbr = material?.pbrMetallicRoughness;
    check(`T01 GLB/${object.id}: material matches scene.json`,
      Boolean(material)
      && arrayClose(pbr?.baseColorFactor ?? GLTF_DEFAULTS.baseColorFactor, [...object.material.baseColor, object.material.alpha])
      && Math.abs((pbr?.metallicFactor ?? GLTF_DEFAULTS.metallicFactor) - object.material.metallic) <= 1e-5
      && Math.abs((pbr?.roughnessFactor ?? GLTF_DEFAULTS.roughnessFactor) - object.material.roughness) <= 1e-5
      && arrayClose(material?.emissiveFactor ?? GLTF_DEFAULTS.emissiveFactor, object.material.emissive)
      && (material?.alphaMode ?? 'OPAQUE') === (object.material.alpha < 1 ? 'BLEND' : 'OPAQUE')
      && (material?.doubleSided ?? false) === object.material.doubleSided,
      material?.name ?? 'missing');
  }
  const lightBindings = glbJson.scenes?.[0]?.extras?.lightBindings ?? [];
  const expectedBindings = procedural.objects
    .filter((object) => object.light)
    .map((object) => ({ lightId: object.id, intensity: object.light!.intensity, color: [...object.light!.color] }));
  check('T01 GLB declares lightBindings matching scene.json', JSON.stringify(lightBindings) === JSON.stringify(expectedBindings),
    `${lightBindings.length} bindings`);

  const replay = parseReplay(await readJson('scenes/procedural/T01.replay.json'));
  check('replay frame count', replay.frameCount === 600);
  check('replay seed 36449', replay.seed === 36449);
  check('replay deterministic', JSON.stringify(sampleReplay(replay, 150)) === JSON.stringify(sampleReplay(replay, 150)));
  check('replay light step at frame 120', sampleReplay(replay, 120).events.includes('light_step_on'));
  check('replay light off at frame 240', sampleReplay(replay, 240).events.includes('light_step_off'));
  check('replay camera cut resets history', sampleReplay(replay, 300).historyReset === true);
  const objectById = new Map(procedural.objects.map((object) => [object.id, object]));
  check('replay lightIds resolve to scene objects with a light', [...new Set(replay.lights.map((l) => l.lightId))].every(
    (id) => Boolean(objectById.get(id)?.light),
  ), [...new Set(replay.lights.map((l) => l.lightId))].join(', '));
  check('replay animation objectIds resolve to scene objects', replay.animations.every(
    (animation) => objectById.has(animation.objectId),
  ));
  check('replay drives the bound light at frame 120', sampleReplay(replay, 120).lights.some(
    (light) => light.lightId === 'emissive_panel_moving' && light.enabled,
  ));
  check('replay arrays are sorted and unique', ['camera', 'lights', 'animations', 'events'].every(
    (key) => {
      const entries = replay[key as 'camera' | 'lights' | 'animations' | 'events'] as Array<{ frame: number }>;
      return entries.every((entry, i) => i === 0 || entries[i - 1]!.frame <= entry.frame);
    },
  ));

  const matrix = parseFeatureMatrix(FEATURE_MATRIX_P1);
  check('unsupported features all have reasons', matrix.features.filter((f) => f.status === 'unsupported').every((f) => f.reason !== null));
  // Chapter 2 (§2.4) promotes XeGTAO from a registered-only slot to a real
  // independent GPU baseline, so it must now be `supported` with a GPU-harness
  // reason rather than rejected by the feature guard.
  check('chapter-2 XeGTAO is supported with GPU evidence; M1 PCSS keeps its GPU-evidence reason',
    matrix.features.find((f) => f.id === 'xegtao')?.status === 'supported'
      && /verify-gi-transport\.mjs/.test(matrix.features.find((f) => f.id === 'xegtao')?.reason ?? '')
      && matrix.features.find((f) => f.id === 'pcss')?.status === 'supported'
      && /verify-multi-light\.mjs/.test(matrix.features.find((f) => f.id === 'pcss')?.reason ?? ''));
  const defaultConfig = expandConfig();
  const featureIssues = validateFeatureSupport(defaultConfig, matrix);
  check('default config does not enable unsupported features', featureIssues.filter((i) => i.severity === 'error').length === 0,
    featureIssues.filter((i) => i.severity === 'error').map((i) => i.code).join(', ') || 'no unsupported switches');
  const xegtaoConfig = expandConfig({ lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, aoBackend: 'xegtao' } });
  const pcssConfig = expandConfig({ lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, shadowFilter: 'pcss' } });
  check('feature guard accepts the implemented XeGTAO baseline',
    !validateFeatureSupport(xegtaoConfig, matrix).some((i) => i.code === 'FEATURE_UNSUPPORTED'));
  check('feature guard accepts the implemented pcss filter',
    !validateFeatureSupport(pcssConfig, matrix).some((i) => i.code === 'FEATURE_UNSUPPORTED'));

  const caps = deviceCaps.parse(await readJson('reports/p1/capability-probe.json'));
  const issues = validateCapabilities(defaultConfig, caps);
  const errors = issues.filter((issue) => issue.severity === 'error');
  check('default config compatible with local Chrome WebGPU', errors.length === 0, errors.map((e) => e.code).join(', ') || 'no capability errors');
  check('4-MRT pipeline created', caps.mrt4PipelineCreated);
  check('4-MRT pixel readback verifies opaque red', caps.mrt4ReadbackOk);
  check('probe MRT colour bytes match the 24 B/sample contract', caps.mrt4ColorBytesPerSample === GBUFFER_COLOR_BYTES_PER_SAMPLE,
    `${caps.mrt4ColorBytesPerSample} vs ${GBUFFER_COLOR_BYTES_PER_SAMPLE}`);
  check('compute storage ping-pong works', caps.computeStorageTextureOk);
  check('compute ping-pong pixel readback verifies the copied texels', caps.computeReadbackOk);
  check('mip storage view works', caps.mipStorageViewOk);
  check('GPU timestamp query valid', caps.timestampQuery && caps.timestampQueryValid);
  check('capability probe reported no errors', caps.errors.length === 0, caps.errors.join('; ') || 'no probe errors');
  check('probe launch flags are marked probe-only', caps.launchFlagsScope === 'probe_only', caps.launchFlagsScope);
  check('benchmark flags are declared separately', caps.benchmarkLaunchFlags.length > 0, caps.benchmarkLaunchFlags.join(' '));
  check('benchmark flags exclude the SwiftShader fallback', !caps.benchmarkLaunchFlags.some((flag) => flag.includes('swiftshader')));
  check('benchmark flags reach a hardware adapter', caps.benchmarkLaunchFlagsVerified,
    caps.launchAttempts.filter((a) => a.purpose === 'benchmark_validation').map((a) => `${a.flags.join(' ')} -> ${a.webgpuAvailable}`).join('; '));

  check('cook log has all three source archives', cookLog.sources.length === 3);
  for (const source of cookLog.sources) {
    const uri = `assets/raw/${source.filename}`;
    check(`${source.filename}: present`, await exists(uri));
    check(`${source.filename}: size matches expected`, source.sizeMatchesExpected);
    check(`${source.filename}: sha256 matches log`, (await sha256File(uri)) === source.sha256);
  }
  // ---- P1.6 environment layer (doc 9.4 sky/IBL separation, doc 12 T15) ----
  const envIndex = parseEnvironmentIndex(await readJson('environments/index.json'));
  check('environment index uses the frozen contract version', envIndex.schemaVersion === SCHEMA_VERSION,
    `${envIndex.schemaVersion} vs ${SCHEMA_VERSION}`);
  check('environment index freezes the strict_screen boundary (doc 9.4)',
    envIndex.strictScreenPolicy.giMissRadiance === 'zero'
    && envIndex.strictScreenPolicy.allowEnvironmentFallback === false
    && envIndex.strictScreenPolicy.allowIblInStrictResult === false);
  const requiredPresets = [
    'black', 'constant_0_5', 'constant_1', 'constant_2',
    'hemisphere_split', 'gradient_sky', 'studio_small_09_1k',
  ];
  check('every required environment preset is registered',
    requiredPresets.every((id) => envIndex.assets.some((asset) => asset.id === id)),
    envIndex.assets.map((asset) => asset.id).join(', '));
  check('every environment preset is available', envIndex.assets.every((asset) => asset.status === 'available'),
    envIndex.assets.filter((asset) => asset.status !== 'available').map((asset) => asset.id).join(', ') || 'none');
  for (const asset of envIndex.assets) {
    await verifyHash(`${asset.id}: hdr`, asset.uri, asset.sha256);
    check(`${asset.id}: local licence notice`, asset.license.localNoticePath
      ? await exists(asset.license.localNoticePath) : false,
    asset.license.localNoticePath ?? 'missing');
    if (asset.kind === 'procedural') {
      check(`${asset.id}: reproduces from declared parameters`,
        Object.keys(asset.source.parameters).length > 0 && asset.source.generator !== null);
    }
  }
  const fixedHdri = envIndex.assets.find((asset) => asset.id === 'studio_small_09_1k');
  check('fixed HDRI is CC0 with a recorded source URL', fixedHdri?.license.spdxExpression === 'CC0-1.0'
    && fixedHdri?.source.url?.startsWith('https://') === true && fixedHdri.sha256 !== null);
  check('fixed HDRI carries real HDR range', (fixedHdri?.maxRadiance ?? 0) > 1,
    `max ${fixedHdri?.maxRadiance ?? 0}`);
  check('constant fields give exact decoded radiance', envIndex.assets.filter((asset) => asset.id.startsWith('constant_'))
    .every((asset) => asset.meanRadiance === Number(asset.id.replace('constant_', '').replace('_', '.'))),
  envIndex.assets.filter((a) => a.id.startsWith('constant_')).map((a) => `${a.id}=${a.meanRadiance}`).join(', '));

  const strictBinding = envIndex.bindings.find((binding) => binding.inputMode === 'strict_screen');
  check('a strict_screen environment binding exists', Boolean(strictBinding));
  if (strictBinding) {
    const strictIssues = validateEnvironment(DEFAULT_RENDERER_CONFIG, envIndex, strictBinding);
    check('strict binding passes doc 9.4 GI-miss / IBL isolation',
      strictIssues.filter((issue) => issue.severity === 'error').length === 0,
      strictIssues.map((issue) => issue.code).join(', ') || 'clean');
  }
  const presentationBinding = envIndex.bindings.find((binding) => binding.inputMode === 'presentation');
  check('a presentation IBL binding exists', Boolean(presentationBinding));
  if (presentationBinding) {
    const presentationConfig = expandConfig({
      inputMode: 'presentation',
      lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, fallback: 'environment' },
    });
    const presentationIssues = validateEnvironment(presentationConfig, envIndex, presentationBinding);
    check('presentation IBL binding is valid under a presentation config',
      presentationIssues.filter((issue) => issue.severity === 'error').length === 0,
      presentationIssues.map((issue) => issue.code).join(', ') || 'clean');
    check('presentation IBL is refused under strict_screen',
      validateEnvironment(DEFAULT_RENDERER_CONFIG, envIndex, presentationBinding)
        .some((issue) => issue.code === 'ENV_BINDING_MODE_MISMATCH'));
  }

  const envPresetIds = new Set(envIndex.assets.map((asset) => asset.id));
  let envStateCount = 0;
  for (const dir of ['scenes/procedural', 'scenes/bistro', 'scenes/sponza', 'scenes/san-miguel']) {
    for (const name of (await readdir(abs(dir))).filter((entry) => entry.endsWith('.replay.json'))) {
      const spec = parseReplay(await readJson(`${dir}/${name}`));
      envStateCount += spec.environment.length;
      check(`${name}: environment presets all resolve`,
        spec.environment.every((state) => envPresetIds.has(state.presetId)));
      check(`${name}: strict replay keeps GI miss at zero and IBL off`,
        spec.environment.every((state) => !state.channels.giMissFallback
          && !state.channels.diffuseIrradiance && !state.channels.specularRadiance));
    }
  }
  check('frame-driven environment states exist in replays', envStateCount > 0, `${envStateCount} states`);
  const scan = parseReplay(await readJson('scenes/procedural/T15.environment.replay.json'));
  check('T15 environment scan switches at least five presets', scan.environment.length >= 5,
    scan.environment.map((state) => state.presetId).join(' -> '));
  check('T15 environment scan declares environment_switch events',
    scan.events.filter((event) => event.type === 'environment_switch').length >= 4);
  check('T15 environment scan has every scene light off',
    scan.lights.every((light) => !light.enabled && light.intensity === 0));
  check('environment_switch triggers an explicit history reset',
    scan.environment.slice(1).every((state) => sampleReplay(scan, state.frame).historyReset));
  check('cook log records every environment asset', cookLog.environments.length === envIndex.assets.length,
    `${cookLog.environments.length} vs ${envIndex.assets.length}`);
  check('environment IBL runtime gap is explicitly declared', cookLog.blockers.some(
    (b) => b.code === 'ENVIRONMENT_IBL_RUNTIME_DEFERRED' && b.resolution === 'deferred_to_p2'));

  check('asset hash report exists', await exists('reports/p1/asset-hashes.json'));
  const assetHashes = await readJson('reports/p1/asset-hashes.json') as {
    replays: Array<{ uri: string; sha256: string }>;
    environments: Array<{ uri: string; sha256: string }>;
  };
  check('every environment asset is registered in asset hashes',
    envIndex.assets.filter((asset) => asset.status === 'available')
      .every((asset) => assetHashes.environments.some((entry) => entry.uri === asset.uri && entry.sha256 === asset.sha256)),
    `${assetHashes.environments.length} entries`);
  const allReplayUris: string[] = [];
  for (const dir of ['scenes/procedural', 'scenes/bistro', 'scenes/sponza', 'scenes/san-miguel']) {
    for (const name of (await readdir(abs(dir))).filter((entry) => entry.endsWith('.replay.json'))) {
      allReplayUris.push(`${dir}/${name}`);
    }
  }
  check('every generated replay is registered in asset hashes',
    allReplayUris.every((uri) => assetHashes.replays.some((entry) => entry.uri === uri)),
    `${allReplayUris.length} replay files`);
  for (const entry of assetHashes.replays) {
    check(`${entry.uri}: sha256 matches asset hashes`, (await sha256File(entry.uri)) === entry.sha256);
  }

  const failed = checks.filter((entry) => entry.status === 'fail');
  const skipped = checks.filter((entry) => entry.status === 'skip');
  const passed = checks.filter((entry) => entry.status === 'pass');
  const nextActions = ['external_tool', 'human_decision', 'deferred_to_p2', 'fixable_in_code'].map((resolution) => ({
    resolution,
    blockers: cookLog.blockers
      .filter((blocker) => blocker.resolution === resolution)
      .map((blocker) => ({ code: blocker.code, action: blocker.action })),
  }));
  const report = {
    verifiedAtUTC: new Date().toISOString(),
    phase: 'P1.6',
    phaseBoundary: 'These checks validate frozen contracts, cooked assets (including environment HDRs), replay state and device capability data only. No RenderGraph runtime, three.js renderer, input system, UI, IBL implementation or M0-M3 render pass is exercised. Passing this suite is NOT a go signal for the rendering pipeline.',
    passed: passed.length,
    failed: failed.length,
    skipped: skipped.length,
    total: checks.length,
    capabilityIssues: issues,
    featureSupportIssues: featureIssues,
    blockers: cookLog.blockers,
    nextActions,
    readiness,
    checks,
  };
  await mkdir(abs('reports/p1'), { recursive: true });
  await writeFile(abs('reports/p1/verification.json'), `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  for (const entry of failed) console.error(`FAIL  ${entry.name}${entry.detail ? ` — ${entry.detail}` : ''}`);
  for (const entry of skipped) console.warn(`SKIP  ${entry.name} — ${entry.detail}`);
  console.log(`[verify:p1] ${passed.length} passed / ${failed.length} failed / ${skipped.length} skipped (${checks.length} total)`);
  console.log(`[verify:p1] ${cookLog.blockers.length} blockers surfaced; readiness ${JSON.stringify(readiness)}`);
  console.log(`[verify:p1] next actions ${nextActions.map((group) => `${group.resolution}=${group.blockers.length}`).join(', ')}`);
  if (failed.length > 0) process.exitCode = 1;
}

await main();
