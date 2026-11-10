import { readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import { SOURCES, CONVERTER_VERSIONS } from './sources.mjs';
import { computeTransferSet, TRANSFER_SET_ALGORITHM } from './transfer-set.mjs';
import {
  COOKED,
  EXTRACTED,
  REPORTS,
  ROOT,
  SCENES,
  exists,
  humanBytes,
  log,
  nowUTC,
  readJson,
  resolveRoot,
  sha256File,
  writeJson,
} from './util.mjs';

const COOKED_DIR_BY_SCENE = {
  t01_color_bounce_box: 'procedural',
  bistro_web: 'bistro',
  sponza_intel_web: 'sponza',
  san_miguel_web: 'san-miguel',
};

/** Doc 11.4: web variant transfer budget is 100-250 MB; use MiB as the practical bound. */
const WEB_TRANSFER_BUDGET_BYTES = 250 * 1024 * 1024;
/** Doc 11.4: heavy scene target is 1M-3M triangles. */
const HEAVY_TRIANGLE_MAX = 3_000_000;

/** Profiles that exist in the source but were not converted. */
const PROFILE_STATE = {
  'san_miguel_web:full': {
    status: 'unavailable',
    reason: 'Only the low-poly OBJ version was cooked in P1; the full PBRT cleanup is not converted.',
  },
};

async function listVariantDirs(sceneDir) {
  const out = [];
  for (const entry of await readdir(sceneDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const statsPath = path.join(sceneDir, entry.name, 'stats.json');
    if (await exists(statsPath)) out.push({ id: entry.name, stats: await readJson(statsPath) });
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
}

function variantFromStats(id, stats, gltfHash, transferSet, notes) {
  return {
    id,
    uri: stats.uri,
    sha256: gltfHash,
    transferSetSha256: transferSet.sha256,
    transferSetFileCount: transferSet.fileCount,
    maxTextureSize: stats.maxTextureSize,
    triangleTarget: stats.triangles,
    transferBytes: stats.transferBytes,
    encoderVersions: {
      geometry: stats.converterVersion,
      texture: stats.textureEncoding ?? (stats.maxTextureSize ? `sharp ${CONVERTER_VERSIONS.sharp} -> PNG` : 'PNG passthrough'),
    },
    notes,
  };
}

async function mainVariant(sceneId) {
  if (sceneId === 't01_color_bounce_box') {
    const uri = 'assets/cooked/procedural/T01.glb';
    const file = resolveRoot(uri);
    return { uri, file, stats: null, hash: await sha256File(file) };
  }
  const preferred = sceneId === 'bistro_web' ? 'interior_web' : 'web';
  const dir = path.join(COOKED, COOKED_DIR_BY_SCENE[sceneId], preferred);
  const statsPath = path.join(dir, 'stats.json');
  if (!(await exists(statsPath))) return null;
  const stats = await readJson(statsPath);
  const file = resolveRoot(stats.uri);
  return { uri: stats.uri, file, stats, hash: await sha256File(file) };
}

function blocker(id, code, severity, scenes, message) {
  return { id, code, severity, scenes, message };
}

/** Per-scene readiness is derived from measurable facts, never from `status` alone. */
function sceneBlockers(sceneId, manifest, primary, replayNotes) {
  const found = [];
  if (!primary) {
    found.push(blocker(`${sceneId}_no_primary`, 'NO_PRIMARY_VARIANT', 'error', [sceneId], `${sceneId}: no primary cooked variant`));
    return found;
  }
  const transferBytes = manifest.cooked.transferBytes ?? 0;
  if (sceneId !== 't01_color_bounce_box' && transferBytes > WEB_TRANSFER_BUDGET_BYTES) {
    found.push(blocker(
      `${sceneId}_transfer_budget`, 'WEB_TRANSFER_OVER_BUDGET', 'error', [sceneId],
      `${sceneId}: web variant is ${humanBytes(transferBytes)}, above the doc 11.4 250 MiB bound; KTX2/meshopt compression is required before benchmark use.`,
    ));
  }
  const triangles = manifest.cooked.triangleCount ?? 0;
  if (sceneId !== 't01_color_bounce_box' && triangles > HEAVY_TRIANGLE_MAX) {
    found.push(blocker(
      `${sceneId}_triangle_budget`, 'TRIANGLE_OVER_TARGET', 'warning', [sceneId],
      `${sceneId}: ${triangles.toLocaleString('en-US')} triangles exceed the doc 11.4 1M-3M heavy-scene target; an LOD/decimation pass is needed for a fair fixed-budget comparison.`,
    ));
  }
  if (!manifest.replay.uri) {
    found.push(blocker(
      `${sceneId}_no_replay`, 'NO_CAMERA_REPLAY', 'error', [sceneId],
      `${sceneId}: no fixed camera replay; the scene cannot be used for a reproducible benchmark.`,
    ));
  } else if (sceneId !== 't01_color_bounce_box' && replayNotes?.includes('PROVISIONAL')) {
    found.push(blocker(
      `${sceneId}_provisional_replay`, 'CAMERA_REPLAY_PROVISIONAL', 'warning', [sceneId],
      `${sceneId}: fixed replay exists but its camera path is derived from glTF AABBs and is not visually validated; human review is required before it is used as a benchmark reference.`,
    ));
  }
  for (const profile of manifest.profiles) {
    if (profile.status === 'unavailable') {
      found.push(blocker(
        `${sceneId}_profile_${profile.id}`, 'PROFILE_UNAVAILABLE', 'warning', [sceneId],
        `${sceneId}/${profile.id}: ${profile.reason}`,
      ));
    }
  }
  if (manifest.license.modifications.includes('Human confirmation')) {
    found.push(blocker(
      `${sceneId}_licence`, 'LICENCE_CONFIRMATION_REQUIRED', 'warning', [sceneId],
      `${sceneId}: packaged licence wording conflicts with the archive index; human confirmation required before redistribution.`,
    ));
  }
  return found;
}

function deriveReadiness(blockers) {
  if (blockers.some((entry) => entry.code === 'NO_PRIMARY_VARIANT')) return 'unavailable';
  return blockers.length === 0 ? 'ready' : 'degraded';
}

export async function finalize() {
  const sourceRecords = [];
  for (const source of SOURCES) {
    const file = resolveRoot(path.join('assets', 'raw', source.filename));
    if (!(await exists(file))) {
      log(`source missing: ${source.filename}`);
      continue;
    }
    const info = await stat(file);
    sourceRecords.push({
      id: source.id,
      filename: source.filename,
      url: source.url,
      landingPage: source.landingPage,
      expectedBytes: source.expectedBytes,
      actualBytes: info.size,
      sizeMatchesExpected: info.size === source.expectedBytes,
      sha256: await sha256File(file),
      retrievedAtUTC: info.mtime.toISOString(),
      licence: source.licence,
      notice: source.notice,
    });
  }

  const index = await readJson('scenes/index.json');
  const sceneRecords = [];
  const blockers = [];
  for (const scene of index.scenes) {
    const manifestPath = scene.manifestPath;
    const manifest = await readJson(manifestPath);
    const source = sourceRecords.find((record) => manifest.source.archiveFilename === record.filename)
      ?? sourceRecords.find((record) => scene.sceneId.includes(record.id));

    if (source) {
      manifest.source.archiveSha256 = source.sha256;
      manifest.source.archiveBytes = source.actualBytes;
      manifest.source.retrievedAtUTC = source.retrievedAtUTC;
    }

    const notePath = manifest.license.localNoticePath;
    const noticeExists = notePath ? await exists(resolveRoot(notePath)) : false;

    for (const profile of manifest.profiles) {
      const state = PROFILE_STATE[`${scene.sceneId}:${profile.id}`];
      profile.status = state?.status ?? 'available';
      profile.reason = state?.reason ?? null;
    }

    const variants = [];
    const sceneKey = COOKED_DIR_BY_SCENE[scene.sceneId];
    const cookedDir = path.join(COOKED, sceneKey);
    if (await exists(cookedDir)) {
      for (const { id, stats } of await listVariantDirs(cookedDir)) {
        const gltfFile = resolveRoot(stats.uri);
        const hash = await sha256File(gltfFile);
        const transferSet = await computeTransferSet(stats.uri);
        if (transferSet.missing.length > 0) {
          blockers.push(blocker(
            `${scene.sceneId}_${id}_missing_files`, 'TRANSFER_SET_INCOMPLETE', 'error', [scene.sceneId],
            `${scene.sceneId}/${id}: ${transferSet.missing.length} declared external files are missing.`,
          ));
        }
        variants.push(variantFromStats(
          id, stats, hash, transferSet,
          stats.missingTextures ? `${stats.missingTextures} unresolved texture references` : null,
        ));
      }
    }
    if (sceneKey === 'procedural') {
      const uri = 'assets/cooked/procedural/T01.glb';
      const hash = await sha256File(resolveRoot(uri));
      const bytes = (await stat(resolveRoot(uri))).size;
      const transferSet = await computeTransferSet(uri);
      for (const id of ['quality', 'web']) {
        variants.push({
          id,
          uri,
          sha256: hash,
          transferSetSha256: transferSet.sha256,
          transferSetFileCount: transferSet.fileCount,
          maxTextureSize: null,
          triangleTarget: null,
          transferBytes: bytes,
          encoderVersions: { geometry: 'gltf-transform 4.5.1', texture: 'none (procedural colours)' },
          notes: 'both variants currently reference the same generated GLB',
        });
      }
    }
    manifest.variants = variants;

    const primary = await mainVariant(scene.sceneId);
    if (primary) {
      manifest.cooked.uri = primary.uri;
      manifest.cooked.sha256 = primary.hash;
      manifest.cooked.converterVersion = primary.stats?.converterVersion ?? 'gltf-transform 4.5.1';
      manifest.cooked.optionsHash = primary.stats?.optionsHash ?? null;
      manifest.cooked.triangleCount = primary.stats?.triangles ?? null;
      manifest.cooked.materialCount = primary.stats?.materials ?? null;
      manifest.cooked.textureBytes = primary.stats?.textureBytes ?? 0;
      manifest.cooked.geometryBytes = primary.stats?.geometryBytes ?? null;
      manifest.cooked.transferBytes = primary.stats?.transferBytes ?? (await stat(primary.file)).size;
      manifest.status = 'cooked';
    }

    let replayNotes = null;
    if (manifest.replay.uri && await exists(resolveRoot(manifest.replay.uri))) {
      manifest.replay.sha256 = await sha256File(resolveRoot(manifest.replay.uri));
      replayNotes = (await readJson(manifest.replay.uri)).notes ?? null;
    }

    const local = sceneBlockers(scene.sceneId, manifest, primary, replayNotes);
    blockers.push(...local);
    manifest.readiness = deriveReadiness(local);
    await writeJson(manifestPath, manifest);

    sceneRecords.push({
      sceneId: scene.sceneId,
      manifestPath,
      status: manifest.status,
      readiness: manifest.readiness,
      noticeExists,
      blockerCodes: local.map((entry) => entry.code),
      variants: variants.map((v) => ({
        id: v.id,
        transferBytes: v.transferBytes,
        triangleTarget: v.triangleTarget,
        transferSetSha256: v.transferSetSha256,
        transferSetFileCount: v.transferSetFileCount,
      })),
      primaryTransferBytes: manifest.cooked.transferBytes,
      primaryUri: manifest.cooked.uri,
    });
    log(`${scene.sceneId}: ${manifest.status} / ${manifest.readiness}, ${variants.length} variants, primary ${humanBytes(manifest.cooked.transferBytes)}`);
  }

  const textureLogPath = path.join(EXTRACTED, 'bistro', 'texture-cook-log.json');
  const textureLog = await exists(textureLogPath) ? await readJson(textureLogPath) : null;

  // P1.6: environment assets are benchmark inputs too. Hash every declared
  // .hdr, verify its notice, and never let an unavailable preset pass silently.
  const envIndex = await readJson('environments/index.json');
  const environmentRecords = [];
  for (const asset of envIndex.assets) {
    if (asset.status !== 'available' || !asset.uri) {
      environmentRecords.push({ id: asset.id, status: asset.status, uri: null, sha256: null, bytes: null });
      blockers.push(blocker(
        `environment_${asset.id}_unavailable`, 'ENVIRONMENT_UNAVAILABLE', 'error', [],
        `Environment preset ${asset.id} is ${asset.status}; no fixed HDRI baseline is available for M1 (doc 9.4).`,
      ));
      continue;
    }
    const file = resolveRoot(asset.uri);
    const hash = await sha256File(file);
    const bytes = (await stat(file)).size;
    if (hash !== asset.sha256 || bytes !== asset.bytes) {
      blockers.push(blocker(
        `environment_${asset.id}_drift`, 'ENVIRONMENT_HASH_DRIFT', 'error', [],
        `Environment preset ${asset.id} changed on disk; re-run \`pnpm cook environments\`.`,
      ));
    }
    if (asset.license.localNoticePath && !(await exists(resolveRoot(asset.license.localNoticePath)))) {
      blockers.push(blocker(
        `environment_${asset.id}_notice`, 'ENVIRONMENT_NOTICE_MISSING', 'error', [],
        `Environment preset ${asset.id} has no local licence notice.`,
      ));
    }
    environmentRecords.push({ id: asset.id, status: 'available', uri: asset.uri, sha256: hash, bytes });
  }
  log(`environments: ${environmentRecords.filter((e) => e.status === 'available').length}/${environmentRecords.length} available`);

  // Phase-level blockers apply to the whole P1 slice, not to a single scene.
  blockers.push(
    blocker('geometry_compression_missing', 'NO_GEOMETRY_COMPRESSION', 'warning', [],
      'Web variants now use KTX2 BasisLZ/ETC1S textures (toktx 4.4.2) and meshopt LOD, but geometry buffers are still uncompressed: EXT_meshopt_compression / Draco are not applied. All web variants are within the transfer budget without them.'),
    blocker('bistro_bc5_visual', 'NORMAL_MAP_VISUAL_CHECK', 'warning', [],
      'Bistro interior ATI2/BC5 normal maps had their Z channel reconstructed from R/G by tools/cook/textures.py; Blender-converted exterior textures were imported by Blender. Both need a visual channel/zero-orientation check.'),
    blocker('environment_runtime_deferred', 'ENVIRONMENT_IBL_RUNTIME_DEFERRED', 'warning', [],
      'Environment assets, provenance, three-way channel contracts and frame-driven replays are ready, but no renderer applies IBL, sky reprojection or GI miss policy yet. The preview uses three.js built-in environment mapping, which is NOT the target pipeline.'),
    blocker('offline_reference_missing', 'NO_OFFLINE_REFERENCE', 'warning', [],
      'Offline path-traced reference HDRs and convergence criteria are not produced in P1; only provisional fixed camera replays exist now.'),
    blocker('m0_graph_validation_deferred', 'M0_GRAPH_VALIDATION_DEFERRED', 'warning', [],
      'M0 graph validation (compute -> mip -> pass -> ping-pong) belongs to P2; P1 only probes device capabilities.'),
    blocker('render_runtime_not_implemented', 'RENDER_RUNTIME_NOT_IMPLEMENTED', 'error', [],
      'No React panel, InputSource, RenderGraph runtime or three.js WebGPURenderer exists yet: three@0.187.0 is never imported. This suite validates contracts, assets and device data only.'),
  );

  /** Every blocker says how it can actually be closed, so the report is actionable. */
  const RESOLUTION_BY_CODE = {
    NO_PRIMARY_VARIANT: 'fixable_in_code',
    NO_CAMERA_REPLAY: 'fixable_in_code',
    TRANSFER_SET_INCOMPLETE: 'fixable_in_code',
    CAMERA_REPLAY_PROVISIONAL: 'human_decision',
    WEB_TRANSFER_OVER_BUDGET: 'external_tool',
    TRIANGLE_OVER_TARGET: 'external_tool',
    PROFILE_UNAVAILABLE: 'external_tool',
    NO_GEOMETRY_COMPRESSION: 'deferred_to_p2',
    ENVIRONMENT_UNAVAILABLE: 'external_tool',
    ENVIRONMENT_HASH_DRIFT: 'fixable_in_code',
    ENVIRONMENT_NOTICE_MISSING: 'fixable_in_code',
    ENVIRONMENT_IBL_RUNTIME_DEFERRED: 'deferred_to_p2',
    LICENCE_CONFIRMATION_REQUIRED: 'human_decision',
    NORMAL_MAP_VISUAL_CHECK: 'human_decision',
    NO_OFFLINE_REFERENCE: 'external_tool',
    M0_GRAPH_VALIDATION_DEFERRED: 'deferred_to_p2',
    RENDER_RUNTIME_NOT_IMPLEMENTED: 'deferred_to_p2',
  };
  const ACTION_BY_CODE = {
    NO_PRIMARY_VARIANT: 'Run the cook conversion for this scene.',
    NO_CAMERA_REPLAY: 'Run `pnpm cook replays`.',
    TRANSFER_SET_INCOMPLETE: 'Re-run the variant cook and restore the missing declared files.',
    CAMERA_REPLAY_PROVISIONAL: 'Visually review and author the camera path, then clear replay.notes.',
    WEB_TRANSFER_OVER_BUDGET: 'Re-run KTX2 encoding (toktx 4.4.2 is deployed in tools/bin/ktx) and/or apply EXT_meshopt_compression to geometry.',
    TRIANGLE_OVER_TARGET: 'Increase the simplify ratio in tools/cook/postprocess.mjs LOD_TARGETS and re-run `pnpm cook postprocess`.',
    PROFILE_UNAVAILABLE: 'San Miguel full needs the PBRT-cleanup OBJ converted; Bistro exterior was converted with Blender 5.2.3 in this asset pass.',
    NO_GEOMETRY_COMPRESSION: 'Optional P2 optimisation: apply EXT_meshopt_compression / Draco once a runtime loader can decode it; budgets are already met.',
    ENVIRONMENT_UNAVAILABLE: 'Download the declared CC0 HDRI into assets/raw/environments/ and re-run `pnpm cook environments`.',
    ENVIRONMENT_HASH_DRIFT: 'Re-run `pnpm cook environments` so environments/index.json matches the cooked .hdr files.',
    ENVIRONMENT_NOTICE_MISSING: 'Restore the local licence notice listed in environments/index.json.',
    ENVIRONMENT_IBL_RUNTIME_DEFERRED: 'P2: implement background/diffuse/specular IBL, sky reprojection and the strict_screen GI miss policy in the RenderGraph.',
    LICENCE_CONFIRMATION_REQUIRED: 'A human must confirm which licence wording governs redistribution before publishing these assets.',
    NORMAL_MAP_VISUAL_CHECK: 'Visually inspect the reconstructed BC5 normal-map Z channel.',
    NO_OFFLINE_REFERENCE: 'Render path-traced reference HDRs with an offline renderer (PBRT/Mitsuba) and record convergenceCriterion.',
    M0_GRAPH_VALIDATION_DEFERRED: 'P2 M0 go/no-go: validate compute -> mip -> pass -> ping-pong in the real RenderGraph without CPU readback.',
    RENDER_RUNTIME_NOT_IMPLEMENTED: 'P2: build the Vite + React DOM panel, InputSource, RenderGraph runtime and three WebGPU adapter, starting at M0.',
  };
  for (const entry of blockers) {
    entry.resolution = RESOLUTION_BY_CODE[entry.code] ?? 'fixable_in_code';
    entry.action = ACTION_BY_CODE[entry.code] ?? 'Investigate and resolve in code.';
  }

  const cookLog = {
    generatedAtUTC: nowUTC(),
    phase: 'P1.6',
    transferSetAlgorithm: TRANSFER_SET_ALGORITHM,
    converterVersions: CONVERTER_VERSIONS,
    sources: sourceRecords,
    scenes: sceneRecords,
    environments: environmentRecords,
    textureConversion: textureLog
      ? { count: textureLog.count, failures: textureLog.entries.filter((e) => e.error).length }
      : null,
    blockers,
    unresolved: blockers.map((entry) => entry.message),
  };
  await writeJson(path.join(REPORTS, 'cook-log.json'), cookLog);

  // Every generated replay is hashed, including per-profile replays that are
  // not the scene's primary replay.uri (e.g. Bistro exterior).
  const replays = [];
  for (const sceneDir of await readdir(SCENES)) {
    const dir = path.join(SCENES, sceneDir);
    if (!(await exists(path.join(dir, 'manifest.json')))) continue;
    for (const name of (await readdir(dir)).filter((entry) => entry.endsWith('.replay.json')).sort()) {
      const file = path.join(dir, name);
      replays.push({
        uri: path.relative(ROOT, file).replaceAll('\\', '/'),
        sha256: await sha256File(file),
      });
    }
  }
  await writeJson(path.join(REPORTS, 'asset-hashes.json'), {
    generatedAtUTC: nowUTC(),
    sources: sourceRecords.map(({ id, filename, sha256, actualBytes }) => ({ id, filename, sha256, bytes: actualBytes })),
    environments: environmentRecords.filter((entry) => entry.status === 'available'),
    replays,
  });
  log(`cook log written to ${path.relative(ROOT, path.join(REPORTS, 'cook-log.json'))} (${blockers.length} blockers)`);
}

if (process.argv[1]?.endsWith('finalize.mjs')) await finalize();
