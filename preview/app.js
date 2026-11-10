import {
  ACESFilmicToneMapping,
  Box3,
  Color,
  DirectionalLight,
  EquirectangularReflectionMapping,
  HemisphereLight,
  PerspectiveCamera,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGPURenderer,
} from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const $ = (id) => document.getElementById(id);
const logEl = $('log');
function log(message, isError = false) {
  const line = document.createElement('div');
  if (isError) line.className = 'err';
  line.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  logEl.appendChild(line);
  // Bound the DOM: an unbounded log eventually makes the side panel scroll and
  // its scrollbar appear/disappear, which reads as the UI "drifting".
  while (logEl.childElementCount > 80 && logEl.firstElementChild) {
    logEl.removeChild(logEl.firstElementChild);
  }
  logEl.scrollTop = logEl.scrollHeight;
}

const humanBytes = (bytes) => {
  if (!Number.isFinite(bytes)) return '—';
  const units = ['B', 'KiB', 'MiB', 'GiB'];
  let value = bytes;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i += 1; }
  return `${value.toFixed(i === 0 ? 0 : 2)} ${units[i]}`;
};

const state = {
  index: null,
  verification: null,
  environmentIndex: null,
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  current: null,
  rgbeLoader: null,
  envTextures: new Map(),
  combos: {},
};

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  return response.json();
}

/**
 * DOM listbox instead of a native <select>. A native select opens an OS-level
 * popup above the continuously rendered WebGPU canvas; on Windows Chrome that
 * popup can make the viewport look like it is shifting/flickering. These menus
 * live entirely inside the side panel and never create a separate window.
 */
const comboboxes = [];
function closeAllComboboxes(except = null) {
  for (const combo of comboboxes) if (combo !== except) combo.close();
}
function createCombobox({ triggerId, menuId, options, initial, onChange }) {
  const trigger = $(triggerId);
  const menu = $(menuId);
  let value = initial ?? options[0]?.value ?? '';
  const api = {
    getValue: () => value,
    close: () => {
      menu.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
    },
  };
  const render = () => {
    trigger.textContent = options.find((option) => option.value === value)?.label ?? value;
    trigger.setAttribute('aria-expanded', menu.hidden ? 'false' : 'true');
    for (const item of menu.querySelectorAll('[data-value]')) {
      item.setAttribute('aria-selected', item.dataset.value === value ? 'true' : 'false');
    }
  };
  for (const option of options) {
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'combobox-option';
    item.setAttribute('role', 'option');
    item.dataset.value = option.value;
    item.textContent = option.label;
    item.addEventListener('click', (event) => {
      event.stopPropagation();
      const changed = option.value !== value;
      value = option.value;
      api.close();
      render();
      if (changed && onChange) onChange(value);
    });
    menu.appendChild(item);
  }
  trigger.addEventListener('click', (event) => {
    event.stopPropagation();
    const shouldOpen = menu.hidden;
    closeAllComboboxes(api);
    menu.hidden = !shouldOpen;
    render();
  });
  comboboxes.push(api);
  render();
  return api;
}
document.addEventListener('click', () => closeAllComboboxes());
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') closeAllComboboxes();
});

async function initRenderer() {
  const viewport = $('viewport');
  const renderer = new WebGPURenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.outputColorSpace = SRGBColorSpace;
  viewport.prepend(renderer.domElement);

  await renderer.init();
  $('backend').textContent = renderer.backend?.isWebGPUBackend ? 'WebGPU' : (renderer.backend?.constructor?.name ?? 'unknown');
  const features = ['texture-compression-bc', 'texture-compression-astc', 'texture-compression-etc2', 'texture-compression-s3tc']
    .filter((name) => renderer.hasFeature(name));
  log(`renderer initialised; compressed texture features: ${features.join(', ') || 'none reported'}`);

  const scene = new Scene();
  scene.background = new Color(0xdfe6f0);
  const camera = new PerspectiveCamera(60, viewport.clientWidth / viewport.clientHeight, 0.05, 10000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const ktx2 = new KTX2Loader()
    .setTranscoderPath('/node_modules/three/examples/jsm/libs/basis/')
    .detectSupport(renderer);
  const loader = new GLTFLoader();
  loader.setKTX2Loader(ktx2);
  loader.setMeshoptDecoder(MeshoptDecoder);

  Object.assign(state, { renderer, scene, camera, controls, loader, rgbeLoader: new RGBELoader() });

  let frames = 0;
  let last = performance.now();
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
    frames += 1;
    const now = performance.now();
    if (now - last >= 1000) {
      $('fps').textContent = (frames * 1000 / (now - last)).toFixed(1);
      frames = 0;
      last = now;
    }
  });

  // Only resize when the viewport really changed. A ResizeObserver plus an
  // equality guard prevents repeated setSize() allocations (which show up as a
  // visible canvas jump) when UI popups or scrollbars come and go.
  let lastWidth = viewport.clientWidth;
  let lastHeight = viewport.clientHeight;
  const syncSize = () => {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (width === 0 || height === 0 || (width === lastWidth && height === lastHeight)) return;
    lastWidth = width;
    lastHeight = height;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  };
  new ResizeObserver(syncSize).observe(viewport);
}

async function detectGpu() {
  // Detection is informational: WebGPURenderer falls back to WebGL2 on its
  // own, so a missing adapter should not leave the preview as a blank page.
  if (!navigator.gpu) {
    $('gpu').textContent = '不可用（回退 WebGL2）';
    log('navigator.gpu unavailable; WebGPURenderer will use its WebGL2 fallback');
    return null;
  }
  let adapter = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (error) {
    log(`adapter request failed: ${error.message}`);
  }
  if (!adapter) {
    $('gpu').textContent = '无可用 adapter（回退 WebGL2）';
    log('no WebGPU adapter; WebGPURenderer will use its WebGL2 fallback');
    return null;
  }
  const info = adapter.info ?? {};
  $('gpu').textContent = '可用';
  $('adapter').textContent = [info.vendor, info.architecture, info.device].filter(Boolean).join(' / ') || 'unknown';
  return adapter;
}

function frameScene(object, camera, controls, replay, useReplay) {
  const box = new Box3().setFromObject(object);
  const center = box.getCenter(new Vector3());
  const size = box.getSize(new Vector3());
  const radius = Math.max(size.x, size.y, size.z, 0.01);
  if (useReplay && replay?.camera?.[0]) {
    const keyframe = replay.camera[0];
    camera.position.set(...keyframe.position);
    controls.target.set(...keyframe.target);
    camera.fov = keyframe.fovDegrees;
    camera.near = keyframe.near;
    camera.far = keyframe.far;
    log(`camera: fixed replay "${replay.replayId}" frame 0${replay.notes ? ' (PROVISIONAL)' : ''}`);
  } else {
    camera.position.set(center.x + radius * 0.55, center.y + radius * 0.32, center.z + radius * 0.95);
    controls.target.copy(center);
    camera.fov = 60;
    camera.near = Math.max(0.01, radius / 10000);
    camera.far = radius * 20;
    log(`camera: auto frame, bounds ${size.x.toFixed(1)} x ${size.y.toFixed(1)} x ${size.z.toFixed(1)} m`);
  }
  camera.updateProjectionMatrix();
  controls.update();
  return radius;
}

function resetSceneContent() {
  if (state.current) state.scene.remove(state.current);
  for (const child of [...state.scene.children]) {
    if (child.isLight) state.scene.remove(child);
  }
  state.current = null;
}

/**
 * Doc 9.4: background / diffuse / specular are three separate contract channels.
 * three.js only exposes a single `scene.environment`, so this preview can apply
 * the visible background and an overall IBL, but CANNOT separate diffuse from
 * specular IBL. That separation belongs to the P2 RenderGraph; the gap is
 * declared as the ENVIRONMENT_IBL_RUNTIME_DEFERRED blocker.
 */
function channelsFor(mode) {
  const sceneId = state.combos.scene?.getValue() ?? '';
  const binding = state.environmentIndex?.bindings.find(
    (entry) => entry.inputMode === mode && (entry.sceneId === null || entry.sceneId === sceneId),
  );
  return binding?.channels ?? (mode === 'strict_screen'
    ? { background: true, diffuseIrradiance: false, specularRadiance: false, giMissFallback: false }
    : { background: true, diffuseIrradiance: true, specularRadiance: true, giMissFallback: true });
}

/** A monotonically increasing token makes rapid preset switches race-safe. */
let environmentRequest = 0;
async function applyEnvironment() {
  const request = ++environmentRequest;
  const presetId = state.combos.envPreset.getValue();
  const mode = state.combos.envMode.getValue();
  const asset = state.environmentIndex?.assets.find((entry) => entry.id === presetId);
  if (!asset || asset.status !== 'available' || !asset.uri) {
    log(`environment ${presetId} is unavailable`, true);
    return;
  }
  const channels = channelsFor(mode);
  let texture = state.envTextures.get(presetId);
  if (!texture) {
    log(`loading environment ${presetId}: ${asset.uri}`);
    const loaded = await state.rgbeLoader.loadAsync(`/${asset.uri}`);
    // Keep the previous background while loading: no intermediate null frame.
    if (request !== environmentRequest) return;
    loaded.mapping = EquirectangularReflectionMapping;
    texture = loaded;
    state.envTextures.set(presetId, texture);
  }
  if (request !== environmentRequest) return;
  state.scene.background = channels.background ? texture : null;
  state.scene.environment = channels.diffuseIrradiance || channels.specularRadiance ? texture : null;
  if (state.scene.backgroundRotation) state.scene.backgroundRotation.set(0, 0, 0);
  if ('backgroundIntensity' in state.scene) state.scene.backgroundIntensity = 1;

  $('envRadiance').textContent = `${asset.meanRadiance?.toFixed(3) ?? '—'} / ${asset.maxRadiance?.toFixed(1) ?? '—'}`;
  $('envLicense').textContent = asset.license.spdxExpression;
  $('envChannels').textContent = `background=${channels.background ? 'on' : 'off'} · diffuse=${channels.diffuseIrradiance ? 'on' : 'off'} · specular=${channels.specularRadiance ? 'on' : 'off'} · GI miss=${channels.giMissFallback ? 'env' : 'zero'}。三路分离由合同冻结；预览用 three 内建 IBL，diffuse/specular 未分离（P2）。`;
  log(`environment applied: ${presetId} (${mode})`);
}

function populateEnvironments() {
  const onEnvironmentChange = () => {
    applyEnvironment().catch((error) => log(`environment failed: ${error.message}`, true));
  };
  state.combos.envPreset = createCombobox({
    triggerId: 'envPreset',
    menuId: 'envPresetMenu',
    options: state.environmentIndex.assets.map((asset) => ({
      value: asset.id,
      label: `${asset.id} · ${asset.kind} · ${asset.width ?? '?'}x${asset.height ?? '?'}${asset.status === 'unavailable' ? ' (UNAVAILABLE)' : ''}`,
    })),
    initial: 'studio_small_09_1k',
    onChange: onEnvironmentChange,
  });
  state.combos.envMode = createCombobox({
    triggerId: 'envMode',
    menuId: 'envModeMenu',
    options: [
      { value: 'strict_screen', label: 'strict_screen（GI miss = 0，IBL 关）' },
      { value: 'presentation', label: 'presentation（IBL 全开）' },
    ],
    initial: 'presentation',
    onChange: onEnvironmentChange,
  });
}

async function loadScene(sceneId) {
  const entry = state.index.scenes.find((item) => item.sceneId === sceneId);
  if (!entry) throw new Error(`unknown scene ${sceneId}`);
  const manifest = await json(`/${entry.manifestPath}`);
  const uri = manifest.cooked.uri;
  if (!uri) throw new Error(`${sceneId} has no cooked variant`);

  const readiness = state.verification?.readiness?.[sceneId] ?? manifest.readiness ?? 'unknown';
  const badge = $('readiness');
  badge.innerHTML = `<span class="badge ${readiness}">${readiness}</span>`;
  $('tris').textContent = manifest.cooked.triangleCount ? manifest.cooked.triangleCount.toLocaleString('en-US') : '—';
  $('bytes').textContent = humanBytes(manifest.cooked.transferBytes);
  const primary = manifest.variants.find((variant) => variant.uri === uri);
  $('encoding').textContent = primary?.encoderVersions?.texture ?? '—';
  $('replay').textContent = manifest.replay.uri ? manifest.replay.uri.split('/').pop() : '—';

  log(`loading ${sceneId}: ${uri}`);
  resetSceneContent();
  let lastLogged = 0;
  const gltf = await state.loader.loadAsync(`/${uri}`, (event) => {
    if (event.lengthComputable && event.total > 0 && event.loaded - lastLogged > 16 * 1024 * 1024) {
      lastLogged = event.loaded;
      log(`  ${humanBytes(event.loaded)} / ${humanBytes(event.total)}`);
    }
  });
  state.current = gltf.scene;
  state.scene.add(gltf.scene);

  let replay = null;
  if (manifest.replay.uri) {
    try { replay = await json(`/${manifest.replay.uri}`); } catch (error) { log(`replay read failed: ${error.message}`, true); }
  }
  const radius = frameScene(gltf.scene, state.camera, state.controls, replay, $('useReplay').checked);

  state.scene.add(new HemisphereLight(0xffffff, 0x3a4252, 2.0));
  const sun = new DirectionalLight(0xffffff, 2.2);
  sun.position.set(radius, radius * 1.4, radius * 0.6);
  state.scene.add(sun);

  let meshes = 0;
  gltf.scene.traverse((object) => { if (object.isMesh) meshes += 1; });
  $('overlay').textContent = `${sceneId} · ${meshes} meshes · ${humanBytes(manifest.cooked.transferBytes)} · ${(manifest.cooked.triangleCount ?? 0).toLocaleString('en-US')} tris`;
  log(`loaded ${sceneId}: ${meshes} meshes, ${gltf.parser?.json?.images?.length ?? 0} images`);
}

async function main() {
  try {
    state.index = await json('/scenes/index.json');
    state.environmentIndex = await json('/environments/index.json');
    try { state.verification = await json('/reports/p1/verification.json'); } catch { /* optional */ }
    if (state.verification) {
      $('checks').textContent = `${state.verification.passed}/${state.verification.total} passed`;
      $('blockers').textContent = `${state.verification.blockers?.length ?? 0} 条`;
    }
    state.combos.scene = createCombobox({
      triggerId: 'scene',
      menuId: 'sceneMenu',
      options: state.index.scenes.map((entry) => ({ value: entry.sceneId, label: entry.displayName })),
      initial: state.index.defaultStartupSceneId,
    });
    await detectGpu();
    await initRenderer();
    populateEnvironments();
    await applyEnvironment();
    log('ready');
    $('load').addEventListener('click', async () => {
      $('load').disabled = true;
      try { await loadScene(state.combos.scene.getValue()); }
      catch (error) { log(`load failed: ${error.message}`, true); console.error(error); }
      finally { $('load').disabled = false; }
    });
    await loadScene(state.combos.scene.getValue());
  } catch (error) {
    log(`initialisation failed: ${error.message}`, true);
    console.error(error);
  }
}

await main();
