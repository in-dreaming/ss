import * as THREE from 'three';
import { buildGroundSites } from './ground.mjs';
import { createFlora } from './flora.mjs';
import { loadCairnNormals } from './lighting.mjs';
import { createPassTOD } from './tod.mjs';
import { createPassSSGI } from './ssgi.mjs';
import { loadPassCalibration } from './camera.mjs';
import { buildPassSurface } from './surface.mjs';

const viewport = document.querySelector('#viewport');
const canvas = document.querySelector('#flora-canvas');
const plate = document.querySelector('#plate');
const status = document.querySelector('#status');
const compare = document.querySelector('#compare');
const pause = document.querySelector('#pause');
const parameters = document.querySelector('#parameters');
const query = new URLSearchParams(location.search);
const danceEnabled = document.querySelector('#dance-enable');
const dancePlay = document.querySelector('#dance-play');
const danceSeek = document.querySelector('#dance-seek');
const danceTime = document.querySelector('#dance-time');
const danceLoop = document.querySelector('#dance-loop');
const groundShadow = document.querySelector('#ground-shadow');
const floraEnabled = document.querySelector('#flora-enabled');
const lightControls = document.querySelector('#light-controls');
const lightPresets = [...lightControls.querySelectorAll('button[data-mode]')];
const hour = document.querySelector('#tod-hour');
const clock = document.querySelector('#tod-time');
const giControl = document.querySelector('#ssgi');
const dayCycle = document.querySelector('#day-cycle');
const terrainShadows = document.querySelector('#terrain-shadows');
async function start() {
  await plate.decode();
  const [calibration, albedo, normals] = await Promise.all([
    loadPassCalibration(plate),
    new THREE.TextureLoader().loadAsync(new URL('./backgrounds/mani-pass-albedo.jpg', import.meta.url).href),
    loadCairnNormals(),
  ]);
  if (albedo.image.width !== plate.naturalWidth || albedo.image.height !== plate.naturalHeight) {
    throw new Error('去光照底图与垭口相机分辨率不同');
  }
  albedo.colorSpace = THREE.SRGBColorSpace;
  const { camera, depthZ, model } = calibration;
  const surface = buildPassSurface(calibration, depthZ, model.depth.width, model.depth.height);
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  const landscape = new THREE.Texture(plate);
  landscape.colorSpace = THREE.SRGBColorSpace;
  landscape.needsUpdate = true;
  scene.background = landscape;
  const sites = buildGroundSites(calibration, surface, albedo.image);
  if (!sites.length) throw new Error('在垭口地面找不到可种植位置');
  const flora = createFlora(sites);
  scene.add(flora.group);
  // The compositional choice is the centre of the gravel clearing in the plate.
  const anchor = calibration.groundAt(.475, .85);
  const lighting = await createPassTOD({ renderer, scene, calibration, surface, anchor, albedoTexture: albedo, originalTexture: landscape, normals });
  const gi = createPassSSGI(renderer, { surface: surface.geometry, albedo });
  let dancer, loadingDancer;
  let danceSeconds = 0;
  let playing = false;
  let stopped = false;
  danceEnabled.checked = query.get('view') !== 'flora';
  danceLoop.checked = !query.has('qa');
  const state = { time: 0, density: 0, flowers: 0, wind: 0 };
  let paused = query.get('still') === '1' || matchMedia('(prefers-reduced-motion: reduce)').matches;
  let plateOnly = false;
  let wasLost = false;
  let previousTime;
  let frame = 0;
  let drawn = false;
  let daylightPlaying = false;
  let daylightPaused = false;
  const daylightDuration = 30; // real seconds for the full solar arc

  function render() {
    if (plateOnly) renderer.render(scene, camera);
    else gi.render(scene, camera);
  }
  function showLightState() {
    const { mode, hour: solarHour } = lighting.state;
    for (const b of lightPresets) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
    hour.value = String(solarHour);
    const minutes = Math.round(solarHour * 60) % 1440;
    clock.value = [Math.floor(minutes / 60), minutes % 60].map(v => String(v).padStart(2, '0')).join(':');
  }
  function setDaylightPlayback(play, paused = false) {
    daylightPlaying = play;
    daylightPaused = paused;
    dayCycle.setAttribute('aria-pressed', String(play));
    dayCycle.textContent = play ? '暂停日照' : paused ? '继续日照' : '播放日出至日落';
    previousTime = undefined;
  }
  function startDaylight() {
    if (!daylightPaused) lighting.setHour(lighting.state.sunriseHour);
    setDaylightPlayback(true);
    showLightState();
    schedule();
  }
  dayCycle.addEventListener('click', () => {
    if (daylightPlaying) setDaylightPlayback(false, true);
    else startDaylight();
  });
  terrainShadows.checked = query.get('terrain') !== '0';
  lighting.setTerrainShadows(terrainShadows.checked);
  terrainShadows.addEventListener('change', () => {
    lighting.setTerrainShadows(terrainShadows.checked);
    schedule();
  });
  for (const button of lightPresets) button.addEventListener('click', () => {
    setDaylightPlayback(false);
    lighting.setMode(button.dataset.mode);
    showLightState();
    schedule();
  });
  hour.addEventListener('input', () => {
    setDaylightPlayback(false);
    lighting.setHour(hour.valueAsNumber);
    showLightState();
    schedule();
  });
  giControl.addEventListener('change', () => {
    gi.enabled = giControl.checked;
    schedule();
  });
  const selected = query.get('light');
  if (lightPresets.some(button => button.dataset.mode === selected)) lighting.setMode(selected);
  if (query.has('hour') && Number.isFinite(Number(query.get('hour')))) {
    lighting.setHour(THREE.MathUtils.clamp(Number(query.get('hour')), 0, 24));
  }
  giControl.disabled = !gi.available;
  if (!gi.available) giControl.parentElement.title = '此设备的 WebGL 不支持浮点颜色缓冲';
  gi.enabled = giControl.checked = gi.available && query.get('gi') === '1';
  showLightState();
  function showTime() {
    if (!dancer) return;
    danceSeek.value = String(Math.round(danceSeconds / dancer.frameTime));
    danceTime.value = danceSeconds.toFixed(2) + ' / ' + dancer.duration.toFixed(2) + ' s';
  }
  function setPose(seconds) {
    danceSeconds = THREE.MathUtils.clamp(seconds, 0, dancer.duration);
    dancer.apply(danceSeconds);
    showTime();
  }
  function play(on) {
    if (!dancer) return;
    if (on && danceSeconds >= dancer.duration) setPose(0);
    playing = Boolean(on);
    dancePlay.textContent = playing ? '暂停舞蹈' : '播放舞蹈';
    previousTime = undefined;
    schedule();
  }
  function seek(seconds) {
    play(false);
    setPose(seconds);
    schedule();
  }
  function showLayers() {
    flora.group.visible = floraEnabled.checked && !plateOnly;
    const showDancer = danceEnabled.checked && !plateOnly;
    if (dancer) dancer.group.visible = showDancer;
    lighting.setVisible(groundShadow.checked);
    lighting.setOriginal(plateOnly);
    lightControls.disabled = groundShadow.disabled = plateOnly;
    terrainShadows.disabled = plateOnly || !groundShadow.checked;
    dancePlay.disabled = danceSeek.disabled = !dancer || !showDancer;
  }
  async function bringDancer() {
    if (dancer) return;
    if (loadingDancer) return loadingDancer;
    status.textContent = '正在加载 Aera、舞蹈和 NeDO 衣裙…';
    status.hidden = false;
    loadingDancer = (async () => {
      const { loadDancer } = await import('./dancer.mjs');
      const loaded = await loadDancer();
      if (stopped) { loaded.dispose(); return; }
      dancer = loaded;
      dancer.group.rotation.y = .24;
      // Centre the entire recorded travelling step on the clearing.
      const pathCentre = new THREE.Vector3(.939, 0, .232).applyQuaternion(dancer.group.quaternion);
      dancer.group.position.copy(anchor).sub(pathCentre);
      scene.add(dancer.group);
      const requested = query.has('frame') ? (Number(query.get('frame')) - 1) * dancer.frameTime : Number(query.get('t'));
      setPose(Number.isFinite(requested) ? requested : 0);
      danceSeek.max = String(dancer.frameCount - 1);
      if (query.has('qa')) {
        window.meadowDance = {
          THREE, scene, renderer, camera, calibration, surface, flora, dancer, lighting, gi, seek, play, render,
          renderAt(seconds) {
            setPose(seconds);
            flora.update({ ...state, time: danceSeconds });
            render();
          },
          get time() { return danceSeconds; }, get playing() { return playing; },
          get loop() { return danceLoop.checked; }, set loop(value) { danceLoop.checked = value; },
        };
      }
      play(danceEnabled.checked && query.get('still') !== '1' && !query.has('qa') && !query.has('frame') && !query.has('t') && !matchMedia('(prefers-reduced-motion: reduce)').matches);
      showLayers();
      status.hidden = true;
      document.documentElement.dataset.dancer = 'ready';
      schedule();
    })();
    try { await loadingDancer; }
    catch (error) {
      console.error(error);
      status.textContent = '舞者加载失败。' + error.message;
      status.hidden = false;
      document.documentElement.dataset.dancer = 'error';
      danceEnabled.checked = false;
    } finally { loadingDancer = undefined; }
  }

  function schedule() {
    if (!frame && !document.hidden && !wasLost) frame = requestAnimationFrame(draw);
  }
  function draw(now) {
    frame = 0;
    const windActive = !paused && flora.group.visible && state.wind > 0 && (state.density > 0 || state.flowers > 0);
    const danceActive = dancer && playing && danceEnabled.checked && !plateOnly;
    const daylightActive = daylightPlaying && !plateOnly;
    const dt = previousTime === undefined ? 0 : (now - previousTime) / 1000;
    if (daylightActive && dt > 0) {
      const { hour: current, sunriseHour, sunsetHour } = lighting.state;
      const next = Math.min(sunsetHour, current + dt * (sunsetHour - sunriseHour) / daylightDuration);
      lighting.setHour(next);
      showLightState();
      if (next >= sunsetHour) setDaylightPlayback(false);
    }
    const animate = windActive || danceActive || (daylightPlaying && !plateOnly);
    if (windActive) state.time += Math.min(dt, .1);
    if (danceActive && dt > 0) {
      const next = danceSeconds + dt;
      if (next < dancer.duration) setPose(next);
      else if (danceLoop.checked) setPose(next % dancer.duration);
      else { setPose(dancer.duration); play(false); }
    }
    previousTime = animate ? now : undefined;
    flora.update(state);
    render();
    if (!drawn) {
      drawn = true;
      if (!loadingDancer && document.documentElement.dataset.dancer !== 'error') status.hidden = true;
      parameters.disabled = compare.disabled = pause.disabled = false;
      document.documentElement.dataset.ready = 'true';
      document.documentElement.dataset.sites = String(sites.length);
    }
    if (animate) schedule();
  }
  function resize() {
    const { width, height } = viewport.getBoundingClientRect();
    renderer.setDrawingBufferSize(Math.max(1, Math.round(width)), Math.max(1, Math.round(height)), Math.min(devicePixelRatio, 2));
    schedule();
  }
  function showState() {
    compare.setAttribute('aria-pressed', String(plateOnly));
    pause.setAttribute('aria-pressed', String(paused));
    pause.textContent = paused ? '恢复风场' : '暂停风场';
  }
  for (const slider of parameters.querySelectorAll('input[type="range"]')) {
    const output = document.getElementById(slider.id + '-value');
    const read = () => {
      state[slider.id] = slider.valueAsNumber / 100;
      output.value = slider.value + '%';
      schedule();
    };
    read();
    slider.addEventListener('input', read);
  }
  compare.addEventListener('click', () => {
    plateOnly = !plateOnly;
    previousTime = undefined;
    showState();
    showLayers();
    schedule();
  });
  dancePlay.addEventListener('click', () => play(!playing));
  for (const control of [groundShadow, floraEnabled]) {
    control.addEventListener('change', () => { showLayers(); schedule(); });
  }
  danceSeek.addEventListener('input', () => seek(danceSeek.valueAsNumber * dancer.frameTime));
  danceEnabled.addEventListener('change', async () => {
    previousTime = undefined;
    if (danceEnabled.checked) await bringDancer();
    showLayers();
    schedule();
  });
  pause.addEventListener('click', () => {
    paused = !paused;
    previousTime = undefined;
    showState();
    schedule();
  });
  document.addEventListener('visibilitychange', () => {
    previousTime = undefined;
    if (document.hidden) {
      cancelAnimationFrame(frame);
      frame = 0;
    } else schedule();
  });
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    wasLost = true;
    cancelAnimationFrame(frame);
    frame = 0;
    status.textContent = '显卡上下文已中断，正在恢复花草渲染…';
    status.hidden = false;
  });
  canvas.addEventListener('webglcontextrestored', () => {
    wasLost = false;
    previousTime = undefined;
    status.hidden = true;
    resize();
  });
  const observer = new ResizeObserver(resize);
  observer.observe(viewport);
  window.addEventListener('pagehide', event => {
    if (event.persisted) return;
    stopped = true;
    observer.disconnect();
    cancelAnimationFrame(frame);
    flora.dispose();
    dancer?.dispose();
    gi.dispose();
    lighting.dispose();
    surface.dispose();
    albedo.dispose();
    landscape.dispose();
    renderer.dispose();
  });
  showState();
  showLayers();
  resize();
  if (query.get('cycle') === '1') startDaylight();
  if (danceEnabled.checked) void bringDancer();
}

start().catch(error => {
  console.error(error);
  status.textContent = '花草渲染未能启动。' + error.message;
  status.hidden = false;
});
