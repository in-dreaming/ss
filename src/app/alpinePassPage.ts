import { createAlpinePass } from '../runtime/alpinePass.js';
import { alpineCloudCell, alpineLightningPulse } from '../render/features/alpineWeatherFeature.js';
import { createAlpineThunder } from './alpineThunder.js';
import { deepSnowCycle } from '../scene/alpineSnowHistory.js';
import type { PassCostume, PonytailMode } from '../scene/passAssets.js';
import './alpinePass.css';

const stages = ['晴天', '云影', '谷雾', '降雨', '雷电'];
const danceDuration = 24.799752;
const limit = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

interface WeatherFrame {
  weather: number;
  snow: boolean;
  seconds: number;
  flash: number;
  hour: number;
  danceSeconds: number;
  hairMode: PonytailMode;
  cloudSea: number;
  cloudSeaHeight: number;
  diagnostic?: 0 | 1 | 2 | 3 | 4 | 5 | 6;
}

function clock(hour: number) {
  const total = Math.round(hour * 60) % 1440;
  return [Math.floor(total / 60), total % 60].map(v => String(v).padStart(2, '0')).join(':');
}

export async function openAlpinePass(root: HTMLElement) {
  const query = new URLSearchParams(location.search);
  const dancerHead = query.get('dancerHead') === 'eve' ? 'eve' : 'aera';
  const requestedCostume = query.get('costume');
  const costume: PassCostume = requestedCostume === 'feitian' || requestedCostume === 'diaochan-dw8'
    ? requestedCostume : dancerHead === 'eve' ? 'diaochan-dw8' : 'feitian';
  const requestedShot = query.get('shot');
  const shot = requestedShot === 'portrait' || requestedShot === 'hair' ? requestedShot : 'wide';
  const snowDemoTiming = query.get('snowCycle') === 'thin' ? { switchToRain: 45, end: 80, speed: 1 } : deepSnowCycle;
  document.title = '雪山垭口 · 天气与光照';
  root.innerHTML = `
    <main class="ap-page">
      <header class="ap-header">
        <a href="/preview/index.html" aria-label="返回 ss 场景">ss</a><span></span><h1>雪山垭口</h1>
        <a class="ap-reference" href="/scenes/meadow_dance/index.html">原机位对照 ↗</a>
      </header>
      <div class="ap-layout">
        <section class="ap-stage" aria-label="垭口实时渲染">
          <div class="ap-viewport"><canvas id="ap-canvas" width="960" height="540" aria-label="雪峰、山谷与垭口上的飞天舞者"></canvas>
            <div role="status" id="ap-status">正在加载标定地形、舞者和天气管线…</div></div>
          <fieldset class="ap-transport" id="ap-dance-controls" disabled>
            <legend class="ap-hidden">舞蹈播放</legend>
            <div><strong>${dancerHead === 'eve' ? 'EVE × Aera' : 'Aera'}</strong><span>《飞天》 · ${costume === 'diaochan-dw8' ? '貂蝉绣裙' : '原飞天裙'}${shot === 'portrait' ? ' · 同光心近景' : shot === 'hair' ? ' · 马尾中景' : ''}</span></div>
            <button id="ap-costume" type="button">${costume === 'diaochan-dw8' ? '同帧看原飞天裙' : '同帧试穿貂蝉绣裙'}</button>
            ${query.has('dancerHead') || shot === 'portrait' ? `<button id="ap-compare-head" type="button">同帧看 ${dancerHead === 'eve' ? 'Aera' : 'EVE'}</button>` : ''}
            ${dancerHead === 'eve' ? `<button id="ap-hair" type="button" aria-pressed="false">马尾动力学</button>
              <button id="ap-hair-shot" type="button">${shot === 'hair' ? '看面部近景' : '看马尾中景'}</button>` : ''}
            <button id="ap-dance" type="button" aria-pressed="false">播放舞蹈</button>
            <input aria-label="舞蹈时间" id="ap-pose" type="range" min="0" max="744" step="1">
            <output id="ap-pose-time" for="ap-pose"></output>
          </fieldset>
        </section>
        <aside class="ap-panel">
          <h2>天气与光照</h2>
          <fieldset id="ap-controls" disabled>
            <legend class="ap-hidden">垭口天气</legend>
            <div class="ap-label"><label for="ap-weather">天气演变</label><output id="ap-current" for="ap-weather"></output></div>
            <input id="ap-weather" type="range" min="0" max="4" step=".01" value="0">
            <div class="ap-stages">${stages.map((s,i)=>`<button type="button" data-weather="${i}">${s}</button>`).join('')}</div>
            <button id="ap-sequence" type="button" class="ap-wide" aria-pressed="false">播放天气演变</button>
            <div class="ap-split"><label for="ap-snow">降雪</label><input type="checkbox" id="ap-snow"></div>
            <div class="ap-label"><label for="ap-snow-load">水平面等效雪厚</label><output id="ap-snow-load">0.0 mm</output></div>
            <button type="button" id="ap-snow-demo" class="ap-wide" title="降雪 ${snowDemoTiming.switchToRain} 秒后自动转雨。可拖动天气时间回看。">播放雪转雨演示</button>
            <button type="button" id="ap-strike" class="ap-wide">触发一次闪电</button>
            <div class="ap-split"><label for="ap-thunder">雷声</label><input type="checkbox" id="ap-thunder"></div>
            <div class="ap-section">
              <div class="ap-label"><label for="ap-sea">山谷云海</label><output for="ap-sea" id="ap-sea-value"></output></div>
              <input id="ap-sea" type="range" min="0" max="1" step=".01">
              <div class="ap-label"><label for="ap-sea-height">云海基准高度（相对垭口）</label><output for="ap-sea-height" id="ap-sea-height-value"></output></div>
              <input id="ap-sea-height" type="range" min="-2.5" max="1.25" step=".05" title="相对于垭口标定支撑面的高度">
              <div class="ap-label"><label for="ap-hour">太阳时</label><output for="ap-hour" id="ap-clock"></output></div>
              <input id="ap-hour" type="range" min="0" max="24" step=".05">
              <div class="ap-label"><label for="ap-time">天气时间</label><output for="ap-time" id="ap-time-value"></output></div>
              <input id="ap-time" type="range" min="0" max="180" step=".1">
              <button type="button" id="ap-motion" class="ap-wide" aria-pressed="true">暂停云雨</button>
            </div>
          </fieldset>
        </aside>
      </div>
    </main>`;

  function element<T extends HTMLElement>(id: string) { return root.querySelector<T>('#ap-' + id)!; }
  const canvas = element<HTMLCanvasElement>('canvas');
  const status = element('status');
  const weather = element<HTMLInputElement>('weather');
  const snow = element<HTMLInputElement>('snow');
  const hour = element<HTMLInputElement>('hour');
  const time = element<HTMLInputElement>('time');
  const pose = element<HTMLInputElement>('pose');
  const motion = element<HTMLButtonElement>('motion');
  const dance = element<HTMLButtonElement>('dance');
  const sequence = element<HTMLButtonElement>('sequence');
  const presets = [...root.querySelectorAll<HTMLButtonElement>('[data-weather]')];
  const sea = element<HTMLInputElement>('sea'), seaHeight = element<HTMLInputElement>('sea-height');
  function initial(name: string, fallback: number, low: number, high: number) {
    const v = Number(query.get(name));
    return query.has(name) && Number.isFinite(v) ? limit(v, low, high) : fallback;
  }
  const state: WeatherFrame = {
    weather: initial('weather', 0, 0, 4), snow: query.get('snow') === '1',
    hour: initial('hour', 8.1667, 0, 24), seconds: initial('time', 0, 0, Math.max(180,snowDemoTiming.end)), flash: 0,
    cloudSea: initial('cloudSea', 0, 0, 1), cloudSeaHeight: initial('cloudSeaHeight', .7, -2.5, 1.25),
    danceSeconds: (initial('frame', shot === 'portrait' ? 493 : 422, 1, 745) - 1) * danceDuration / 744,
    hairMode: dancerHead === 'eve' && query.get('hair') !== 'rigid' ? 'tinyNeDO' : 'rigid',
  };
  const still = query.get('still') === '1' || query.has('qa') || matchMedia('(prefers-reduced-motion: reduce)').matches;
  function changeView(key: 'dancerHead' | 'shot' | 'costume', value: string) {
    const url = new URL(location.href);
    const params = url.searchParams;
    params.set('costume', costume);
    params.set(key, value);
    if (dancerHead === 'eve') params.set('hair', state.hairMode);
    params.set('still', '1');
    params.set('frame', String(1 + state.danceSeconds * 744 / danceDuration));
    params.set('hour', String(state.hour));
    params.set('time', String(state.seconds));
    params.set('weather', String(state.weather));
    params.set('snow', state.snow ? '1' : '0');
    params.set('cloudSea', String(state.cloudSea));
    params.set('cloudSeaHeight', String(state.cloudSeaHeight));
    location.assign(url.href);
  }
  root.querySelector('#ap-compare-head')?.addEventListener('click', () => changeView('dancerHead', dancerHead === 'eve' ? 'aera' : 'eve'));
  element('costume').addEventListener('click', () => changeView('costume', costume === 'diaochan-dw8' ? 'feitian' : 'diaochan-dw8'));
  root.querySelector('#ap-hair-shot')?.addEventListener('click', () => changeView('shot', shot === 'hair' ? 'portrait' : 'hair'));
  let moving = !still, dancing = !still && shot !== 'portrait', evolving = false;
  let previous: number | undefined, strikeAt = -Infinity, strikeQueued = false;
  let scheduled = 0, stopped = false, pending = false;
  let current: Promise<void> = Promise.resolve();
  const show = () => {
    if (dancerHead === 'eve') element('hair').setAttribute('aria-pressed', String(state.hairMode === 'tinyNeDO'));
    weather.value = String(state.weather);
    snow.checked = state.snow;
    hour.value = String(state.hour);
    time.max = String(Math.max(snowDemoTiming.end, Math.ceil(state.seconds / 60) * 60));
    time.value = String(state.seconds);
    sea.value = String(state.cloudSea);
    seaHeight.value = String(state.cloudSeaHeight);
    seaHeight.disabled = state.cloudSea === 0;
    element('sea-value').textContent = state.cloudSea > 0 ? Math.round(state.cloudSea * 100) + '%' : '关闭';
    element('sea-height-value').textContent = state.cloudSeaHeight.toFixed(2) + ' m';
    pose.value = String(Math.round(state.danceSeconds / danceDuration * 744));
    element('clock').textContent = clock(state.hour);
    element('time-value').textContent = state.seconds.toFixed(1) + ' s';
    element('pose-time').textContent = state.danceSeconds.toFixed(2) + ' s';
    const lo = Math.floor(state.weather), hi = Math.ceil(state.weather);
    element('current').textContent = lo === hi ? stages[lo]! : stages[lo] + ' → ' + stages[hi];
    for (const button of presets) button.setAttribute('aria-pressed', String(Number(button.dataset.weather) === state.weather));
    for (const [button, active, off, on] of [
      [motion, moving, '继续云雨', '暂停云雨'],
      [dance, dancing, '播放舞蹈', '暂停舞蹈'],
      [sequence, evolving, '播放天气演变', '暂停演变'],
    ] as const) {
      button.setAttribute('aria-pressed', String(active));
      button.textContent = active ? on : off;
    }
  };
  show();
  const fail = (error: unknown) => {
    stopped = true;
    status.hidden = false;
    status.textContent = 'WebGPU 场景未能绘制。' + (error instanceof Error ? error.message : String(error));
    document.documentElement.dataset.alpine = 'error';
    element<HTMLFieldSetElement>('controls').disabled = element<HTMLFieldSetElement>('dance-controls').disabled = true;
    console.error(error);
  };
  try {
    if (!navigator.gpu) throw new Error('请使用支持 WebGPU 的浏览器，在本机地址或 HTTPS 下打开。');
    const resize = () => {
      const width = limit(Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 1.5) / 16) * 16, 320, 1152);
      if (canvas.width !== width || canvas.height !== width / 16 * 9) {
        canvas.width = width;
        canvas.height = width / 16 * 9;
      }
    };
    resize();
    const engine = await createAlpinePass(canvas, {dancerHead, shot, costume});
    const history = engine.snowHistory;
    const snowDepth = element<HTMLOutputElement>('snow-load');
    const snowDemo = element<HTMLButtonElement>('snow-demo');
    let demoActive = false;
    function sampleWeather() {
      const ground = history.at(state.seconds);
      state.weather = ground.weather;
      state.snow = ground.snow;
      snowDepth.value = ground.loadMm.toFixed(1) + ' mm';
    }
    function setSnowDemo(time: number) {
      evolving = false;
      demoActive = true;
      state.seconds = time;
      // Use the same clouds and valley atmosphere on both sides of the change.
      history.reset(0, 2, true);
      history.setAt(snowDemoTiming.switchToRain, 3, false);
      sampleWeather();
      snowDemo.textContent = '重播雪转雨演示';
    }
    if (['1','thin'].includes(query.get('snowCycle') ?? '')) setSnowDemo(Math.min(state.seconds, snowDemoTiming.end));
    else history.reset(0, state.weather, state.snow);
    const thunder = createAlpineThunder();
    const thunderControl = element<HTMLInputElement>('thunder');
    let testing = false;
    const schedule = () => {
      pending = true;
      if (!stopped && !testing && !scheduled && !document.hidden) scheduled = requestAnimationFrame(step);
    };
    async function step(now: number) {
      // Retain a single in-flight native graph submission while input events keep arriving.
      pending = false;
      try {
        const dt = previous === undefined ? 0 : Math.min(.25, (now - previous) / 1000);
        previous = now;
        const oldSeconds = state.seconds;
        if (moving) {
          state.seconds += dt * (demoActive ? snowDemoTiming.speed : 1);
          if (demoActive && state.seconds >= snowDemoTiming.end) {
            state.seconds = snowDemoTiming.end; moving = false;
          }
        }
        sampleWeather();
        if (dancing) state.danceSeconds = (state.danceSeconds + dt) % danceDuration;
        if (evolving) {
          state.weather = Math.min(4, state.weather + dt / 9);
          history.setAt(state.seconds, state.weather, state.snow);
          if (state.weather >= 4) evolving = false;
        }
        const cycle = (state.seconds + 3) % 11;
        const automaticStrike = state.weather > 3 && Math.floor((oldSeconds+3)/11) < Math.floor((state.seconds+3)/11);
        if (thunderControl.checked && (strikeQueued || automaticStrike)) thunder.strike(strikeQueued ? 1 : state.weather-3);
        if (strikeQueued) { strikeAt = now / 1000; strikeQueued = false; }
        const manual = now / 1000 - strikeAt;
        state.flash = Math.max(limit(state.weather - 3, 0, 1) * alpineLightningPulse(cycle), alpineLightningPulse(manual));
        show();
        current = Promise.resolve(engine.render({ ...state }));
        await current;
        scheduled = 0;
        if (moving || dancing || evolving || manual < .9 || pending) schedule();
        else previous = undefined;
      } catch (err) { fail(err); }
    }
    sampleWeather();
    show();
    await engine.render({ ...state });
    status.hidden = true;
    document.documentElement.dataset.alpine = 'ready';
    element<HTMLFieldSetElement>('controls').disabled = element<HTMLFieldSetElement>('dance-controls').disabled = false;
    const refresh = () => { show(); schedule(); };
    if (dancerHead === 'eve') element('hair').onclick = () => {
      state.hairMode = state.hairMode === 'rigid' ? 'tinyNeDO' : 'rigid';
      const url = new URL(location.href);
      url.searchParams.set('hair', state.hairMode);
      window.history.replaceState(window.history.state, '', url);
      refresh();
    };
    function editWeather(progress: number, fallingSnow: boolean) {
      evolving = demoActive = false;
      history.setAt(state.seconds, progress, fallingSnow, true);
      sampleWeather();
      refresh();
    }
    weather.oninput = () => editWeather(weather.valueAsNumber, state.snow);
    for (const button of presets) button.onclick = () => {
      editWeather(Number(button.dataset.weather), state.snow);
    };
    snow.onchange = () => editWeather(state.weather, snow.checked);
    snowDemo.onclick = () => { setSnowDemo(0); moving = true; previous = undefined; refresh(); };
    sea.oninput = () => { state.cloudSea = sea.valueAsNumber; refresh(); };
    seaHeight.oninput = () => { state.cloudSeaHeight = seaHeight.valueAsNumber; refresh(); };
    hour.oninput = () => { state.hour = hour.valueAsNumber; refresh(); };
    time.oninput = () => {
      state.seconds = time.valueAsNumber;
      if (demoActive && state.seconds >= snowDemoTiming.end) moving = false;
      previous = undefined;
      sampleWeather(); refresh();
    };
    pose.oninput = () => { dancing = false; state.danceSeconds = pose.valueAsNumber / 744 * danceDuration; refresh(); };
    motion.onclick = () => {
      if (!moving && demoActive && state.seconds >= snowDemoTiming.end) setSnowDemo(0);
      moving = !moving; previous = undefined; refresh();
    };
    dance.onclick = () => { dancing = !dancing; refresh(); };
    sequence.onclick = () => {
      if (!evolving && state.weather >= 4) state.weather = 0;
      evolving = !evolving;
      if (evolving) {
        moving = true;
        demoActive = false;
        history.setAt(state.seconds, state.weather, state.snow, true);
      }
      refresh();
    };
    element('strike').onclick = () => { strikeQueued = true; refresh(); };
    thunderControl.onchange = async () => {
      try { await thunder.enable(thunderControl.checked); }
      catch { thunderControl.checked = false; thunderControl.title = '此设备无法输出雷声'; }
    };
    const observer = new ResizeObserver(() => { resize(); schedule(); });
    observer.observe(canvas);
    document.addEventListener('visibilitychange', () => {
      previous = undefined;
      if (!document.hidden) schedule();
    });
    window.addEventListener('pagehide', e => {
      if (!e.persisted) {
        stopped = true;
        cancelAnimationFrame(scheduled);
        observer.disconnect();
        thunder.dispose();
        void current.catch(() => {}).then(() => engine.dispose());
      }
    }, { once: true });
    async function draw(frame: Partial<WeatherFrame>) {
      testing = true;
      cancelAnimationFrame(scheduled);
      await current;
      scheduled = 0;
      if (frame.seconds !== undefined) { state.seconds = frame.seconds; sampleWeather(); }
      Object.assign(state, frame);
      history.setAt(state.seconds, state.weather, state.snow);
      sampleWeather();
      show();
      try { await engine.render({ ...state }); }
      finally { testing = false; }
    }
    if (query.has('qa')) Object.assign(window, { alpineWeatherDemo: {
      snowDemoTiming,
      get state() { return { ...state }; },
      get diagnostics() { return engine.diagnostics; },
      cloudCell: alpineCloudCell,
      readHDR: (signal?: Parameters<typeof engine.captureLinearHDR>[0]) => engine.captureLinearHDR(signal),
      readSceneDepth: () => engine.captureSceneDepth(),
      async resetGround() {
        testing = true;
        cancelAnimationFrame(scheduled);
        await current;
        scheduled = 0;
        history.reset(state.seconds, state.weather, state.snow);
        sampleWeather();
        try { await engine.render({ ...state }); }
        finally { testing = false; }
      },
      draw,
      setHairMode: (mode: PonytailMode) => draw({ hairMode: mode }),
    } });
    if (moving || dancing) schedule();
  } catch (err) { fail(err); }
}
