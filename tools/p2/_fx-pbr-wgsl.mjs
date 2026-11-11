/**
 * shader-fix: force WGSL codegen for the new glTF PBR GBuffer options.
 * The live runtime does not (yet) pass normalMap/metallicRoughnessMap/etc, so
 * we dynamically import the SAME Vite-served ThreeBundle.ts module + three/webgpu
 * and render one throwaway MRT frame with a full-options GBuffer material.
 * Any WGSL compile/validation error surfaces as a console/page error here.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 320, height: 240 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) errors.push('console: ' + m.text()); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });

  const result = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const threeUrl = names.find((n) => /three_webgpu/i.test(n));
    const tslUrl = names.find((n) => /three_tsl/i.test(n));
    if (!threeUrl || !tslUrl) return { skipped: true, reason: 'could not find three_webgpu/three_tsl dep urls', names: names.slice(0, 20) };
    const THREE = await import(threeUrl);
    const mod = await import('/src/render/three/ThreeBundle.ts');
    const { WebGPURenderer, Scene, PerspectiveCamera, Mesh, PlaneGeometry,
      RenderTarget, DataTexture, RGBAFormat, UnsignedByteType } = THREE;

    const makeTex = (rgba) => {
      const t = new DataTexture(new Uint8Array(rgba), 2, 2, RGBAFormat, UnsignedByteType);
      t.needsUpdate = true;
      return t;
    };
    const normalTex = makeTex([128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255]);
    const mrTex = makeTex([255, 128, 200, 255, 255, 128, 200, 255, 255, 128, 200, 255, 255, 128, 200, 255]);
    const emTex = makeTex([10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255]);
    const mapTex = makeTex([200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255]);

    const cases = [];
    const build = (opts) => {
      const mat = mod.createGBufferMaterial(opts);
      const r = new WebGPURenderer({ antialias: false });
      r.setSize(64, 64);
      return { mat, r };
    };
    const variants = [
      { label: 'default', opts: {} },
      { label: 'baseColorFactor', opts: { map: mapTex, baseColorFactor: [1, 0.4, 0.4, 1] } },
      { label: 'metallicRoughnessMap', opts: { metallicRoughnessMap: mrTex } },
      { label: 'emissiveMap', opts: { emissiveMap: emTex, emissive: new THREE.Color(1, 1, 1) } },
      { label: 'normalMap', opts: { normalMap: normalTex } },
      { label: 'all+side', opts: { map: mapTex, baseColorFactor: new THREE.Vector4(1, 1, 1, 1),
        normalMap: normalTex, metallicRoughnessMap: mrTex, emissiveMap: emTex, side: 2 } },
    ];
    for (const v of variants) {
      try {
        const { mat, r } = build(v.opts);
        await r.init();
        const scene = new Scene();
        const cam = new PerspectiveCamera(60, 1, 0.1, 10);
        cam.position.z = 2;
        const mesh = new Mesh(new PlaneGeometry(1.5, 1.5), mat);
        scene.add(mesh);
        const rt = new RenderTarget(64, 64, { count: 4 });
        r.setRenderTarget(rt);
        await r.renderAsync(scene, cam);
        r.setRenderTarget(null);
        cases.push({ label: v.label, ok: true, hasMotionUniform: !!mat.userData?.motionUniform,
          side: mat.side, hasMrt: !!mat.mrtNode });
        r.dispose();
        rt.dispose();
      } catch (e) {
        cases.push({ label: v.label, ok: false, error: String(e && (e.stack || e.message)) });
      }
    }
    // transparent material variants
    for (const [label, opts] of [['trans-default', {}],
      ['trans-full', { map: mapTex, baseColorFactor: [1, 0.5, 0.5, 1], emissiveMap: emTex, side: 2 }]]) {
      try {
        const mat = mod.createTransparentMaterial(opts);
        cases.push({ label, ok: true, side: mat.side, transparent: mat.transparent });
      } catch (e) {
        cases.push({ label, ok: false, error: String(e && (e.stack || e.message)) });
      }
    }
    return { skipped: false, cases };
  });
  out.result = result;
  out.errors = errors;
} catch (e) {
  out.fatal = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
