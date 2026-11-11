/** Control: is the standalone MRT renderer harness itself producing the WGSL errors? */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { cases: [] };
try {
  const page = await browser.newPage({ viewport: { width: 320, height: 240 }, deviceScaleFactor: 1 });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  const variants = ['default', 'normalMap', 'metallicRoughnessMap', 'emissiveMap', 'baseColorFactor', 'all'];
  for (const label of variants) {
    const errs = [];
    const onConsole = (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) errs.push(m.text()); };
    page.on('console', onConsole);
    const r = await page.evaluate(async (label) => {
      const names = performance.getEntriesByType('resource').map((e) => e.name);
      const THREE = await import(names.find((n) => /three_webgpu/i.test(n)));
      const mod = await import('/src/render/three/ThreeBundle.ts');
      const makeTex = (rgba) => {
        const t = new THREE.DataTexture(new Uint8Array(rgba), 2, 2, THREE.RGBAFormat, THREE.UnsignedByteType);
        t.needsUpdate = true; return t;
      };
      const normalTex = makeTex(Array(16).fill(0).map((_, i) => (i % 4 === 2 ? 255 : 128)));
      const mrTex = makeTex([255, 128, 200, 255, 255, 128, 200, 255, 255, 128, 200, 255, 255, 128, 200, 255]);
      const emTex = makeTex([10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255]);
      const mapTex = makeTex([200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255]);
      const opts = label === 'default' ? {}
        : label === 'normalMap' ? { normalMap: normalTex }
          : label === 'metallicRoughnessMap' ? { metallicRoughnessMap: mrTex }
            : label === 'emissiveMap' ? { emissiveMap: emTex }
              : label === 'baseColorFactor' ? { map: mapTex, baseColorFactor: [1, 0.4, 0.4, 1] }
                : { map: mapTex, baseColorFactor: [1, 1, 1, 1], normalMap: normalTex,
                  metallicRoughnessMap: mrTex, emissiveMap: emTex, side: 2 };
      const mat = mod.createGBufferMaterial(opts);
      const renderer = new THREE.WebGPURenderer({ antialias: false });
      renderer.setSize(64, 64);
      await renderer.init();
      const scene = new THREE.Scene();
      const cam = new THREE.PerspectiveCamera(60, 1, 0.1, 10);
      cam.position.z = 2;
      scene.add(new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), mat));
      const rt = new THREE.RenderTarget(64, 64, { count: 4 });
      renderer.setRenderTarget(rt);
      await renderer.renderAsync(scene, cam);
      renderer.setRenderTarget(null);
      const side = mat.side;
      renderer.dispose();
      rt.dispose();
      return { side };
    }, label);
    page.off('console', onConsole);
    await page.waitForTimeout(120);
    out.cases.push({ label, ...r, consoleErrors: errs.slice(0, 3), errorCount: errs.length });
  }
} catch (e) {
  out.fatal = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
