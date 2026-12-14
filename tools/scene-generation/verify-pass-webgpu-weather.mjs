import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const out = process.env.ALPINE_REPORT_DIR ?? fileURLToPath(new URL('../../reports/meadow-dance/webgpu-weather/', import.meta.url));
const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/');
url.search = 'scene=alpine-pass&qa=1&frame=422&still=1';
const areas = {
  peak: [1059, 100, 9, 5], valley: [696, 539, 13, 4], dancer: [743, 547, 5, 4],
  cairn: [1063, 607, 40, 24],
};
const checks = {}, errors = [], report = { url: url.href, areas, checks, errors };
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
await mkdir(out, { recursive: true });
try {
  const page = await browser.newPage({ viewport: { width: 1430, height: 870 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', msg => {
    if (msg.type() === 'error' || /GPUValidationError|Error while parsing WGSL|Invalid ShaderModule|Device lost/i.test(msg.text())) {
      errors.push(msg.text().slice(0, 900));
    }
  });
  await page.goto(url.href);
  await page.waitForFunction(() => ['ready','error'].includes(document.documentElement.dataset.alpine), null, { timeout: 150000 });
  assert.equal(await page.locator('html').getAttribute('data-alpine'), 'ready', await page.locator('#ap-status').innerText());
  report.engine = await page.evaluate(() => window.alpineWeatherDemo.diagnostics);
  checks.backend = report.engine.backend === 'WebGPU' && report.engine.pipeline === 'deferred_screen_space'
    && report.engine.passes.includes('P10v_AlpineWeather') && report.engine.passes.includes('P15_TemporalOutput');
  checks.calibrationAndCloth = report.engine.farTriangles === 80100 && report.engine.nearTriangles > 200000
    && report.engine.danceFrames === 745 && report.engine.projectionErrorPx < .01;
  const init = await page.evaluate(async (areas) => {
    const app = window.alpineWeatherDemo;
    const depth = new Float32Array(await fetch('/scenes/meadow_dance/calibration/pass-depth.f32').then(r => r.arrayBuffer()));
    const model = await fetch('/scenes/meadow_dance/calibration/camera.json').then(r => r.json());
    // Isolate the moving body and cloth in front of the static plate. The
    // chest centre alone is often in self-shadow at this back-facing pose.
    const sceneDepth = await app.readSceneDepth();
    const actor = [];
    for (let y=0;y<sceneDepth.height;y++) for(let x=0;x<sceneDepth.width;x++) {
      const u=(x+.5)/sceneDepth.width,v=(y+.5)/sceneDepth.height;
      if (u*1440<650 || u*1440>835 || v*810<400 || v*810>660) continue;
      const i=4*(y*sceneDepth.width+x), z=sceneDepth.data[i]*app.diagnostics.far;
      const zPlate=depth[Math.floor(v*model.depth.height)*model.depth.width+Math.floor(u*model.depth.width)];
      if (sceneDepth.data[i+3]>.5 && z>5.1 && z<7.0 && zPlate>z+.5) actor.push(i);
    }
    if (actor.length<100) throw Error('Actor silhouette missing from native depth');
    function roi(data, width, height, [cx,cy,rx,ry], channel = -1) {
      let sum = 0, count = 0;
      for (let y = Math.floor((cy-ry)*height/810); y <= (cy+ry)*height/810; y++) {
        for (let x = Math.floor((cx-rx)*width/1440); x <= (cx+rx)*width/1440; x++) {
          const ix = 4*(y*width+x);
          sum += channel < 0 ? .2126*data[ix]+.7152*data[ix+1]+.0722*data[ix+2] : data[ix+channel];
          count++;
        }
      }
      return sum / count;
    }
    async function read(frame, channel = -1, signal) {
      await app.draw(frame);
      const { data, width, height } = await app.readHDR(signal);
      const values=Object.fromEntries(Object.entries(areas).map(([k,rect]) => [k,roi(data,width,height,rect,channel)]));
      values.chest=values.dancer;
      values.dancer=actor.reduce((sum,i)=>sum+(channel<0 ? .2126*data[i]+.7152*data[i+1]+.0722*data[i+2] : data[i+channel]),0)/actor.length;
      return values;
    }
    async function flashMeasurement() {
      const frame = {seconds: 52, weather: 4, snow: false, flash: 0, diagnostic: 1};
      await app.draw(frame); const weather = await app.readHDR();
      await app.draw({diagnostic: 2}); const particles = await app.readHDR();
      await app.draw({diagnostic: 0}); const before = await app.readHDR();
      await app.draw({flash: 1}); const during = await app.readHDR();
      const totals = Object.fromEntries(['cloud','fog','wetStone'].map(k => [k,{pixels:0,before:0,during:0}]));
      for (let y=0;y<before.height;y++) for (let x=0;x<before.width;x++) {
        const u=(x+.5)/before.width,v=(y+.5)/before.height,i=4*(y*before.width+x);
        const z=depth[Math.floor(v*model.depth.height)*model.depth.width+Math.floor(u*model.depth.width)];
        const cloud=z===0 && weather.data[i+2]>.25;
        const fog=z>18 && u>.36 && u<.68 && v>.50 && v<.75 && weather.data[i+1]>.1;
        const rock=u*1440>1010 && u*1440<1140 && v*810>571 && v*810<650 && particles.data[i+2]>.15;
        if (!cloud && !fog && !rock) continue;
        const g=totals[cloud?'cloud':fog?'fog':'wetStone'];
        g.pixels++;
        for (const [name,im] of [['before',before],['during',during]]) {
          g[name]+=.2126*im.data[i]+.7152*im.data[i+1]+.0722*im.data[i+2];
        }
      }
      for(const g of Object.values(totals)){g.before/=g.pixels;g.during/=g.pixels;g.factor=g.during/g.before;}
      return totals;
    }
    async function precipitation(frame) {
      await app.draw({...frame,flash:0,diagnostic:2});
      const {data,width,height} = await app.readHDR();
      const stats={rainPixels:0,snowPixels:0,wetPixels:0,pixels:width*height};
      for(let i=0;i<data.length;i+=4){
        stats.rainPixels+=data[i]>.025;stats.snowPixels+=data[i+1]>.025;stats.wetPixels+=data[i+2]>.15;
      }
      return stats;
    }
    function cloudCellAt(name,t) {
      const [cx,cy]=areas[name], u=cx/1440,v=cy/810;
      const i=Math.floor(v*sceneDepth.height)*sceneDepth.width+Math.floor(u*sceneDepth.width);
      const z=sceneDepth.data[4*i+1];
      const local=[(model.width*u-model.cx)*z/model.fx,(model.cy-model.height*v)*z/model.fy,-z,1];
      const world=model.cameraToWorld.slice(0,3).map(row=>row.reduce((s,k,j)=>s+k*local[j],0));
      return {world,...app.cloudCell(world,app.diagnostics.sunDirection,t)};
    }
    window.passCheck = {read,flashMeasurement,precipitation,cloudCellAt};
    return {state:app.state,actorPixels:actor.length};
  }, areas);
  report.dancerMaskPixels=init.actorPixels;
  const common={...init.state, hour:8+10/60, danceSeconds:421*(24.799752/744), snow:false, flash:0};
  await page.evaluate(f => window.alpineWeatherDemo.draw(f),common);
  report.transmission=[];
  for(let t=0; t<=86;t+=2){
    const values=await page.evaluate(async t=>window.passCheck.read({seconds:t,weather:1,diagnostic:1},0),t);
    report.transmission.push({time:t,...values});
  }
  const probe=(t,diagnostic,channel=-1,weather=1)=>page.evaluate(
    ([seconds,diagnostic,channel,weather])=>window.passCheck.read({seconds,diagnostic,weather},channel),[t,diagnostic,channel,weather]);
  report.cloudAt={};
  for(const [name,trackTime] of Object.entries({peak:5,valley:52,dancer:56})){
    const shaded=await probe(trackTime,1,0);
    const best=report.transmission.reduce((row,current)=>current[name]>row[name]?current:row);
    const dark=await probe(trackTime,0);
    const bright=await probe(best.time,0);
    const tracked=await page.evaluate(([name,t])=>window.passCheck.cloudCellAt(name,t),[name,trackTime]);
    report.cloudAt[name]={time:trackTime,...tracked,transmission:shaded[name],clearTime:best.time,clearTransmission:best[name],
      shadowLuma:dark[name],uncoveredLuma:bright[name]};
    checks['movingCloud_'+name]=shaded[name]<.65 && best[name]>.90 && dark[name]<bright[name]*.94;
  }
  checks.sameCloud=Object.values(report.cloudAt).every(row=>row.cell?.join(',')==='0,0');
  report.flash=await page.evaluate(()=>window.passCheck.flashMeasurement());
  for(const [name,row] of Object.entries(report.flash)) checks['flash_'+name]=row.pixels>=10 && row.factor>1.12;
  report.precipitation={};
  for(const [label,weather,snow] of [['clear',0,false],['snow',0,true],['rain',3,false],['both',3,true]]){
    report.precipitation[label]=await page.evaluate(f=>window.passCheck.precipitation(f),{seconds:52,weather,snow});
  }
  const {clear,snow,rain,both}=report.precipitation;
  checks.snowAndRainIndependent=clear.rainPixels===0 && clear.snowPixels===0 && snow.rainPixels===0 && snow.snowPixels>50
    && rain.rainPixels>50 && rain.snowPixels===0 && rain.wetPixels>50 && both.snowPixels>50 && both.rainPixels>50;
  const viewport=page.locator('#ap-canvas');
  for (const [name,row] of Object.entries(report.cloudAt)) {
    await page.evaluate(f=>window.alpineWeatherDemo.draw(f),{...common,weather:1,seconds:row.clearTime,diagnostic:0});
    await viewport.screenshot({path:path.join(out,'uncovered-'+name+'.jpg'),quality:95});
  }
  for(const [id,weather,seconds,flash,snow] of [
    ['clear',0,0,0,false],['peak',1,5,0,false],['valley',1,52,0,false],['dancer',1,56,0,false],
    ['fog',2,52,0,false],['rain',3,52,0,false],['storm',4,52,0,false],['lightning',4,52,1,false],['snow',0,52,0,true],
  ]){
    await page.evaluate(f=>window.alpineWeatherDemo.draw(f),{...common,weather,seconds,flash,snow,diagnostic:0});
    await viewport.screenshot({path:path.join(out,id+'.jpg'),quality:95});
  }
  await page.evaluate(f=>window.alpineWeatherDemo.draw(f),{...common,weather:2,seconds:52,diagnostic:0});
  await page.screenshot({path:path.join(out,'panel.jpg'),quality:92});
  await page.locator('[data-weather="3"]').click();
  await page.locator('#ap-snow').check();
  checks.panel=await page.evaluate(()=>window.alpineWeatherDemo.state.weather===3 && window.alpineWeatherDemo.state.snow);
  await page.locator('#ap-pose').evaluate(el=>{el.value='578'; el.dispatchEvent(new Event('input'));});
  checks.pose=await page.evaluate(()=>Math.abs(window.alpineWeatherDemo.state.danceSeconds-578*24.799752/744)<.002);
  checks.noGpuErrors=errors.length===0;
  console.log(JSON.stringify({engine:report.engine,cloud:report.cloudAt,flash:report.flash,rainSnow:report.precipitation,checks,errors},null,2));
} finally {
  await browser.close();
  await writeFile(path.join(out,'verification.json'),JSON.stringify(report,null,2)+'\n');
}
assert.ok(Object.values(checks).every(Boolean),'Inspect the WebGPU verification report');
