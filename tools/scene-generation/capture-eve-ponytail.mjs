import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../',import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root,'reports/meadow-dance/eve-ponytail'));
const origin = process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/';
const clip = JSON.parse(await readFile(path.join(root,'assets/character/dance/feitian-demo/motion/clip.json')));
const take = (name,start,end,hour,rate,step=1) => ({name, start, end, hour, rate,step});
const takes = [take('turn-comparison',349,360,8+1/6,20,.5), take('ponytail-comparison',
  Number(process.env.PONY_SHOT_START ?? 321), Number(process.env.PONY_SHOT_END ?? 366),15+2/3,15)];
const still = Number(process.env.PONY_STILL_FRAME ?? 333);
const url = new URL(origin);
url.search = new URLSearchParams({scene:'alpine-pass',dancerHead:'eve',costume:'feitian',hair:'tinyNeDO',shot:'hair',frame:'349',qa:'1',still:'1'}).toString();
await mkdir(output,{recursive:true});
const report={url:url.href, frameTime:clip.frameTime, takes:[], errors:[]};
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
const size=[1152,648];
const width=840, height=648, gap=4, caption=36;

async function pair(images, frame, hour) {
  // Both crops retain native rendering pixels, with the original optical centre in the middle.
  const photos=await Promise.all(images.map(buffer=>sharp(buffer).extract({left:(size[0]-width)/2,top:0,width,height}).png().toBuffer()));
  const label=hour<12?'08:10':'15:40';
  const subtitle=Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${2*width+gap}" height="${caption}"><g fill="#f4f4eb" font-family="Arial,sans-serif" font-size="18"><text x="14" y="25">Rigid</text><text x="${width+gap+14}" y="25">tinyNeDO</text><text x="${width-12}" y="25" text-anchor="end">${label}  /  F${frame}  /  ${((frame-1)*clip.frameTime).toFixed(2)} s</text></g></svg>`);
  return sharp({create:{width:width*2+gap,height:height+caption,channels:3,background:'#202421'}})
    .composite([{input:subtitle,left:0,top:0},...photos.map((input,i)=>({input,left:i*(width+gap),top:caption}))]).png().toBuffer();
}

try {
  const page=await browser.newPage({viewport:{width:1600,height:920},deviceScaleFactor:1});
  page.on('pageerror',e=>report.errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error'||/GPUValidationError|device lost|Invalid ShaderModule/i.test(m.text()))report.errors.push(m.text());});
  await page.goto(url.href,{waitUntil:'domcontentloaded'});
  await page.addStyleTag({content:'.ap-page{width:1461px!important;margin-left:64px!important}'});
  await page.waitForFunction(()=>['ready','error'].includes(document.documentElement.dataset.alpine),null,{timeout:150000});
  assert.equal(await page.locator('html').getAttribute('data-alpine'),'ready',await page.locator('#ap-status').innerText());
  const first=await page.evaluate(()=>window.alpineWeatherDemo.diagnostics);
  assert.equal(first.backend,'WebGPU');assert.equal(first.dancerHead,'eve');assert.equal(first.shot,'hair');
  assert.ok(first.passes.includes('P10v_AlpineWeather'));assert.deepEqual(first.size,size);
  report.pipeline=first.pipeline;report.adapter=first.adapter;
  report.cacheSha256=await page.evaluate(async()=>{const base='/assets/character/body/eve-screen-test/ponytail/';
    const m=await fetch(base+'cache.json').then(r=>r.json()), b=await fetch(base+m.file).then(r=>r.arrayBuffer());
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),v=>v.toString(16).padStart(2,'0')).join('');});
  report.midpointsSha256=await page.evaluate(async()=>{
    const m=await fetch('/assets/character/body/eve-screen-test/ponytail/cache.json').then(r=>r.json());
    return m.midpoints?.sha256 ?? null;
  });
  report.largeSeek=await page.evaluate(async frameTime=>{
    const app=window.alpineWeatherDemo;
    const draw=frame=>app.draw({hairMode:'rigid',danceSeconds:(frame-1)*frameTime,hour:8+1/6,
      weather:0,snow:false,seconds:0,cloudSea:0,flash:0});
    const hash=async data=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),v=>v.toString(16).padStart(2,'0')).join('');
    const outputs=async()=>({hdr:await hash((await app.readHDR()).data),depth:await hash((await app.readSceneDepth()).data)});
    await draw(354);await draw(115);const first=await outputs();await draw(115);
    return {from:354,to:115,first,repeated:await outputs()};
  },clip.frameTime);
  assert.deepEqual(report.largeSeek.first,report.largeSeek.repeated,'First frame after a large seek must match the repeated pose');
  for(const take of takes){
    const filename=path.join(output,take.name+'.mp4');
    const ffmpeg=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-framerate',String(take.rate),'-f','image2pipe','-c:v','png','-i','pipe:0',
      '-an','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',filename],{stdio:['pipe','inherit','inherit']});
    const complete=once(ffmpeg,'close');
    const frames=[];
    try {
      for(let frame=take.start;frame<=take.end;frame+=take.step){
        const images=[], states=[];
        for(const mode of ['rigid','tinyNeDO']){
          states.push(await page.evaluate(async({mode,hour,seconds})=>{
            const app=window.alpineWeatherDemo;
            const state={hairMode:mode,danceSeconds:seconds,hour,weather:0,snow:false,seconds:0,cloudSea:0,flash:0};
            await app.draw(state);
            await new Promise(requestAnimationFrame);
            await app.draw(state);
            const d=app.diagnostics;
            return {hair:d.hairMode,origin:d.cameraPosition,fov:d.cameraFovDegrees,sun:d.sunDirection,uv:d.dancerFaceUV};
          },{mode,hour:take.hour,seconds:(frame-1)*clip.frameTime}));
          images.push(await page.locator('#ap-canvas').screenshot());
        }
        const [a,b]=states;assert.equal(a.hair,'rigid');assert.equal(b.hair,'tinyNeDO');
        for(const k of ['origin','fov','sun','uv'])assert.deepEqual(a[k],b[k]);
        const png=await pair(images,frame,take.hour);
        if(take.name==='ponytail-comparison'&&frame===still)await sharp(png).jpeg({quality:96,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'comparison.jpg'));
        if(!ffmpeg.stdin.write(png))await once(ffmpeg.stdin,'drain');
        frames.push({frame,seconds:(frame-1)*clip.frameTime,identical:images[0].equals(images[1]),hash:createHash('sha256').update(png).digest('hex')});
      }
    } finally {ffmpeg.stdin.end();}
    assert.equal((await complete)[0],0);
    const v=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',filename])).streams[0];
    assert.equal(+v.nb_read_frames, (take.end-take.start)/take.step+1);
    assert.equal(new Set(frames.map(f=>f.hash)).size,frames.length);
    report.takes.push({...take,frames,encoded:v});
    console.log('Captured '+take.name);
  }
  assert.deepEqual(report.errors,[]);
  await writeFile(path.join(output,'capture.json'),JSON.stringify(report,null,2)+'\n');
} finally {await browser.close();}
