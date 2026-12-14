import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../', import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root, 'reports/meadow-dance/diaochan-costume'));
const origin = process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/';
const clip = JSON.parse(await readFile(path.join(root,'assets/character/dance/feitian-demo/motion/clip.json')));
const survey = process.env.COSTUME_SURVEY;
const costumes = survey ? [survey] : ['feitian', 'diaochan-dw8'];
const light = 15 + 40 / 60, morning = 8 + 10 / 60;
const beauty = Number(process.env.COSTUME_STILL ?? 115);
const detail = Number(process.env.COSTUME_DETAIL ?? 96);
const rear = 333;
const stills = [beauty, detail,rear];
const ranges = [[349,360], [433,445], [573,585]];
const list = (a,b) => Array.from({length:b-a+1}, (_,i)=>a+i);
const frames = ranges.flatMap(([a,b])=>list(a,b));
const candidates = [1,50,96,115,148,175,229,287,314,333,349,354,360,407,422,439,463,493,526,555,579,584,620,657,676,714,742];
const climate = { weather:0, snow:false, seconds:0, cloudSea:0, flash:0 };
const report = { origin, costumes, shot:'hair', dancerHead:'eve', hair:'tinyNeDO', frameTime:clip.frameTime,
  climate, beauty, detail, rear, ranges, samples:{}, browserErrors:[] };
const byMode = {};
const scratch = await mkdtemp(path.join(os.tmpdir(), 'ss-diaochan-render-'));
await mkdir(output,{recursive:true});
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
const keyOf = (frame,hour) => frame+'-'+(hour<12?'morning':'afternoon');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const size = [1152,648];
const tag = hour => hour < 12 ? '08:10' : '15:40';

async function openScene(costume) {
  const page = await browser.newPage({viewport:{width:1600,height:920},deviceScaleFactor:1});
  // Isolate this take from Vite live reload while another local page is being edited.
  await page.routeWebSocket('**', () => {});
  const assetReads=[];
  page.on('response', response=>{
    const pathname=new URL(response.url()).pathname;
    if(pathname.includes('/cloth/diaochan-dw8/') && /\.(glb|json|bin)$/.test(pathname)){
      assetReads.push(response.body().then(data=>[pathname,hash(data)]));
    }
  });
  page.on('pageerror', err=>report.browserErrors.push(String(err)));
  page.on('console', m=>{
    if (m.type()==='error'||/GPUValidationError|device lost|Invalid ShaderModule/i.test(m.text())) report.browserErrors.push(m.text());
  });
  const url = new URL(origin);
  url.search = new URLSearchParams({scene:'alpine-pass', costume, dancerHead:'eve', hair:'tinyNeDO',
    shot:'hair', qa:'1', still:'1', frame:String(beauty)}).toString();
  await page.goto(url.href,{waitUntil:'domcontentloaded'});
  await page.addStyleTag({content:'.ap-page{width:1461px!important;margin-left:64px!important}'});
  await page.waitForFunction(()=>['ready','error'].includes(document.documentElement.dataset.alpine),null,{timeout:150000});
  assert.equal(await page.locator('html').getAttribute('data-alpine'),'ready',await page.locator('#ap-status').innerText());
  const d = await page.evaluate(()=>window.alpineWeatherDemo.diagnostics);
  if (!survey || costume!=='feitian' || d.costume) assert.equal(d.costume, costume, 'Actual costume must match the route');
  if (!survey && costume==='diaochan-dw8') {
    assert.equal(d.clothMode,'skinned-contact','Use the collision-corrected costume');
    report.costumeAssetSha256=Object.fromEntries(await Promise.all(assetReads));
    report.garmentSha256=Object.entries(report.costumeAssetSha256).find(([p])=>p.endsWith('/garments.glb'))?.[1];
    assert.ok(report.garmentSha256,'The actual GLB response must be present');
  }
  assert.equal(d.backend,'WebGPU'); assert.equal(d.shot,'hair'); assert.equal(d.hairMode,'tinyNeDO'); assert.equal(d.dancerHead,'eve');
  assert.equal(d.danceFrames,clip.frames); assert.equal(d.pipeline,'deferred_screen_space');
  assert.ok(d.passes.includes('P02_GBuffer') && d.passes.includes('P10v_AlpineWeather')); assert.deepEqual(d.size,size);
  report.samples[costume]={url:url.href, adapter:d.adapter, pipeline:d.pipeline, projectionErrorPx:d.projectionErrorPx, clothMode:d.clothMode, frames:{}};
  return page;
}

async function capture(page, costume, frame, hour) {
  const sample = keyOf(frame,hour);
  if (byMode[costume][sample]) return;
  const state = await page.evaluate(async opts=>{
    const a=window.alpineWeatherDemo;
    await a.draw(opts);
    await new Promise(requestAnimationFrame);
    await a.draw(opts);
    const d=a.diagnostics;
    return {sun:d.sunDirection, camera:d.cameraPosition, fov:d.cameraFovDegrees, face:d.dancerFaceUV,
      chest:d.dancerChestUV, yaw:d.faceYawDegrees, danceSeconds:a.state.danceSeconds, hour:a.state.hour};
  },{...climate,hour,danceSeconds:(frame-1)*clip.frameTime});
  const screenshot=await page.locator('#ap-canvas').screenshot();
  const file=path.join(scratch,costume+'-'+sample+'.png');
  await writeFile(file,screenshot);
  const {width,height}=await sharp(screenshot).metadata();
  assert.deepEqual([width,height],size);
  byMode[costume][sample]=file;
  report.samples[costume].frames[sample]={...state,sha256:hash(screenshot)};
}

async function contactSheet(costume, hour) {
  const tileW=205, tileH=227, columns=6, photos=[];
  for (const [i,f] of candidates.entries()) {
    const image=await sharp(byMode[costume][keyOf(f,hour)]).extract({left:280,top:0,width:592,height:648})
      .resize(200,210,{fit:'contain',background:'#171a19'}).png().toBuffer();
    const x=i%columns*tileW,y=Math.floor(i/columns)*tileH;
    photos.push({input:image,left:x,top:y});
    const txt=Buffer.from('<svg width="205" height="17"><text x="4" y="14" fill="white" font-family="Arial" font-size="12">F'+f+' / '+tag(hour)+'</text></svg>');
    photos.push({input:txt,left:x,top:y+210});
  }
  await sharp({create:{width:columns*tileW,height:Math.ceil(candidates.length/columns)*tileH,channels:3,background:'#171a19'}})
    .composite(photos).jpeg({quality:92}).toFile(path.join(output,costume+'-'+(hour<12?'morning':'afternoon')+'.jpg'));
}

async function paired(frame,hour,crop) {
  const key=keyOf(frame,hour), a=report.samples.feitian.frames[key], b=report.samples['diaochan-dw8'].frames[key];
  for (const field of ['sun','camera','fov','face','chest','yaw','danceSeconds','hour']) assert.deepEqual(a[field],b[field],field+' differs across costumes at F'+frame);
  assert.notEqual(a.sha256,b.sha256,'Wardrobe change must be visible');
  const left=Math.round(Math.max(0,Math.min(size[0]-crop.width,(b.chest[0]*size[0])-crop.width/2)));
  const photos=await Promise.all(costumes.map(c=>sharp(byMode[c][key]).extract({left,top:crop.top,width:crop.width,height:crop.height}).png().toBuffer()));
  const gap=6, caption=38, w=crop.width, total=w*2+gap;
  const label=tag(hour)+'  /  F'+frame+'  /  '+((frame-1)*clip.frameTime).toFixed(2)+' s';
  const svg=Buffer.from('<svg width="'+total+'" height="'+caption+'"><g fill="#f4f5f0" font-family="Arial,sans-serif" font-size="16"><text x="14" y="26">Feitian</text><text x="'+(w+gap+14)+'" y="26">DW8 · Diaochan</text><text x="'+(total-14)+'" y="26" text-anchor="end">'+label+'</text></g></svg>');
  return sharp({create:{width:total,height:crop.height+caption,channels:3,background:'#202421'}})
    .composite([{input:svg,left:0,top:0},...photos.map((input,i)=>({input,left:i*(w+gap),top:caption}))]).png().toBuffer();
}

try {
  for (const costume of costumes) {
    const page=await openScene(costume);
    byMode[costume]={};
    if (survey) {
      for (const hour of [morning,light]) {
        for (const frame of candidates) await capture(page,costume,frame,hour);
        await contactSheet(costume,hour);
        if (hour===light) for (const frame of [96,115,333,354,439,579]) {
          const img=await readFile(byMode[costume][keyOf(frame,hour)]);
          await writeFile(path.join(output,costume+'-f'+frame+'.png'),img);
        }
      }
    } else {
      for (const frame of [...new Set([...stills,96,354,439,579,584,...frames])]) await capture(page,costume,frame,light);
      for (const frame of list(349,360)) await capture(page,costume,frame,morning);
    }
    await page.close();
  }
  if (!survey) {
    const full={width:700,height:648,top:0};
    await sharp(await paired(beauty,light,full)).jpeg({quality:96,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'costume-comparison.jpg'));
    const chestY=report.samples.feitian.frames[keyOf(detail,light)].chest[1]*size[1];
    const top=Math.round(Math.max(0,Math.min(648-400,chestY-125)));
    await sharp(await paired(detail,light,{width:460,height:400,top})).jpeg({quality:96,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'bodice-comparison.jpg'));
    await sharp(await paired(rear,light,{width:490,height:474,top:130})).jpeg({quality:96,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'embroidery-comparison.jpg'));
    const movie = [];
    for (const frame of frames) movie.push(await paired(frame,frame<=360?morning:light,full));
    const dest=path.join(output,'turn-and-leg.mp4');
    execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-framerate','12','-f','image2pipe','-c:v','png','-i','pipe:0','-an','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',dest],{input:Buffer.concat(movie)});
    report.video=JSON.parse(execFileSync('ffprobe',['-v','error','-count_frames','-select_streams','v:0','-show_entries',
      'stream=width,height,duration,nb_read_frames,r_frame_rate','-of','json',dest])).streams[0];
    assert.equal(+report.video.nb_read_frames,frames.length);
    for(const frame of [96,354,439,579,584]) await sharp(await paired(frame,light,full)).jpeg({quality:92}).toFile(path.join(output,'f'+frame+'.jpg'));
    assert.deepEqual(report.browserErrors,[]);
    await writeFile(path.join(output,'capture.json'),JSON.stringify(report,null,2)+'\n');
  }
  console.log('Captured '+(survey??'both costumes')+' in '+output);
} finally {
  await browser.close();
  await rm(scratch,{recursive:true});
}
