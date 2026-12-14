import assert from 'node:assert/strict';
import {spawn,execFile} from 'node:child_process';
import {once} from 'node:events';
import {mkdir,rename,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {chromium} from 'playwright-core';

const root=fileURLToPath(new URL('../../',import.meta.url));
const folder=path.resolve(process.argv[2] ?? path.join(root,'reports/meadow-dance/relight/valley'));
await mkdir(folder,{recursive:true});
const destination=path.join(folder,'day-cycle.mp4');
const temporary=path.join(folder,'day-cycle.pending.mp4');
const browser=await chromium.launch({channel:'chrome',args:['--enable-webgl','--ignore-gpu-blocklist']});
let encoder;
try {
  const errors=[],page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  await page.goto('http://127.0.0.1:5237/scenes/meadow_dance/index.html?qa=1&still=1&frame=422');
  await page.waitForFunction(()=>window.meadowDance?.lighting?.state?.terrainShadows===true,null,{timeout:90000});
  const width=1280,height=720,fps=24,frames=30*fps;
  const interval=await page.evaluate(({width,height})=>{
    const q=window.meadowDance;
    if(q.gi.enabled)throw new Error('Use direct light without SSGI for the solar comparison');
    q.play(false);
    q.renderer.setDrawingBufferSize(width,height,1);
    const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
    const ctx=canvas.getContext('2d',{alpha:false});
    window.passDayFrame=h=>{
      q.lighting.setHour(h);q.render();
      ctx.drawImage(q.renderer.domElement,0,0,width,height);
      const minute=Math.round(h*60);
      const stamp=[Math.floor(minute/60),minute%60].map(x=>String(x).padStart(2,'0')).join(':');
      ctx.fillStyle='rgba(13,21,24,.78)';ctx.fillRect(14,height-49,258,34);
      ctx.fillStyle='#fff';ctx.font='16px "Microsoft YaHei", sans-serif';
      const elevation = Math.max(0, q.lighting.state.elevation);
      ctx.fillText('太阳时 '+stamp+'   太阳仰角 '+elevation.toFixed(1)+'°',25,height-26);
      return canvas.toDataURL('image/jpeg',.93).split(',')[1];
    };
    return [q.lighting.state.sunriseHour,q.lighting.state.sunsetHour];
  },{width,height});
  assert.ok(Number.isFinite(interval[0]) && interval[1]>interval[0]);
  const start=interval[0],end=interval[1];
  encoder=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-i','pipe:0',
    '-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',temporary],{windowsHide:true});
  let encoderError='';encoder.stderr.on('data',b=>{encoderError+=b;});
  const finished=once(encoder,'close');encoder.stdin.on('error',()=>{});
  for(let i=0;i<frames;i+=8) {
    const hours=Array.from({length:Math.min(8,frames-i)},(_,k)=>start+(end-start)*(i+k)/(frames-1));
    const images=await page.evaluate(h=>h.map(window.passDayFrame),hours);
    for(const img of images){
      if(encoder.exitCode!==null)throw new Error(encoderError||'Encoder exited early');
      if(!encoder.stdin.write(Buffer.from(img,'base64')))await once(encoder.stdin,'drain');
    }
  }
  encoder.stdin.end();
  const [code]=await finished;
  assert.equal(code,0,encoderError);
  assert.deepEqual(errors,[]);
  const {stdout}=await promisify(execFile)('ffprobe',['-v','error','-count_frames','-select_streams','v:0',
    '-show_entries','stream=nb_read_frames,width,height,codec_name:format=duration','-of','json',temporary],{windowsHide:true});
  const encoded=JSON.parse(stdout);
  assert.equal(+encoded.streams[0].nb_read_frames,frames);
  assert.ok(Math.abs(+encoded.format.duration-frames/fps)<.05);
  await rename(temporary,destination);
  await writeFile(path.join(folder,'day-cycle-video.json'),JSON.stringify({width,height,fps,frames,sunriseHour:start,sunsetHour:end,
    solarMinutesBetweenFrames:60*(end-start)/(frames-1),referencePose:422,SSGI:false,fixedExposure:true,encoded},null,2)+'\n');
  console.log(JSON.stringify({destination,sunriseHour:start,sunsetHour:end,encoded}));
} finally {if(encoder && encoder.exitCode===null)encoder.kill();await browser.close();}
