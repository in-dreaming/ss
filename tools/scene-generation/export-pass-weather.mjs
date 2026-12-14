import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, rename } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { chromium } from 'playwright-core';

const relief = process.argv.includes('--snow-relief');
const snowCycle = relief || process.argv.includes('--snow-melt');
const folder = relief ? 'snow-relief' : snowCycle ? 'ground-snow' : 'webgpu-weather';
const dir = new URL('../../reports/meadow-dance/'+folder+'/', import.meta.url);
const file = name => fileURLToPath(new URL(name,dir));
await mkdir(dir,{recursive:true});
const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/');
url.search = 'scene=alpine-pass&qa=1&still=1&frame=422';
if (snowCycle) {
  url.searchParams.set('snowCycle',relief ? '1' : 'thin');
  if (relief) url.searchParams.set('cloudSea','1');
  url.searchParams.set('hour','8.16667');
}
const fps = 20, duration = snowCycle ? 14 : 17, frames = fps * duration;
const movie = relief ? 'snow-relief-to-rain' : snowCycle ? 'snow-to-rain' : 'weather';
function frameAt(t, snowTiming) {
  if (snowCycle) {
    const seconds = snowTiming.end * t * fps / (frames - 1);
    return {seconds, flash:0, label:seconds < snowTiming.switchToRain ? '降雪' : '降雨', detail:'天气时间 '+seconds.toFixed(1)+' s', showLoad:true};
  }
  if (t < 8) {
    const seconds = 72*t/8;
    return {weather:1,seconds,flash:0,snow:false,label:'晨光 · 云影移动',detail:'天气时间 '+seconds.toFixed(1)+' s'};
  }
  if (t < 12.5) {
    const weather = 1 + 3*(t-8)/4.5;
    return {weather,seconds:52+t-8,flash:0,snow:false,label:'谷雾 → 降雨 → 雷暴',detail:'太阳时 08:10'};
  }
  if (t < 14.6) {
    const age = t-13.1;
    const flash = age < 0 ? 0 : Math.max(Math.exp(-age/.066), age < .13 ? 0 : .64*Math.exp(-(age-.13)/.11));
    return {weather:4,seconds:52,flash,snow:false,label:'雷暴 · 单次闪电',detail:'固定云场与舞姿'};
  }
  return {weather:0,seconds:52+t-14.6,flash:0,snow:true,label:'独立降雪',detail:'太阳时 08:10'};
}
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
let ffmpeg;
try {
  const page=await browser.newPage({viewport:{width:1536,height:880},deviceScaleFactor:1});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url.href);
  await page.waitForFunction(()=>!!window.alpineWeatherDemo,null,{timeout:120000});
  const box=page.locator('.ap-viewport');
  const snowTiming = snowCycle ? await page.evaluate(()=>window.alpineWeatherDemo.snowDemoTiming) : null;
  await page.evaluate(()=>{
    const stamp=document.createElement('div');
    stamp.id='ap-video-stamp';
    stamp.style.cssText='position:absolute;bottom:12px;left:12px;padding:7px 12px;background:#14201cdf;color:#f5f4e7;font:14px "Microsoft YaHei", sans-serif;border-radius:3px;white-space:pre';
    document.querySelector('.ap-viewport').append(stamp);
  });
  const layout = relief
    ? ['-filter_complex', '[0:v]split=3[a][b][c];[a]scale=1280:720,pad=1664:720:0:0:color=0x1c231f[scene];' +
       '[b]crop=iw*.22:ih*.36:iw*.65:ih*.63,scale=364:-2[rock];[scene][rock]overlay=1290:16[main];' +
       '[c]crop=iw*.18:ih*.20:iw*.53:ih*.795,scale=364:-2[grass];[main][grass]overlay=1290:414,' +
       "drawtext=font='Microsoft YaHei':text='石板边缘':fontsize=20:fontcolor=0xe7ecdd:x=1293:y=360," +
       "drawtext=font='Microsoft YaHei':text='碎石与草尖':fontsize=20:fontcolor=0xe7ecdd:x=1293:y=652"]
    : snowCycle
    ? ['-filter_complex','[0:v]split[a][b];[a]scale=1280:720[scene];[b]crop=iw*.20:ih*.34:iw*.65:ih*.636,scale=344:-2,pad=iw+4:ih+4:2:2:color=0xe5dfca[rock];[scene][rock]overlay=18:18']
    : ['-vf','scale=1280:720'];
  const temporary = file(movie + '.pending.mp4');
  ffmpeg=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-i','pipe:0',
    '-an',...layout,'-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',temporary],{windowsHide:true});
  const completed=once(ffmpeg,'close');let log='';
  ffmpeg.stderr.on('data',c=>{log+=c;});ffmpeg.stdin.on('error',()=>{});
  for (let i=0;i<frames;i++) {
    await page.evaluate(async ({label,detail,showLoad,...frame})=>{
      await window.alpineWeatherDemo.draw(frame);
      const amount = showLoad ? '     水平面等效雪厚 '+window.alpineWeatherDemo.diagnostics.groundSnow.loadMm.toFixed(1)+' mm' : '';
      document.querySelector('#ap-video-stamp').textContent=label+'     '+detail+amount;
    },frameAt(i/fps,snowTiming));
    const jpg=await box.screenshot({type:'jpeg',quality:91});
    if(ffmpeg.exitCode!==null)throw Error(log || 'ffmpeg exited early');
    if(!ffmpeg.stdin.write(jpg))await once(ffmpeg.stdin,'drain');
  }
  ffmpeg.stdin.end();
  const [code]=await completed;
  assert.equal(code,0,log);assert.deepEqual(errors,[]);
  const probe=await promisify(execFile)('ffprobe',['-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height:format=duration','-of','json',temporary],{windowsHide:true});
  const encoded=JSON.parse(probe.stdout);
  assert.equal(+encoded.streams[0].nb_read_frames,frames);
  assert.equal(+encoded.format.duration,duration);
  await rename(temporary,file(movie+'.mp4'));
  console.log(JSON.stringify(encoded));
} finally {
  if(ffmpeg && ffmpeg.exitCode===null)ffmpeg.kill();
  await browser.close();
}
