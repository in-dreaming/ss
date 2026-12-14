import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const origin=process.env.SS_PREVIEW_URL ?? 'http://127.0.0.1:5237';
const output=new URL('../../reports/meadow-dance/dancer-look/',import.meta.url);
await mkdir(fileURLToPath(output),{recursive:true});
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
const times=[6.50,11.77,14.60,578*0.033333];
const variants=['original','feitian'];
const buffers={studio:[],pass:[],light:[]}, samples=[], errors=[];
try {
  const page=await browser.newPage({viewport:{width:1480,height:920},deviceScaleFactor:1});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error' || /GPUValidationError|Invalid ShaderModule|device lost/i.test(m.text())) errors.push(m.text());});
  for(const look of variants){
    const params=new URLSearchParams({qa:'1',t:'6.5'});
    if(look==='feitian')params.set('dancerLook',look);
    await page.goto(origin+'/assets/character/dance/feitian-demo/free-fit/index.html?'+params);
    await page.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
    assert.equal(await page.evaluate(()=>window.feitianError),undefined);
    await page.addStyleTag({content:'.stage{width:660px!important;height:650px!important;aspect-ratio:auto!important}.stagecap,.stagemode{display:none!important}'});
    await page.waitForFunction(()=>Math.abs(document.querySelector('canvas').clientHeight-650)<4);
    const checks=await page.evaluate(async times=>{
      const app=window.feitian, checks=[];
      for(const t of times){
        app.seek(t);
        const hashes=[];
        for(const mesh of app.garment.group.children){
          const a=mesh.geometry.attributes.position.array;
          const digest=await crypto.subtle.digest('SHA-256',a);
          hashes.push([mesh.name,a.length,Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('')]);
        }
        checks.push(hashes);
      }
      app.seek(times[0]);app.setShot('full');app.render();
      return checks;
    },times);
    samples.push(checks);
    buffers.studio.push(await page.locator('canvas').screenshot());

    const alpine=new URL('/dist/index.html',origin);
    alpine.search=new URLSearchParams({scene:'alpine-pass',qa:'1',still:'1',cloudSea:'1',frame:'196',hour:'8.16667',
      ...(look==='feitian'?{dancerLook:look}:{})}).toString();
    await page.goto(alpine.href);
    await page.waitForSelector('html[data-alpine="ready"]',{timeout:120000});
    buffers.pass.push(await page.locator('#ap-canvas').screenshot());
    if(look==='feitian'){
      for(const hour of [8+10/60,15+40/60]){
        const uv=await page.evaluate(async hour=>{
          const app=window.alpineWeatherDemo;
          await app.draw({hour});
          return app.diagnostics.dancerChestUV;
        },hour);
        const shot=await page.locator('#ap-canvas').screenshot();
        const {width,height}=await sharp(shot).metadata();
        const w=Math.round(width*.22),h=Math.round(height*.44);
        buffers.light.push(await sharp(shot).extract({left:Math.round(uv[0]*width-w*.5),
          top:Math.round(uv[1]*height-h*.44),width:w,height:h}).png().toBuffer());
      }
    }
  }
  assert.deepEqual(samples[0],samples[1],'Rendered cloth positions differ at matched poses');
  assert.notDeepEqual(buffers.studio[0],buffers.studio[1]);
  assert.deepEqual(errors,[]);
  for(const [stage,inputs] of Object.entries(buffers)){
    const labels=stage==='light'?['晨光 08:10 · 原机位局部','下午 15:40 · 同姿态局部']:['原试装','石青裙 · 朱砂上衣'];
    const width=stage==='studio'?548:stage==='light'?340:760, height=stage==='studio'?570:stage==='light'?383:428;
    const photos=await Promise.all(inputs.map(b=>sharp(b).resize(width,height,{fit:'cover'}).png().toBuffer()));
    const title=Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="'+(2*width+12)+'" height="45">'+labels.map((s,i)=>
      '<text x="'+(i*(width+12)+12)+'" y="30" font-family="Microsoft YaHei, sans-serif" font-size="22" fill="#272e29">'+s+'</text>').join('')+'</svg>');
    const dest=fileURLToPath(new URL(stage+'-comparison.jpg',output));
    await sharp({create:{width:2*width+12,height:height+45,channels:3,background:'#f2efe7'}})
      .composite([{input:title,left:0,top:0},...photos.map((input,i)=>({input,left:i*(width+12),top:45}))]).jpeg({quality:94}).toFile(dest);
  }
  await writeFile(new URL('verification.json',output),JSON.stringify({times,identicalPositionHashes:samples[0],errors},null,2));
  console.log('Verified WebGPU scene, fitting room and cloth positions at all four times.');
} finally { await browser.close(); }
