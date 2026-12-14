import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const output = fileURLToPath(new URL('../../reports/meadow-dance/cloud-sea/',import.meta.url));
const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5237/dist/index.html');
url.search = 'scene=alpine-pass&qa=1&still=1&frame=422';
const regions = {
  westPeak:[143,116,10,5], centralPeak:[509,143,11,5], eastPeak:[1059,100,11,6],
  upperMeadow:[696,539,17,6], lowerMeadow:[804,574,21,7], upperRiver:[752,526,13,4], lowerRiver:[872,581,14,4],
  glacierFoot:[715,365,11,6], nearSpur:[243,350,12,7],
  foreground:[651,730,18,7], cairn:[1050,605,9,6], sky:[710,63,16,8],
};
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
try {
  const page = await browser.newPage({viewport:{width:1840,height:1000},deviceScaleFactor:1});
  if (process.env.ALPINE_URL) await page.routeWebSocket(/.*/,()=>{});
  const errors = [];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',msg=>{if(msg.type()==='error'||/GPUValidationError|Error while parsing WGSL|Invalid ShaderModule|Device lost/i.test(msg.text())) errors.push(msg.text());});
  await page.goto(url.href);
  await page.waitForFunction(()=>['ready','error'].includes(document.documentElement.dataset.alpine),null,{timeout:120000});
  assert.equal(await page.locator('html').getAttribute('data-alpine'),'ready',errors.join('\n'));
  await mkdir(output,{recursive:true});
  const capture = async (key,overrides,save=false) => {
    const frame = {weather:0,snow:false,seconds:32,flash:0,hour:8.16667,cloudSea:1,cloudSeaHeight:0.7,...overrides};
    const result = await page.evaluate(async ({frame,regions})=>{
      const demo=window.alpineWeatherDemo;
      await demo.draw({...frame,diagnostic:6});
      const image=await demo.readHDR();
      const {width,height,data}=image;
      const regionsRead={};
      for(const [key,[cx,cy,rx,ry]] of Object.entries(regions)) {
        let sum=0, count=0;
        for(let y=Math.floor((cy-ry)*height/810);y<(cy+ry)*height/810;y++) for(let x=Math.floor((cx-rx)*width/1440);x<(cx+rx)*width/1440;x++) {
          const i=4*(y*width+x);
          // The foreground dancer crosses the river; sample only the landscape in valley patches.
          if ((key.includes('Meadow') || key.includes('River')) && data[i+2]<13) continue;
          sum+=data[i];count++;
        }
        regionsRead[key]={mean:sum/Math.max(count,1),pixels:count};
      }
      let coveredPixels=0,softEdgePixels=0,weightedLuma=0,weight=0;
      const core=[];
      for(let i=0;i<data.length;i+=4) {
        if(data[i]>.9) coveredPixels++;
        if(data[i]>.1 && data[i]<.9) softEdgePixels++;
        if(data[i]>.05){weightedLuma+=data[i+1];weight+=data[i];}
        if(data[i]>.985) core.push(data[i+1]/data[i]);
      }
      core.sort((a,b)=>a-b);
      const coreLumaP10=core[Math.floor(core.length*.1)]??0,coreLumaP90=core[Math.floor(core.length*.9)]??0;
      await demo.draw({diagnostic:0});
      return {regions:regionsRead,coveredPixels,softEdgePixels,meanScatteredLuma:weightedLuma/Math.max(1,weight),coreLumaP10,coreLumaP90,width,height};
    },{frame,regions});
    if(save) await page.locator('#ap-canvas').screenshot({path:path.join(output,key+'.jpg'),quality:94});
    return result;
  };
  const states={};
  states.clear=await capture('clear',{cloudSea:0},true);
  states.cloudSea=await capture('cloud-sea',{},true);
  const images=await Promise.all(['clear','cloud-sea'].map(async name=>
    (await readFile(path.join(output,name+'.jpg'))).toString('base64')));
  const comparison = await page.evaluate(async images=>{
    const canvas=document.createElement('canvas');
    canvas.width=1648;canvas.height=722;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#17211e';ctx.fillRect(0,0,canvas.width,canvas.height);
    for(let i=0;i<images.length;i++){
      const picture=new Image();picture.src='data:image/jpeg;base64,'+images[i];await picture.decode();
      const left=16+i*816;
      ctx.fillStyle='#f4f3e9';ctx.font='24px "Microsoft YaHei", sans-serif';
      ctx.fillText(i?'谷地云海开启':'谷地云海关闭',left,36);
      ctx.drawImage(picture,left,50,800,450);
      const f=picture.width/1440;
      ctx.drawImage(picture,410*f,454*f,680*f,177*f,left,510,800,208);
    }
    return canvas.toDataURL('image/jpeg',.93).split(',')[1];
  },images);
  await writeFile(path.join(output,'cloud-sea-comparison.jpg'),Buffer.from(comparison,'base64'));
  states.low=await capture('low',{cloudSeaHeight:-2.5});
  states.high=await capture('high',{cloudSeaHeight:1.25},true);
  states.storm=await capture('storm',{weather:4});
  states.flash=await capture('flash',{weather:4,flash:1});
  states.night=await capture('night',{hour:0});
  for (const seconds of [0,180,240]) {
    states['clearSky'+seconds] = await capture('clear-sky-'+seconds,{seconds},true);
    states['rain'+seconds] = await capture('rain-'+seconds,{seconds,weather:3},true);
  }
  const checks={
    clear:states.clear.coveredPixels===0 && states.clear.softEdgePixels===0,
    valley:['upperMeadow','lowerMeadow','upperRiver','lowerRiver'].every(k=>states.cloudSea.regions[k].mean>.80 && states.cloudSea.regions[k].pixels>5),
    peaksAndPass:['westPeak','centralPeak','eastPeak','foreground','sky','cairn','nearSpur'].every(k=>
      states.cloudSea.regions[k].mean<.005 && states.high.regions[k].mean<.005),
    depthBoundary:states.cloudSea.softEdgePixels>500 && states.cloudSea.coveredPixels>10000,
    level:states.low.coveredPixels < states.cloudSea.coveredPixels && states.high.coveredPixels > states.cloudSea.coveredPixels,
    highBankReachesHeadwall:states.high.regions.glacierFoot.mean>states.cloudSea.regions.glacierFoot.mean+.25,
    dayAndRainPhases:[0,180,240].every(t=>['clearSky','rain'].every(key=>{
      const s=states[key+t];
      return s.coreLumaP90 > 1.32*s.coreLumaP10 && s.regions.upperMeadow.mean>.85 && s.regions.eastPeak.mean===0;
    })),
    lightning:states.flash.meanScatteredLuma > states.storm.meanScatteredLuma*1.15,
    night:states.night.meanScatteredLuma < states.cloudSea.meanScatteredLuma*.55,
    noGpuErrors:!errors.length,
  };
  await writeFile(path.join(output,'verification.json'),JSON.stringify({url:url.href,states,checks,errors},null,2));
  console.log(JSON.stringify({checks,regions:states.cloudSea.regions,area:[states.low.coveredPixels,states.cloudSea.coveredPixels,states.high.coveredPixels],errors}));
  assert.ok(Object.values(checks).every(Boolean),'cloud sea WebGPU checks failed');
} finally { await browser.close(); }
