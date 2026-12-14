import assert from 'node:assert/strict';
import { mkdir,writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { areas,verifySnowGeometry } from './verify-pass-snow-geometry.mjs';

const out=process.env.ALPINE_REPORT_DIR??fileURLToPath(new URL('../../reports/meadow-dance/ground-snow/',import.meta.url));
const url=new URL(process.env.ALPINE_URL??'http://127.0.0.1:5237/dist/index.html');
url.search='scene=alpine-pass&qa=1&still=1&frame=422&hour=8.16667';
await mkdir(out,{recursive:true});
const checks={},errors=[],states={};
const report={url:url.href,referenceSize:[1440,810],areas,blockedByMesh:await verifySnowGeometry(),states,checks,errors};
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
try{
  const page=await browser.newPage({viewport:{width:1820,height:1000},deviceScaleFactor:1});
  if(url.port==='5189')await page.routeWebSocket(/127\.0\.0\.1:5189/,()=>{});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',msg=>{if(msg.type()==='error'||/GPUValidationError|Error while parsing WGSL|Invalid ShaderModule|Device lost/i.test(msg.text())) errors.push(msg.text().slice(0,600));});
  await page.goto(url.href);
  await page.waitForFunction(()=>['ready','error'].includes(document.documentElement.dataset.alpine),null,{timeout:180000});
  assert.equal(await page.locator('html').getAttribute('data-alpine'),'ready',await page.locator('#ap-status').innerText());
  await page.evaluate(async areas=>{
    const app=window.alpineWeatherDemo;
    await app.draw({seconds:0,snow:false,weather:0,diagnostic:0});
    await app.resetGround();
    const rectIndices={};
    let dims='';
    function rectangles(width,height){
      if(dims===width+'x'+height)return;
      dims=width+'x'+height;
      for(const [name,[cx,cy,rx,ry]] of Object.entries(areas)){
        const ids=[];
        for(let y=0;y<height;y++){
          const sy=(y+.5)*810/height;
          if(sy<cy-ry||sy>=cy+ry)continue;
          for(let x=0;x<width;x++){
            const sx=(x+.5)*1440/width;
            if(sx>=cx-rx&&sx<cx+rx) ids.push((y*width+x)*4);
          }
        }
        rectIndices[name]=ids;
      }
    }
    const luma=(data,i)=>data[i]*.2126+data[i+1]*.7152+data[i+2]*.0722;
    const saved={}, receiverSamples=[];
    async function capture(frame,key,compare){
      await app.draw({...frame,diagnostic:4,flash:0});
      const eligibility=await app.readHDR();
      await app.draw({diagnostic:3});
      const coat=await app.readHDR();
      await app.draw({diagnostic:0});
      const beauty=await app.readHDR();
      const spec=await app.readHDR('DirectSpecularRadiance');
      const active=app.diagnostics.passes.includes('P03b_Wetness');
      const wet=active?await app.readHDR('weather:WetnessMask'):null;
      if(key) saved[key]=beauty;
      rectangles(beauty.width,beauty.height);
      const stats={};
      const fixed={};
      for(const [name,ids] of Object.entries(rectIndices)){
        if(['top','side','shelf','grass','gravel'].includes(name)){
          fixed[name]=ids.map(i=>[eligibility.data[i+2]>=.99,coat.data[i],coat.data[i+2]]);
        }
        const selected=(name==='foliage')?ids.filter(i=>Math.abs(eligibility.data[i+2]-.5)<.01):ids;
        const result={pixels:selected.length,cover:0,wet:0,mass:0,open:0,up:0,receiver:0,roughness:0,nativeWet:0,specular:0,luminance:0,subpixelDiff:0};
        const baseline=saved[compare];
        for(const i of selected){
          result.cover+=coat.data[i];result.wet+=coat.data[i+1];result.mass+=coat.data[i+2];
          result.open+=eligibility.data[i];result.up+=eligibility.data[i+1];result.receiver+=eligibility.data[i+2];result.roughness+=eligibility.data[i+3];
          result.nativeWet+=wet?.data[i]??0;result.specular+=luma(spec.data,i);result.luminance+=luma(beauty.data,i);
          if(baseline) result.subpixelDiff+=(Math.abs(beauty.data[i]-baseline.data[i])+Math.abs(beauty.data[i+1]-baseline.data[i+1])+Math.abs(beauty.data[i+2]-baseline.data[i+2]))/3;
        }
        for(const k of Object.keys(result))if(k!=='pixels')result[k]/=Math.max(1,selected.length);
        stats[name]=result;
      }
      receiverSamples.push(fixed);
      return {stock:app.diagnostics.groundSnow,size:[beauty.width,beauty.height],weather:app.state.weather,snow:app.state.snow,stats};
    }
    // A native blade moves to a new pixel when rain changes the wind. Test
    // monotonicity on the exact same static receivers throughout the sequence.
    function staticSamples(){
      const byArea={};
      for(const [name,first] of Object.entries(receiverSamples[0])){
        const ids=first.flatMap((_,i)=>receiverSamples.every(f=>f[name][i][0])?[i]:[]);
        byArea[name]=receiverSamples.map(f=>({pixels:ids.length,
          cover:ids.reduce((a,i)=>a+f[name][i][1],0)/Math.max(1,ids.length),
          mass:ids.reduce((a,i)=>a+f[name][i][2],0)/Math.max(1,ids.length)}));
      }
      return byArea;
    }
    window.snowCheck={capture,staticSamples};
  },areas);
  const canvas=page.locator('#ap-canvas');
  const snapshots=async(name,frame,picture=false,remember='',compare='')=>{
    states[name]=await page.evaluate(([frame,id,against])=>window.snowCheck.capture(frame,id,against),[frame,remember,compare]);
    if(picture) await canvas.screenshot({path:path.join(out,name+'.jpg'),quality:96});
  };
  await snapshots('dry',{snow:false,weather:0,seconds:0},true,'dry');
  await snapshots('snow0',{snow:true,weather:0,seconds:0});
  for(const t of [2,5,12,25,45])await snapshots('snow'+t,{seconds:t},[12,45].includes(t));
  await snapshots('rain0',{seconds:45,snow:false,weather:3},true);
  for(const t of [5,15,20,25,29,30,35])await snapshots('rain'+t,{seconds:45+t},[25,30].includes(t),t===35?'wet':'');
  // Compare the exposed surface after rain stops against bare dry material at
  // the same cloud/particle time, sun and pose. This isolates the meltwater.
  await snapshots('residual',{seconds:80,weather:0,snow:false},true,'residual');
  await page.evaluate(()=>window.alpineWeatherDemo.resetGround());
  await snapshots('resetDry',{seconds:80,weather:0,snow:false},true,'','residual');
  await snapshots('referenceRain',{seconds:80,weather:3,snow:false},false,'','wet');
  report.engine=await page.evaluate(()=>window.alpineWeatherDemo.diagnostics);
  const fixed=await page.evaluate(()=>window.snowCheck.staticSamples());
  report.fixedReceivers=Object.fromEntries(Object.entries(fixed).map(([area,samples])=>[
    area,Object.fromEntries(samples.map((s,i)=>[Object.keys(states)[i],s]))
  ]));
  const eps=.006,mean=(stage,area,field)=>states[stage].stats[area][field];
  const fixedMean=(stage,area,field)=>report.fixedReceivers[area][stage][field];
  const growth=['snow0','snow2','snow5','snow12','snow25','snow45'];
  const melt=['rain0','rain5','rain15','rain20','rain25','rain29','rain30','rain35'];
  const sorted=(samples,sign)=>samples.slice(1).every((v,i)=>sign*(v-samples[i])>=-eps);
  for(const area of ['grass','gravel','top','foliage']){
    const up=growth.map(s=>mean(s,area,'cover')),down=melt.map(s=>mean(s,area,'cover'));
    // The foliage mask follows bending stems; its visible-pixel population varies with wind.
    const progressive=area==='foliage'||(fixedMean('dry',area,'pixels')>12 && ['cover','mass'].every(f=>
      sorted(growth.map(s=>fixedMean(s,area,f)),1) && sorted(melt.map(s=>fixedMean(s,area,f)),-1)));
    checks['accumulateThenMelt_'+area]=up.at(-1)>.20 && up[0]<.015 && down.at(-1)<.015 && progressive;
    checks['gradual_'+area]=up.some(v=>v>.025&&v<up.at(-1)-.025)&&down.some(v=>v>.025&&v<down[0]-.025);
  }
  const loaded=states.snow45.stats;
  checks.noInstantSnowLoss=states.snow45.stock.loadMm===states.rain0.stock.loadMm &&
    ['top','side','shelf','gravel'].every(k=>fixedMean('dry',k,'pixels')>12 &&
      Math.abs(fixedMean('snow45',k,'mass')-fixedMean('rain0',k,'mass'))<.03);
  checks.upwardExposedLeads=loaded.top.cover>loaded.side.cover+.23 && loaded.top.cover>loaded.shelf.cover+.23 && loaded.recess.cover<.28;
  checks.independentShelterRay=report.blockedByMesh.shelf.blockedFraction>.7 && report.blockedByMesh.side.blockedFraction<.1
    && loaded.shelf.open<loaded.top.open-.35 && loaded.side.up<loaded.top.up-.20;
  checks.skyActorAndFlagsUncoated=loaded.sky.cover<.002&&loaded.actor.cover<.025&&loaded.mast.cover<.025&&loaded.flag.cover<.025;
  checks.geometryNotJustParticles=loaded.top.luminance>states.dry.stats.top.luminance*1.12
    && loaded.gravel.luminance>states.dry.stats.gravel.luminance*1.12;
  checks.foliageSample=loaded.foliage.pixels>100;
  const finalWet=states.rain35.stats.top,residual=states.residual.stats.top,dry=states.resetDry.stats.top;
  checks.exposedWetStone=finalWet.cover<.015 && finalWet.wet>.1 && finalWet.nativeWet>.1 && residual.wet>.05;
  checks.shelteredStoneReceivesLessRain=states.rain35.stats.shelf.wet<finalWet.wet*.55
    && states.rain35.stats.recess.wet<.05;
  checks.nativeWetMaterial=residual.nativeWet>dry.nativeWet+.05&&residual.roughness<dry.roughness-.02;
  checks.wetStoneChangesReflections=Math.abs(residual.specular-dry.specular)>1e-5 && Math.abs(states.resetDry.stats.top.subpixelDiff)>.001;
  checks.fullyMeltedMatchesNormalRain=['top','side','shelf','recess','grass','gravel'].every(name=>
    states.referenceRain.stats[name].subpixelDiff<.001);
  checks.nativeAlpineWeatherPassActive=report.engine.backend==='WebGPU'&&report.engine.passes.includes('P10v_AlpineWeather');
  checks.noGpuErrors=errors.length===0;
  console.log(JSON.stringify({checks,errors,
    coverage:Object.fromEntries(Object.entries(states).map(([k,s])=>[k,Object.fromEntries(['top','side','shelf','recess','grass','gravel','foliage'].map(a=>[a,+s.stats[a].cover.toFixed(3)]))])),
    wet:finalWet,residual,dry},null,2));
}finally{
  await browser.close();
  await writeFile(path.join(out,'verification.json'),JSON.stringify(report,null,2)+'\n');
}
assert.ok(Object.values(checks).every(Boolean),'Inspect native snow/melt report');
