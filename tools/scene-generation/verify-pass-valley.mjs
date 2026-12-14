import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../', import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root,'reports/meadow-dance/relight/valley'));
const url = new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
url.search='qa=1&frame=422&still=1&gi=0';
// Fixed on the original photograph before computing its terrain horizon.
// Centres and radii are in the 1440×810 reference, top-left origin.
const regions = [
  {id:'snowWest',label:'左侧雪肩',kind:'snow',ellipse:[143,116,10,5]},
  {id:'snowBack',label:'后方中央雪岭',kind:'snow',ellipse:[509,143,11,5]},
  {id:'snowCrest',label:'中央右侧雪峰',kind:'snow',ellipse:[949,100,10,6]},
  {id:'snowEast',label:'右主峰雪肩',kind:'snow',ellipse:[1059,100,11,6]},
  {id:'grassUpper',label:'河谷中央草甸',kind:'valley',ellipse:[696,539,17,6]},
  {id:'grassLower',label:'下游草甸',kind:'valley',ellipse:[804,574,21,7]},
  {id:'riverUpper',label:'中央河段',kind:'valley',ellipse:[752,526,13,4]},
  {id:'riverLower',label:'下游河段',kind:'valley',ellipse:[872,581,14,4]},
  {id:'sky',label:'天空对照',kind:'control',ellipse:[710,63,16,8]},
  {id:'foreground',label:'垭口地面对照',kind:'control',ellipse:[651,730,18,7]},
];
const report={source:url.href,referenceSize:[1440,810],sampleSize:[720,405],regions,
  definitions:{visible:'Fraction of valid ROI samples with at least half of the geometric solar disk visible above the local horizon.',
    lit:'Fraction with disk visibility >= .5 and direct incidence > .03 times a sun-facing, unoccluded surface in that frame. Computed before material and sky lighting.',
    groups:'Each of the four photographed patches has equal weight within its group. 10% measures appreciable first or last illumination and 50% measures the majority.',
    clock:'Existing modeled local solar time, sampled every two minutes in integer clock minutes. Crossing brackets span at most two minutes.'},
  checks:[],errors:[],samples:[]};
function check(name,passed){report.checks.push({name,passed:Boolean(passed)});console.log((passed?'PASS ':'FAIL ')+name);}
const rounded=n=>+n.toFixed(5);
function crossings(rows,key,threshold,group){
  let prev=false;
  const steps=[];
  for(let i=0;i<rows.length;i++){
    const next=rows[i].groups[group][key]>=threshold;
    if(next!==prev)steps.push({edge:next?'up':'down',from:rows[Math.max(0,i-1)].minute,to:rows[i].minute});
    prev=next;
  }
  return {first:steps.find(s=>s.edge==='up')??null,last:steps.findLast(s=>s.edge==='down')??null,events:steps};
}
function localTime(minutes){return [Math.floor(minutes/60),minutes%60].map(n=>String(n).padStart(2,'0')).join(':');}
const manifestResponse=await fetch(new URL('./calibration/terrain-horizon.json',url));
assert.ok(manifestResponse.ok,'The running scene must serve its terrain manifest');
const horizonManifest=await manifestResponse.json();
report.calibration={
  cameraSha256:horizonManifest.cameraSha256,depthSha256:horizonManifest.depthSha256,
  meshSha256:horizonManifest.meshSha256,horizonSha256:horizonManifest.sha256,
};
await mkdir(output,{recursive:true});
const browser=await chromium.launch({channel:process.env.CHROME_PATH?undefined:'chrome',executablePath:process.env.CHROME_PATH,
  args:['--enable-webgl','--ignore-gpu-blocklist']});
try{
  const page=await browser.newPage({viewport:{width:1550,height:1000},deviceScaleFactor:1});
  page.on('pageerror',e=>report.errors.push(String(e)));
  page.on('console',e=>{if(e.type()==='error')report.errors.push(e.text());});
  await page.goto(url.href);
  await page.waitForFunction(()=>window.meadowDance?.lighting?.setTerrainDiagnostic,null,{timeout:60000});
  const init=await page.evaluate(({regions,size})=>{
    const q=window.meadowDance,T=q.THREE,{renderer,scene,camera,lighting:l}=q;
    q.play(false);q.gi.enabled=false;
    const wind=document.querySelector('#pause');if(wind.getAttribute('aria-pressed')!=='true')wind.click();
    q.dancer.group.visible=false;q.flora.group.visible=false;
    const [w,h]=size,rt=new T.WebGLRenderTarget(w,h,{type:T.HalfFloatType,format:T.RGBAFormat,depthBuffer:true});
    rt.texture.colorSpace=T.LinearSRGBColorSpace;
    const on=new Uint16Array(w*h*4),off=new Uint16Array(on.length);
    const half=new Float32Array(65536);
    for(let i=0;i<65536;i++)half[i]=T.DataUtils.fromHalfFloat(i);
    const probes=regions.map(({id,kind,ellipse:[cx,cy,rx,ry]})=>{
      const offsets=[];
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        if((((x+.5)*1440/w-cx)/rx)**2+(((y+.5)*810/h-cy)/ry)**2<=1)offsets.push(4*((h-1-y)*w+x));
      }
      return {id,kind,offsets};
    });
    const round=n=>+n.toFixed(6);
    function draw(target){
      renderer.setRenderTarget(rt);renderer.render(scene,camera);
      renderer.readRenderTargetPixels(rt,0,0,w,h,target);
      renderer.setRenderTarget(null);
    }
    function sample(minute){
      l.setHour(minute/60);l.setTerrainDiagnostic(true);
      l.setTerrainShadows(true);draw(on);
      l.setTerrainShadows(false);draw(off);l.setTerrainShadows(true);
      const values={},errors={factor:0,monotonic:0,controls:0};
      for(const {id,offsets,kind} of probes){
        let n=0,sumVis=0,vis=0,lit=0,litOff=0,meanDirect=0,meanClear=0;
        for(const i of offsets){
          const r=half[on[i]],g=half[on[i+1]],b=half[on[i+2]],ro=half[off[i]],go=half[off[i+1]];
          if(kind==='control')errors.controls=Math.max(errors.controls,Math.abs(r-ro),Math.abs(g-go),Math.abs(b));
          if(b<.5)continue;
          n++;sumVis+=r;vis+=r>=.5;lit+=r>=.5&&g>.03;litOff+=ro>=.5&&go>.03;meanDirect+=g;meanClear+=go;
          errors.monotonic=Math.max(errors.monotonic,r-ro,g-go);
          if(ro>.001)errors.factor=Math.max(errors.factor,Math.abs(g-go*r/ro));
        }
        const d=Math.max(n,1);
        values[id]={valid:n,total:offsets.length,visibility:round(sumVis/d),visible:round(vis/d),
          lit:round(lit/d),clearLit:round(litOff/d),direct:round(meanDirect/d),clearDirect:round(meanClear/d)};
      }
      const groups={};
      for(const group of ['snow','valley']){
        const groupProbes=probes.filter(p=>p.kind===group).map(p=>values[p.id]);
        groups[group]={};
        for(const k of ['visible','visibility','lit','clearLit','direct','clearDirect']){
          groups[group][k]=round(groupProbes.reduce((a,p)=>a+p[k],0)/groupProbes.length);
        }
      }
      return {minute,elevation:l.state.elevation,azimuth:l.state.azimuth,sunIrradianceRGB:l.state.sunIrradiance,groups,regions:values,diagnosticErrors:errors};
    }
    window.valleyDayCheck={sample,dispose:()=>{l.setTerrainDiagnostic(false);rt.dispose();}};
    return {sunriseHour:l.state.sunriseHour,sunsetHour:l.state.sunsetHour,probes:probes.map(p=>[p.id,p.offsets.length])};
  },{regions,size:report.sampleSize});
  assert.ok(Number.isFinite(init.sunriseHour)&&Number.isFinite(init.sunsetHour),'Missing continuous TOD horizon times');
  report.sunriseHour=init.sunriseHour; report.sunsetHour=init.sunsetHour;
  const start=2*Math.floor((init.sunriseHour*60-6)/2),stop=2*Math.ceil((init.sunsetHour*60+6)/2);
  for(let t=start;t<=stop;t+=20)report.samples.push(...await page.evaluate(([a,b])=>{
    const result=[];for(let k=a;k<=b;k+=2)result.push(window.valleyDayCheck.sample(k));return result;
  },[t,Math.min(t+18,stop)]));
  await page.evaluate(()=>window.valleyDayCheck.dispose());
  const s=report.samples;
  check('All eight preregistered patches have at least 90% valid terrain coverage',s.every(r=>regions.filter(p=>p.kind!=='control').every(p=>r.regions[p.id].valid/r.regions[p.id].total>=.9)));
  check('Solar disk and diffuse cosine use the same terrain visibility',s.every(r=>r.diagnosticErrors.factor<.004 && r.diagnosticErrors.monotonic<.003));
  check('Debug output excludes sky and the near pass surface',s.every(r=>r.diagnosticErrors.controls<.002));
  check('No direct sun below astronomical horizon',s.filter(r=>r.elevation<-.5).every(r=>r.groups.snow.direct===0&&r.groups.valley.direct===0));
  report.crossings={};
  for(const group of ['snow','valley']){
    report.crossings[group]={};
    for(const k of ['visible','lit','clearLit'])for(const v of [.1,.5])
      report.crossings[group][k+Math.round(v*100)]=crossings(s,k,v,group);
  }
  const cs=report.crossings.snow,cv=report.crossings.valley;
  const lead=(a,b)=>a?.first&&b?.first?b.first.to-a.first.to:null;
  const tail=(a,b)=>a?.last&&b?.last?a.last.from-b.last.from:null;
  report.leadLag={};
  for(const k of ['visible10','visible50','lit10','lit50','clearLit10','clearLit50']){
    report.leadLag[k]={earlierMinutes:lead(cs[k],cv[k]),laterMinutes:tail(cs[k],cv[k])};
  }
  report.ordering = Object.fromEntries(Object.entries(report.leadLag).map(([key, times]) => [key, { ...times, snowFirst:times.earlierMinutes>0, snowLast:times.laterMinutes>0 }]));
  check('Snow has measurable direct sunlight earlier and later than valley',report.leadLag.lit10.earlierMinutes>0&&report.leadLag.lit10.laterMinutes>0);
  const central=s.filter(r=>r.minute>=660 && r.minute<=780);
  report.centralMin={snow:Math.min(...central.map(r=>r.groups.snow.visible)),valley:Math.min(...central.map(r=>r.groups.valley.visible))};
  check('Both groups receive terrain-visible and actual sunlight near noon',central.every(r=>r.groups.snow.visible>.50&&r.groups.valley.visible>.50)&&central.some(r=>r.groups.snow.lit>.20&&r.groups.valley.lit>.20));
  const score=r=>{
    const v=r.groups.valley,p=r.groups.snow;
    return p.lit*(v.clearLit-v.lit)*(1-v.visible)*Math.min(1,Math.max(0,r.elevation)/9);
  };
  const best=rows=>rows.reduce((a,b)=>score(b)>score(a)?b:a);
  const bestAM=best(s.filter(r=>r.minute<720)),bestPM=best(s.filter(r=>r.minute>720));
  report.demos={morning:bestAM.minute,noon:720,evening:bestPM.minute};
  for(const row of [bestAM,bestPM]) check('Open-horizon ablation restores valley direct light at '+localTime(row.minute),row.groups.snow.lit>.10&&row.groups.valley.clearLit-row.groups.valley.lit>.12);
  report.perPatch={};
  for(const p of regions.filter(p=>p.kind!=='control')){
    const samples=s.map(r=>({...r,groups:{patch:r.regions[p.id]}}));
    report.perPatch[p.id]={visible50:crossings(samples,'visible',.5,'patch'),lit10:crossings(samples,'lit',.1,'patch')};
  }
  check('Every fixed patch has one uninterrupted terrain-visible daylight interval',Object.values(report.perPatch).every(p=>p.visible50.events.length===2&&p.visible50.events[0].edge==='up'&&p.visible50.events[1].edge==='down'));
  check('Every fixed patch has one uninterrupted period above the direct-light 10% threshold',Object.values(report.perPatch).every(p=>p.lit10.events.length===2&&p.lit10.events[0].edge==='up'&&p.lit10.events[1].edge==='down'));
  // Headline times/plots use real lighting only. These auxiliary controls
  // explicitly check that the terrain term also reaches the production shader.
  const frames={};
  for(const [id,minute] of Object.entries(report.demos)){
    frames[id]={};
    for(const on of [true,false]){
      const image=await page.evaluate(({minute,on})=>{
        const q=window.meadowDance;
        q.renderer.setDrawingBufferSize(1280,720,1);
        q.lighting.setHour(minute/60);q.lighting.setTerrainShadows(on);q.lighting.setTerrainDiagnostic(false);
        q.render();
        return q.renderer.domElement.toDataURL('image/png').split(',')[1];
      },{minute,on});
      const pixels=Buffer.from(image,'base64');frames[id][on?'on':'off']=pixels;
      await sharp(pixels).jpeg({quality:93,chromaSubsampling:'4:4:4'}).toFile(path.join(output,id+(on?'':'-open')+'.jpg'));
    }
  }
  const delta=async (a,b)=>{
    const [im,ref]=await Promise.all([a,b].map(p=>sharp(p).removeAlpha().raw().toBuffer()));
    const result={};
    for(const roi of regions){
      const [cx,cy,rx,ry]=roi.ellipse;let max=0,n=0,avg=0,changed=0;
      for(let y=Math.max(0,Math.floor((cy-ry)*720/810));y<(cy+ry)*720/810;y++)for(let x=Math.max(0,Math.floor((cx-rx)*1280/1440));x<(cx+rx)*1280/1440;x++){
        if((((x+.5)*1440/1280-cx)/rx)**2+(((y+.5)*810/720-cy)/ry)**2>1)continue;
        const i=3*(y*1280+x),d=.2126*(ref[i]-im[i])+.7152*(ref[i+1]-im[i+1])+.0722*(ref[i+2]-im[i+2]);
        max=Math.max(max,Math.abs(d));avg+=d;changed+=d>=2;n++;
      }
      result[roi.id]={n,meanLumaDrop:rounded(avg/n),maxAbs:rounded(max),changed};
    }
    return result;
  };
  report.rgbChecks={};for(const [id,p] of Object.entries(frames))report.rgbChecks[id]=await delta(p.on,p.off);
  check('Production sky and near ground are identical with terrain shading on/off',Object.values(report.rgbChecks).every(r=>r.sky.maxAbs<=1&&r.foreground.maxAbs<=1));
  check('Production valley becomes visibly shaded at both transition examples',['morning','evening'].every(k=>regions.filter(p=>p.kind==='valley').reduce((n,p)=>n+report.rgbChecks[k][p.id].changed,0)>10));
  const zeroCompare=await page.evaluate(()=>{
    const q=window.meadowDance,l=q.lighting;
    q.renderer.setDrawingBufferSize(640,360,1);
    const result={};
    for(const kind of ['skyOnly','midnight']){
      if(kind==='skyOnly')l.setMode('skyOnly');else l.setHour(0);
      l.setTerrainShadows(false);q.render();const a=q.renderer.domElement.toDataURL();
      l.setTerrainShadows(true);q.render();result[kind]=a===q.renderer.domElement.toDataURL();
    }
    return result;
  });
  report.zeroLightRGB=zeroCompare;check('Sky-only and nighttime renders are identical between the two terrain settings',Object.values(zeroCompare).every(Boolean));
  check('No browser errors',report.errors.length===0);
  console.log(JSON.stringify({leadLag:report.leadLag,demos:report.demos,centralMin:report.centralMin,zeroLightRGB:zeroCompare}));
} finally {
  await browser.close();
  await writeFile(path.join(output,'verification.json'),JSON.stringify(report)+'\n');
}
assert.ok(report.checks.length&&report.checks.every(v=>v.passed)&&!report.errors.length,'Inspect full terrain sweep at '+output);
