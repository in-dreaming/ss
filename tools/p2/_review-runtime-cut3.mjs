import { chromium } from 'playwright-core';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],steps:[]};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('replay'));
 await p.evaluate(()=>window.__P2_RUNTIME.setPaused(true));
 const read=async(label)=>R.steps.push(await p.evaluate(async(l)=>{
   const s=window.__P2_RUNTIME.status();
   const v=await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');
   return{label:l,frameIndex:s.frameIndex,cam:s.camera.position,velMean:v.mean,velMax:v.max};
 },label));
 const f0=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
 R.start=f0;
 // land exactly on replay frame 299 (last rendered index = target-1)
 await p.evaluate(async(n)=>{await window.__P2_RUNTIME.runBenchmark('C',n);},299-f0);
 await read('after-render-299');
 // render frame 300 (the authored cut) and read immediately
 await p.evaluate(async()=>{await window.__P2_RUNTIME.runBenchmark('C',1);});
 await read('after-render-300-cut');
 await p.evaluate(async()=>{await window.__P2_RUNTIME.runBenchmark('C',1);});
 await read('after-render-301');
 await p.evaluate(async()=>{await window.__P2_RUNTIME.runBenchmark('C',1);});
 await read('after-render-302');
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
