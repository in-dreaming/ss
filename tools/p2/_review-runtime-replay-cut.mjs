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
 // advance close to replay frame 299 (cut at 300) via fast synchronous benchmark
 const start=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
 await p.evaluate(async(n)=>{await window.__P2_RUNTIME.runBenchmark('C',n);},Math.max(0,297-start));
 const at=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
 R.advancedTo=at;
 await p.evaluate(()=>window.__P2_RUNTIME.setPaused(true));
 for(let i=0;i<7;i++){
   const f=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
   await p.evaluate(()=>window.__P2_RUNTIME.stepFrame());
   await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,f+1,{timeout:60000});
   R.steps.push(await p.evaluate(async()=>{const s=window.__P2_RUNTIME.status();const v=await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');return{frameIndex:s.frameIndex,cam:s.camera.position,velMean:v.mean,velMax:v.max};}));
 }
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
