import { chromium } from 'playwright-core';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],samples:[]};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('replay'));
 const frame=()=>p.evaluate(async()=>{const s=window.__P2_RUNTIME.status();let v=null;try{v=await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');}catch(e){v={error:String(e)};}return{frameIndex:s.frameIndex,camera:s.camera.position,velMean:v.mean,velMax:v.max};});
 // sample consecutive frames
 for(let i=0;i<6;i++){
   const f0=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
   await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,f0+1,{timeout:60000});
   R.samples.push(await frame());
 }
 // jump near the authored camera cut at replay frame 300 via runBenchmark
 await p.evaluate(async()=>{await window.__P2_RUNTIME.runBenchmark('C',300);});
 const f1=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
 R.afterBenchmarkFrame=f1;
 R.afterBenchmark=await frame();
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
