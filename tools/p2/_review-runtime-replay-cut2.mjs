import { chromium } from 'playwright-core';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],reads:[]};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_Runtime===undefined||window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('replay'));
 await p.evaluate(()=>window.__P2_RUNTIME.setPaused(true));
 // runBenchmark renders synchronously; paused stays true after restore => no rAF overwrite
 for(const target of [298,299,300,301,302]){
   const cur=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);
   const n=target-cur;
   if(n>0)await p.evaluate(async(k)=>{await window.__P2_RUNTIME.runBenchmark('C',k);},n);
   R.reads.push(await p.evaluate(async()=>{const s=window.__P2_RUNTIME.status();const v=await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');return{frameIndex:s.frameIndex,cam:s.camera.position,velMean:v.mean,velMax:v.max};}));
 }
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
