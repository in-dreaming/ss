import { writeFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],cases:{}};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 const settle=async(n)=>{const s=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,s+n,{timeout:60000});};
 const read=async()=>p.evaluate(async()=>{const o={};for(const s of ['VelocityBuffer','TransparentAccum','FinalHDR','History']){try{o[s]=await window.__P2_RUNTIME.readSignalStats(s);}catch(e){o[s]={error:String(e)};}}return o;});
 for(const mode of ['live','scripted','replay']){
   await p.evaluate(m=>window.__P2_RUNTIME.setInputMode(m),mode);
   await settle(10);
   R.cases[mode]=await read();
 }
 // AA sampleCount observable via public surface? (for claims-audit)
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('live'));
 R.aaState={};
 for(const m of ['off','msaa4']){await p.evaluate(v=>window.__P2_RUNTIME.setAntialiasing(v),m);await settle(6);R.aaState[m]=await p.evaluate(()=>window.__P2_RUNTIME.status().antialiasing.msaaSamples);}
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
await writeFile('tools/p2/_review-runtime-signals.json',JSON.stringify(R,null,2));
console.log(JSON.stringify(R,null,2));
