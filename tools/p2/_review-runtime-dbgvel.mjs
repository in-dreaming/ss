import { chromium } from 'playwright-core';
import sharp from 'sharp';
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
 const cap=async()=>{const url=await p.evaluate(()=>window.__P2_RUNTIME.captureImage());const buf=Buffer.from(url.split(',')[1],'base64');const {data,info}=await sharp(buf).raw().toBuffer({resolveWithObject:true});let sum=0,sq=0,nz=0;const px=info.width*info.height;for(let i=0;i<data.length;i+=info.channels){const l=(data[i]+data[i+1]+data[i+2])/3;sum+=l;sq+=l*l;if(l>4)nz++;}const mean=sum/px;return{mean:Math.round(mean*100)/100,stddev:Math.round(Math.sqrt(Math.max(0,sq/px-mean*mean))*100)/100,nonBlackFraction:Math.round(nz/px*1000)/1000};};
 const readVel=async()=>p.evaluate(async()=>{const v=await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');return{mean:v.mean,min:v.min,max:v.max};});
 // fully static live camera: let damping settle
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('live'));
 await settle(40);
 R.cases['static-live']={vel:await readVel()};
 for(const [name,sig] of [['dbg-null',null],['dbg-VelocityBuffer','VelocityBuffer'],['dbg-DirectDiffuse','DirectDiffuseIrradiance'],['dbg-AOFilteredDepth','AOFilteredDepth']]){
   await p.evaluate(s=>window.__P2_RUNTIME.setDebugSignal(s),sig);
   await settle(4);
   R.cases[name]={vel:await readVel(),canvas:await cap()};
 }
 await p.evaluate(()=>window.__P2_RUNTIME.setDebugSignal(null));
 // now force motion via scripted and re-check debug view + RT
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('scripted'));
 await settle(14);
 await p.evaluate(()=>window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'));
 await settle(4);
 R.cases['scripted-dbg-VelocityBuffer']={vel:await readVel(),canvas:await cap()};
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
