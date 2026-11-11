import { chromium } from 'playwright-core';
import sharp from 'sharp';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],diffs:{}};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 const settle=async(n)=>{const s=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,s+n,{timeout:60000});};
 const patch=(v)=>p.evaluate((x)=>{const a=window.__P2_RUNTIME,c=a.getConfig();a.setConfig({...c,inputMode:'presentation',post:{...c.post,taa:x,exposureEV:0},lighting:{...c.lighting,environmentDiffuse:false,environmentSpecular:false},reflection:{...c.reflection,fallback:'none'}});},v);
 const cap=async(name)=>{const url=await p.evaluate(()=>window.__P2_RUNTIME.captureImage());const buf=Buffer.from(url.split(',')[1],'base64');return sharp(buf).raw().toBuffer({resolveWithObject:true});};
 const diff=async(x,y)=>{const px=x.info.width*x.info.height,ch=x.info.channels;let sum=0,changed=0;for(let i=0;i<px;i++){const q=i*ch;const d=Math.abs((x.data[q]+x.data[q+1]+x.data[q+2])-(y.data[q]+y.data[q+1]+y.data[q+2]));sum+=d;if(d>6)changed++;}return{meanAbsDelta:Math.round(sum/px*1000)/1000,changedFraction:Math.round(changed/px*100000)/100000};};
 const D={};
 // static camera
 for(const [k,v] of [['on',true],['off',false],['on2',true]]){
   await patch(v);await settle(14);D[k]=await cap(k);
 }
 R.diffs['static on-vs-off']=await diff(D.on,D.off);
 R.diffs['static on-vs-on2']=await diff(D.on,D.on2);
 // moving camera (scripted): settle by EVEN frame counts to keep parity
 await p.evaluate(()=>window.__P2_RUNTIME.setInputMode('scripted'));await settle(8);
 for(const [k,v] of [['mon',true],['moff',false]]){
   await patch(v);await settle(14);D[k]=await cap(k);
 }
 R.diffs['motion on-vs-off']=await diff(D.mon,D.moff);
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
