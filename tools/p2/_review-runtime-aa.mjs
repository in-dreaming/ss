import { chromium } from 'playwright-core';
import sharp from 'sharp';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],gbuffer:{},canvas:{},diffs:{}};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 await p.evaluate(()=>{const a=window.__P2_RUNTIME,c=a.getConfig();a.setConfig({...c,inputMode:'presentation',lighting:{...c.lighting,environmentDiffuse:false,environmentSpecular:false},reflection:{...c.reflection,fallback:'none'}});});
 const settle=async(n)=>{const s=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,s+n,{timeout:60000});};
 const cap=async(name)=>{const url=await p.evaluate(()=>window.__P2_RUNTIME.captureImage());const buf=Buffer.from(url.split(',')[1],'base64');return sharp(buf).raw().toBuffer({resolveWithObject:true});};
 const diff=async(x,y)=>{const px=x.info.width*x.info.height,ch=x.info.channels;let sum=0,changed=0;for(let i=0;i<px;i++){const q=i*ch;const d=Math.abs((x.data[q]+x.data[q+1]+x.data[q+2])-(y.data[q]+y.data[q+1]+y.data[q+2]));sum+=d;if(d>6)changed++;}return{meanAbsDelta:Math.round(sum/px*1000)/1000,changedFraction:Math.round(changed/px*100000)/100000};};
 const D={},G={};
 for(const m of ['off','msaa4','fxaa','msaa4+fxaa']){
   await p.evaluate(v=>window.__P2_RUNTIME.setAntialiasing(v),m);
   await settle(14);
   const key=m.replace('+','_');
   D[key]=await cap(key);
   G[key]=await p.evaluate(()=>window.__P2_RUNTIME.readSignalStats('GBuffer'));
   R.gbuffer[key]=G[key].mean;
   R.canvas[key]=await p.evaluate(()=>window.__P2_RUNTIME.status().antialiasing);
 }
 for(const [a,c] of [['off','msaa4'],['off','fxaa'],['msaa4','msaa4_fxaa'],['fxaa','msaa4_fxaa'],['off','off']])R.diffs[`${a}-vs-${c}`]=a===c?{note:'same'}:await diff(D[a],D[c]);
 R.gbufferMeanDelta_off_msaa4=Math.max(...[0,1,2,3].map(c=>Math.abs(G.off.mean[c]-G.msaa4.mean[c])));
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
