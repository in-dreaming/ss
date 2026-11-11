import { chromium } from 'playwright-core';
import sharp from 'sharp';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={errors:[],shots:{},diffs:{}};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 p.on('pageerror',e=>R.errors.push(String(e)));
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 const settle=async(n)=>{const s=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,s+n,{timeout:60000});};
 // captureImage() = raw canvas toDataURL, no HUD overlay
 const cap=async(name)=>{const url=await p.evaluate(()=>window.__P2_RUNTIME.captureImage());const buf=Buffer.from(url.split(',')[1],'base64');await sharp(buf).png().toFile(`reports/p2/captures/_review-runtime-canvas-${name}.png`);return sharp(buf).raw().toBuffer({resolveWithObject:true});};
 const seq=['hard','pcf','pcss','hard2','pcss2'];
 const D={};
 for(const mode of seq){
   const m=mode.replace(/2$/,'');
   await p.evaluate((v)=>{const a=window.__P2_RUNTIME,c=a.getConfig();a.setConfig({...c,inputMode:'presentation',lighting:{...c.lighting,shadowMaps:true,shadowFilter:v,environmentDiffuse:false,environmentSpecular:false},reflection:{...c.reflection,fallback:'none'}});},m);
   await settle(14);
   D[mode]=await cap(mode);
   let sum=0;const px=D[mode].info.width*D[mode].info.height;const ch=D[mode].info.channels;
   for(let i=0;i<D[mode].data.length;i+=ch)sum+=(D[mode].data[i]+D[mode].data[i+1]+D[mode].data[i+2])/3;
   R.shots[mode]=Math.round(sum/px*100)/100;
 }
 const diff=async(a,c)=>{const x=D[a],y=D[c];const px=x.info.width*x.info.height,ch=x.info.channels;let sum=0,changed=0;for(let i=0;i<px;i++){const q=i*ch;const d=Math.abs((x.data[q]+x.data[q+1]+x.data[q+2])-(y.data[q]+y.data[q+1]+y.data[q+2]));sum+=d;if(d>6)changed++;}return{meanAbsDelta:Math.round(sum/px*1000)/1000,changedFraction:Math.round(changed/px*100000)/100000};};
 for(const [a,c] of [['hard','pcf'],['hard','pcss'],['pcf','pcss'],['hard','hard2'],['pcss','pcss2'],['hard','pcss2']])R.diffs[`${a}-vs-${c}`]=await diff(a,c);
}catch(e){R.errors.push(String(e.stack??e));}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
