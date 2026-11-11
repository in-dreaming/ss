import { chromium } from 'playwright-core';
import sharp from 'sharp';
const CHROME='C:/Program Files/Google/Chrome/Application/chrome.exe';
const b=await chromium.launch({executablePath:CHROME,headless:true,args:['--enable-unsafe-webgpu','--no-sandbox']});
const R={};
try{
 const p=await b.newPage({viewport:{width:900,height:520},deviceScaleFactor:1});
 await p.goto('http://127.0.0.1:5189/',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().phase==='ready',undefined,{timeout:180000});
 await p.waitForFunction(()=>window.__P2_RUNTIME?.status().frameIndex>=8,undefined,{timeout:120000});
 await p.evaluate(()=>{const a=window.__P2_RUNTIME,c=a.getConfig();a.setConfig({...c,inputMode:'presentation',lighting:{...c.lighting,shadowMaps:true,shadowFilter:'hard',environmentDiffuse:false,environmentSpecular:false},reflection:{...c.reflection,fallback:'none'}});});
 const settle=async(n)=>{const s=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);await p.waitForFunction(x=>window.__P2_RUNTIME.status().frameIndex>=x,s+n,{timeout:60000});};
 const files=[];
 for(let i=0;i<4;i++){await settle(8);const f=`reports/p2/captures/_review-runtime-noise-${i}.png`;await p.locator('#viewport canvas').screenshot({path:f});files.push(f);R['frame'+i]=await p.evaluate(()=>window.__P2_RUNTIME.status().frameIndex);}
 const diff=async(a,c)=>{const[x,y]=await Promise.all([sharp(a).raw().toBuffer({resolveWithObject:true}),sharp(c).raw().toBuffer({resolveWithObject:true})]);const px=x.info.width*x.info.height,ch=x.info.channels;let sum=0,changed=0;for(let i=0;i<px;i++){const q=i*ch;const d=Math.abs((x.data[q]+x.data[q+1]+x.data[q+2])-(y.data[q]+y.data[q+1]+y.data[q+2]));sum+=d;if(d>6)changed++;}return{meanAbsDelta:Math.round(sum/px*1000)/1000,changedFraction:Math.round(changed/px*100000)/100000};};
 for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)R[`d${i}${j}`]=await diff(files[i],files[j]);
}catch(e){R.error=String(e);}finally{await b.close();}
console.log(JSON.stringify(R,null,2));
