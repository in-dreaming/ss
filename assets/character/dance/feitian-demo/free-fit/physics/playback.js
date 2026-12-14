import {loadClothCache as loadCache} from '../../physics/playback.js';
export async function loadClothCache(base=new URL('./',import.meta.url)) {
  const c=await loadCache(base);
  if(c.fixture||c.model!=='tiny_nedo_v3_w32'||!c.v3Active||!c.regions.includes('skirt')||!c.regions.includes('ribbon')) throw Error('Wrong Feitian skirt/ribbon cache');
  const guide=c.beltGuide;
 if(guide){
  const stride=3*guide.vertexCount, r=await fetch(new URL(guide.file,base));if(!r.ok)throw Error('Missing fitted waistband track');const buf=await r.arrayBuffer();
  if(!Number.isInteger(stride)||guide.vertexCount!==66||buf.byteLength!==2*stride*c.frameCount)throw Error('Invalid fitted waistband track');
  if(guide.sha256){const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buf)),x=>x.toString(16).padStart(2,'0')).join('');if(digest!==guide.sha256)throw Error('Waistband track checksum mismatch');}
  const values=new Int16Array(buf),out=new Float32Array(stride);
  c.sampleBelt=(time,targets)=>{const f=Math.max(0,Math.min(c.frameCount-1,time/c.frameTime)),a=Math.floor(f),b=Math.min(a+1,c.frameCount-1),w=f-a;
   for(let k=0;k<stride;k++)out[k]=targets[k]+(values[a*stride+k]*(1-w)+values[b*stride+k]*w)*c.metresPerUnit;
   return out;
  };
 }
 return c;
}
