async function read(name,kind='json'){
 const url=new URL(name,import.meta.url);
 if(url.protocol==='file:'&&typeof process!=='undefined'&&process.versions?.node){
  const {readFile}=await import('node:fs/promises');const b=await readFile(url);return kind==='json'?JSON.parse(b.toString()):b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
 }
 const r=await fetch(url);if(!r.ok)throw Error('Cannot load '+url.pathname+' '+r.status);return kind==='json'?r.json():r.arrayBuffer();
}
export async function createGarment(T,actor,clothScene=null,{loadHighRes=Boolean(clothScene)}={}){
 const s=await read('proxy.json'), byName=new Map();actor.traverse(o=>{if(o.isBone)byName.set(o.name,o);});
 const bones=s.bones.map(n=>byName.get(n));if(bones.some(b=>!b))throw Error('Aera skeleton missing a fitted clothing joint');
 const saved=[];for(const [key,q] of Object.entries(s.fit)){const b=byName.get(key);saved.push([b,b.quaternion.clone()]);b.quaternion.fromArray(q);}
 actor.updateWorldMatrix(true,true);const inv=bones.map(b=>b.matrixWorld.clone().invert());
 for(const [b,q] of saved)b.quaternion.copy(q);actor.updateWorldMatrix(true,true);
 const proxy={rest:Float32Array.from(s.rest),indices:Uint32Array.from(s.indices),pins:Uint8Array.from(s.pins),regions:s.regions,joints:Uint8Array.from(s.joints),weights:Uint8Array.from(s.weights),sections:s.sections,layout:s.layout};
 const palette=new Float64Array(16*bones.length),m4=new T.Matrix4();
 function sampleTargets(out=new Float32Array(proxy.rest.length)){
  actor.updateWorldMatrix(true,true);for(let i=0;i<bones.length;i++)m4.multiplyMatrices(bones[i].matrixWorld,inv[i]).toArray(palette,16*i);
  const q=proxy.rest,j=proxy.joints,w=proxy.weights;
  for(let i=0,k=0,h=0;k<q.length;i++,k+=3,h+=4){const x=q[k],y=q[k+1],z=q[k+2];let X=0,Y=0,Z=0;
   for(let l=0;l<4;l++){if(!w[h+l])break;const a=w[h+l]/255,b=16*j[h+l];X+=(palette[b]*x+palette[b+4]*y+palette[b+8]*z+palette[b+12])*a;Y+=(palette[b+1]*x+palette[b+5]*y+palette[b+9]*z+palette[b+13])*a;Z+=(palette[b+2]*x+palette[b+6]*y+palette[b+10]*z+palette[b+14])*a;}
   out[k]=X;out[k+1]=Y;out[k+2]=Z;
  }return out;
 }
 const group=new T.Group();group.name='Aera_Feitian_wardrobe';
 if(!loadHighRes)return {group,proxy,sampleTargets,apply(){},dispose(){}};
 const {buildRenderParts}=await import('./render.mjs');const render=await buildRenderParts(T,actor,clothScene,group,read,proxy);const initial=sampleTargets();render.apply(initial,initial);return {group,proxy,sampleTargets,...render};
}

