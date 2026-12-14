import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {loadFeitian} from '../../motion/player.js';
import {createGarment} from '../garment/garment.mjs';
import {loadClothCache} from './playback.js';
import {createContactGuides} from './contact-guides.js';
const url=s=>new URL(s,import.meta.url).href;
export async function grab(){
 const actor=(await new GLTFLoader().loadAsync(url('../../../../body/metahuman_hanfu/hanfu-dancer.glb'))).scene,basis=new T.Group();basis.position.set(-.00142,.003134,-.028837);basis.scale.setScalar(.9511874053791936);basis.add(actor);basis.updateMatrixWorld(true);
 const g=await createGarment(T,actor),m=await loadFeitian(actor),c=await loadClothCache(),e=createContactGuides(T,actor,g.proxy,(await (await fetch(url('../garment/proxy.json'))).json()).fit),n=c.vertexCount,k=n*3,target=new Float32Array(k),sol=new Float32Array(k),out=new Float32Array(k*3*5);
 const base64=a=>{let s='',b=new Uint8Array(a.buffer,0,a.byteLength);for(let i=0;i<b.length;i+=15000)s+=String.fromCharCode(...b.subarray(i,i+15000));return btoa(s)};
 for(let f=0;f<m.frameCount;f++){const t=f*c.frameTime;m.apply(t);basis.updateMatrixWorld(true);g.sampleTargets(target);c.apply(t,target,sol);const off=(f%5)*k*3;out.set(target,off);out.set(e.evaluate(target).target,off+k);out.set(sol,off+2*k);if(f%5===4||f===m.frameCount-1)await window.chunk(base64(out.subarray(0,off+3*k)));}return c.sha256;
}
