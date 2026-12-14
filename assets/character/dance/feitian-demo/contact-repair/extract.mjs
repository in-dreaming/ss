import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {loadFeitian} from '../motion/player.js';
import {loadClothCache} from '../physics/playback.js';
import {createGarment} from '../garment/garment.mjs';
import {createContactFinish} from '../contact-finish/contact.mjs';
const u=s=>new URL(s,import.meta.url),bin=async s=>(await fetch(u(s))).arrayBuffer(),json=async s=>(await fetch(u(s))).json();
function base64(a){const b=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);let s='';for(let i=0;i<b.length;i+=24576)s+=String.fromCharCode(...b.subarray(i,i+24576));return btoa(s);}
export async function setup(){
 const l=new GLTFLoader(),[a,c,cache,map,buf]=await Promise.all([l.loadAsync(u('../../../body/metahuman_hanfu/hanfu-dancer.glb').href),l.loadAsync(u('../../../cloth/tang_dynasty_chest-high_hanfu.glb').href),loadClothCache(),json('../garment/transfer.json'),bin('../garment/transfer.bin')]);
 const scene=new T.Scene(),fit=new T.Group(),actor=a.scene;fit.scale.setScalar(.9511874053791936);fit.position.set(-.00142,.003134,-.028837);scene.add(fit);fit.add(actor);scene.updateMatrixWorld(true);
 const g=await createGarment(T,actor,c.scene);scene.add(g.group);const finish=await createContactFinish(T,actor,g),motion=await loadFeitian(actor);
 const guide=new Float32Array(g.proxy.rest.length),sim=guide.slice(),parts=[],weld=new Map(),adj=[],classes=[],refGroup=[],rings=5;
 let total=0;
 // Expand the three audited source partitions through shared topology. Coincident UV-seam
 // vertices share one graph node in this expansion, but retain their independent render IDs.
 for(const m of g.group.children){
   const meta=map[m.name],rest=new Float32Array(buf,meta.rest,3*meta.n),reg=new Uint8Array(buf,meta.audit,meta.n);
   const remap=new Int32Array(meta.n);for(let i=0;i<meta.n;i++){const k=i*3,key=Math.round(rest[k]*1e5)+','+Math.round(rest[k+1]*1e5)+','+Math.round(rest[k+2]*1e5);let wi=weld.get(key);
     if(wi===undefined){wi=adj.length;weld.set(key,wi);adj.push(new Set());classes.push(0);}remap[i]=wi;if(reg[i])classes[wi]|=1<<reg[i];}
   const ix=m.geometry.index.array;for(let i=0;i<ix.length;i+=3){const x=remap[ix[i]],y=remap[ix[i+1]],z=remap[ix[i+2]];adj[x].add(y).add(z);adj[y].add(z).add(x);adj[z].add(x).add(y);}
   parts.push({m,reg,rest,remap,ix});}
 const distance=new Int16Array(adj.length).fill(-1),queue=[];for(let i=0;i<adj.length;i++)if(classes[i]){queue.push(i);distance[i]=0;}
 for(let h=0;h<queue.length;h++){const a=queue[h],nd=distance[a]+1;if(nd>rings)continue;for(const j of adj[a])if(distance[j]<0){distance[j]=nd;queue.push(j);}}
 const tags=[],rest=[],tris=[],nodes=[],expanded=[];
 for(const p of parts){const original=[],lookup=new Int32Array(p.remap.length).fill(-1);
   for(let j=0;j<lookup.length;j++)if(distance[p.remap[j]]!==-1){const id=total++;original.push(j);lookup[j]=id;const k=j*3;rest.push(p.rest[k],p.rest[k+1],p.rest[k+2]);tags.push(p.reg[j]);expanded.push(distance[p.remap[j]]);}
   if(!original.length)continue;for(let j=0;j<p.ix.length;j+=3){const a=lookup[p.ix[j]],b=lookup[p.ix[j+1]],c=lookup[p.ix[j+2]];if(a>=0&&b>=0&&c>=0)tris.push(a,b,c);}
   nodes.push({name:p.m.name,vertices:original});refGroup.push([p.m.geometry.attributes.position.array,original]);}
 const pos=new Float32Array(total*3),step=motion.duration/(motion.frameCount-1);
 function applyRaw(seconds){motion.apply(seconds);actor.updateWorldMatrix(true,true);g.sampleTargets(guide);cache.apply(seconds,guide,sim);g.apply(guide,sim);}
 function applyBase(seconds){applyRaw(seconds);finish.apply();}
 function positions(){let n=0;
   for(const [p,indices] of refGroup)for(const j of indices){const k=j*3;pos[n++]=p[k];pos[n++]=p[k+1];pos[n++]=p[k+2];}return base64(pos);}
 function get(frame){applyBase(frame*step);return positions();}
 return {get,positions,applyBase,applyRaw,g,scene,T,meta:{frameCount:motion.frameCount,frameTime:step,N:total,nodes,regions:['transition','band','leftSleeve','rightSleeve'],rings},
   staticData:{rest:base64(new Float32Array(rest)),region:base64(new Uint8Array(tags)),distance:base64(new Uint8Array(expanded)),triangles:base64(new Uint32Array(tris))}};
}
