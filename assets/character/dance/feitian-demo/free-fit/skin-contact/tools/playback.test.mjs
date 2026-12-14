/* Sparse interpolation, transformed meshes and fail-closed bindings. No browser or scene download needed. */
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import * as T from 'three';
import {loadSkinContact} from '../playback.mjs';
const sha=v=>createHash('sha256').update(v).digest('hex');
test('mixes signed sparse world displacements after transfer and rejects stale inputs',async()=>{
 const g=new T.BufferGeometry(),xyz=new T.BufferAttribute(new Float32Array(9),3);g.setAttribute('position',xyz);g.setIndex([0,1,2]);const m=new T.Mesh(g);m.name='split-skirt';m.scale.setScalar(2);
 const buf=Buffer.alloc(4*4+8*3);new Uint32Array(buf.buffer,buf.byteOffset,4).set([0,1,3,3]);
 new Int16Array(buf.buffer,buf.byteOffset+16,12).set([0,120,0,0,0,200,0,0,1,0,0,-50]);
 const manifest={schema:'ss-skinned-skirt/1',file:'d.bin',sha256:sha(buf),baseSha256:'test',frameTime:.5,frameCount:2,subdivisions:2,sampleCount:3,vertexCount:3,metresPerUnit:.0001,trianglesSha256:sha(Buffer.from(Uint32Array.from(g.index.array).buffer)),target:m.name};
 const orig=globalThis.fetch;try{
  globalThis.fetch=async u=>new Response(String(u).endsWith('.json')?JSON.stringify(manifest):buf);
  const base={v3Active:true,sha256:'test',frameTime:.5,frameCount:2},o=await loadSkinContact(T,m,base);
  for(const [time,dx,dz] of [[0,.006,0],[.125,.008,-.00125],[.25,.01,-.0025],[.375,.005,-.00125],[.5,0,0]]){
   xyz.array.fill(0);o.apply(time);assert.ok(Math.abs(xyz.getX(0)-dx)<1e-7);assert.ok(Math.abs(xyz.getZ(1)-dz)<1e-7);
  }
  await assert.rejects(loadSkinContact(T,m,{...base,sha256:'other'}));manifest.trianglesSha256='stale';await assert.rejects(loadSkinContact(T,m,base));
 }finally{globalThis.fetch=orig}
});
