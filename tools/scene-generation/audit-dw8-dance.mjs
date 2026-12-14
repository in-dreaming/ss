// Capture the fitted garment through the same Three.js skinning as the pass.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { chromium } from 'playwright-core';

const directory = path.resolve(process.argv[2] ?? path.join(os.tmpdir(),'ss-dw8-fit'));
const origin = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/').origin;
const source = 'assets/character/cloth/diaochan-dw8/garments.glb';
const assetHash = createHash('sha256').update(await readFile(source)).digest('hex');
const priority = [96,...Array.from({length:12},(_,i)=>349+i),439,579,1,115,493,745];
const frames = process.env.DW8_FRAMES ? process.env.DW8_FRAMES.split(',').map(Number) :
  [...new Set([...priority,...Array.from({length:745},(_,i)=>i+1)])];
await mkdir(directory,{recursive:true});
const browser = await chromium.launch({channel:'chrome'});
try {
  const page = await browser.newPage();
  await page.route(origin+'/dw8-audit',route=>route.fulfill({contentType:'text/html',body:
    '<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>'}));
  await page.route(origin+'/dw8-readback/*',async route => {
    const filename = new URL(route.request().url()).pathname.split('/').pop();
    assert.match(filename,/^(f\d+(?:_\d+)?|t\d+|legfaces)\.bin$/);
    await writeFile(path.join(directory,filename),route.request().postDataBuffer());
    await route.fulfill({status:204});
  });
  await page.goto(origin+'/dw8-audit');
  const metadata = await page.evaluate(async (costumeContact) => {
    const T = await import('three');
    const {loadDancer} = await import('/scenes/meadow_dance/dancer.mjs');
    const dancer = await loadDancer({costume:'diaochan-dw8',dancerHead:'eve',costumeContact});
    const meshes = [dancer.body];
    dancer.garment.group.traverseVisible(mesh=>{if(mesh.isMesh)meshes.push(mesh);});
    const send = (name,array) => fetch('/dw8-readback/'+name+'.bin',{method:'POST',body:array.buffer});
    const records = [];
    const active = [];
    let all = 0;
    for (const [j,mesh] of meshes.entries()) {
      const geometry = mesh.geometry;
      const attributes = geometry.attributes;
      const count = attributes.position.count;
      const index = geometry.index?.array ?? Array.from({length:count},(_,i)=>i);
      const vertices = [...new Set(index)], map = new Map(vertices.map((v,i)=>[v,i]));
      await send('t'+j,Uint32Array.from(index,i=>map.get(i)));
      if (j === 0) {
        const leg = new Float32Array(count);
        for (const v of vertices) for (let k=0;k<4;k++) {
          const bone = mesh.skeleton.bones[attributes.skinIndex.getComponent(v,k)].name;
          if (/^(thigh|calf|foot|ball|toe|ankle)/i.test(bone)) leg[v]+=attributes.skinWeight.getComponent(v,k);
        }
        const legFaces = Uint8Array.from({length:index.length/3},(_,i)=>
          (leg[index[3*i]]+leg[index[3*i+1]]+leg[index[3*i+2]]) / 3 > .5);
        await send('legfaces',legFaces);
      }
      records.push({name:mesh.name,kind:j===0?'body':mesh.userData.costumePart,vertices:vertices.length,triangles:index.length/3});
      active.push(vertices);
      all += vertices.length;
    }
    const point = new T.Vector3(), xyz = new Float32Array(3*all);
    window.capture = async frame => {
      dancer.apply((frame-1)*dancer.frameTime);
      let offset = 0;
      for (const [j,mesh] of meshes.entries()) for (const v of active[j]) {
        mesh.getVertexPosition(v,point).applyMatrix4(mesh.matrixWorld).toArray(xyz,offset);
        offset += 3;
      }
      await send('f'+String(frame).replace('.','_'),xyz);
    };
    return {costume:dancer.costume,clothMode:dancer.clothMode,contactHash:dancer.skirtContact?.sha256,
      frames:dancer.frameCount,frameTime:dancer.frameTime,meshes:records};
  },process.env.DW8_RAW !== '1');
  assert.equal(metadata.frames,745);
  assert.ok(metadata.meshes.some(m=>m.kind==='skirt'));
  await writeFile(path.join(directory,'meta.json'),JSON.stringify({...metadata,assetHash},null,2));
  for(let i=0;i<frames.length;i+=20) await page.evaluate(async batch=>{
    for(const frame of batch) await window.capture(frame);
  },frames.slice(i,i+20));
  assert.equal(createHash('sha256').update(await readFile(source)).digest('hex'),assetHash);
  console.log(`Captured ${frames.length} frames with ${metadata.meshes.length-1} costume meshes at ${directory}`);
} finally { await browser.close(); }
