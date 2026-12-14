import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { chromium } from 'playwright-core';

// Capture the actual renderer inputs. Large temporary posed meshes stay outside the reports directory.
const [mode = 'rigid', tmp = path.join(os.tmpdir(), 'ss-eve-ponytail-qa')] = process.argv.slice(2);
assert.ok(['rigid', 'tinyNeDO'].includes(mode));
const variant = mode==='tinyNeDO' ? (process.env.PONY_VARIANT ?? mode) : mode;
assert.match(variant,/^[a-zA-Z0-9-]+$/);
const stage = path.resolve(tmp, variant);
const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/');
await mkdir(stage, { recursive: true });
const priority = [...Array.from({length:12}, (_,i)=>349+i), 439,579,584,49,73,493,1,745];
const frames = process.env.PONY_FRAMES ? process.env.PONY_FRAMES.split(',').map(Number)
  : [...new Set([...priority, ...Array.from({length:745}, (_,i)=>i+1)])];
const browser = await chromium.launch({channel:'chrome'});
try {
  const page = await browser.newPage();
  if (mode==='tinyNeDO' && process.env.PONY_CACHE_DIR) {
    const candidate=path.resolve(process.env.PONY_CACHE_DIR);
    const manifest=JSON.parse(await readFile(path.join(candidate,'cache.json'),'utf8'));
    assert.equal(path.basename(manifest.file),manifest.file);
    const files=['cache.json',manifest.file,...(manifest.midpoints?[manifest.midpoints.file]:[])];
    for(const file of files)assert.equal(path.basename(file),file);
    for(const file of files)await page.route(url=>url.pathname.endsWith('/ponytail/'+file),route=>route.fulfill({
      path:path.join(candidate,file),contentType:file==='cache.json'?'application/json':'application/octet-stream'}));
  }
  await page.route('**/__pony_audit__/*', async route => {
    const file = new URL(route.request().url()).pathname.split('/').pop();
    assert.match(file, /^[\w-]+\.(?:bin|json)$/);
    await writeFile(path.join(stage,file), route.request().postDataBuffer());
    await route.fulfill({status:200, body:'ok'});
  });
  await page.route('**/__pony_scene__', route => route.fulfill({contentType:'text/html',
    body:'<!doctype html><script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>'}));
  await page.goto(new URL('/__pony_scene__',url).href);
  const meshes = await page.evaluate(async mode => {
    const {loadDancer} = await import('/scenes/meadow_dance/dancer.mjs');
    const T = await import('/node_modules/three/build/three.module.js');
    const dancer = await loadDancer({dancerHead:'eve', hairMode:mode});
    if (mode !== 'rigid' && dancer.hairMode !== mode) throw Error('Dynamic cache was not mounted');
    const named = new Map();
    dancer.group.traverseVisible(mesh => {
      if (!mesh.isMesh) return;
      const id = ({'Body skin':'body', 'Face skin':'collar', 'EVE neck transition':'neck-seam', 'EVE skin':'head'})[mesh.material.name] ?? mesh.name;
      if (['EVE_ponytail','bandeau','belt','split-skirt','long-ribbon','dance-lining','body','collar','neck-seam','head'].includes(id)) named.set(id,mesh);
    });
    const ids = ['EVE_ponytail','long-ribbon','split-skirt','body','collar','neck-seam','head','bandeau','belt','dance-lining'];
    const post = async (name, body) => {
      const response = await fetch('/__pony_audit__/'+name,{method:'POST',body});
      if(!response.ok)throw Error('Failed to write '+name);
    };
    const meshes = [];
    for (const id of ids) {
      const mesh = named.get(id);
      if (!mesh) throw Error('Missing renderer mesh '+id);
      const g = mesh.geometry;
      const indices = g.index?.array ?? Uint32Array.from({length:g.attributes.position.count},(_,i)=>i);
      // Preserve the original ponytail vertex indices to match the binding diagnostics.
      const vertices = id==='EVE_ponytail' ? Array.from({length:g.attributes.position.count},(_,i)=>i) : [...new Set(indices)];
      const remap = new Map(vertices.map((v,i)=>[v,i]));
      const faces = Uint32Array.from(indices,v=>remap.get(v));
      if(mode==='rigid')await post(id+'.bin',faces.buffer);
      if(id==='EVE_ponytail' && mode==='tinyNeDO'){
        await post('stations.bin',Float32Array.from(vertices,v=>dancer.ponytail.stationAtVertex(v)).buffer);
      }
      meshes.push({id,mesh,vertices,count:vertices.length,triangles:faces.length/3});
    }
    const v = new T.Vector3();
    const selected = mode==='rigid' ? meshes : meshes.slice(0,1);
    const count = selected.reduce((s,m)=>s+m.count,0);
    const points = new Float32Array(3*count);
    window.capturePony = async frames => {
      for (const frame of frames) {
        dancer.apply((frame-1)*dancer.frameTime);
        let p=0;
        for (const {mesh,vertices} of selected) {
          for (const vertex of vertices) {
            mesh.getVertexPosition(vertex,v).applyMatrix4(mesh.matrixWorld).toArray(points,p);
            p+=3;
          }
        }
        await post('f'+String(frame).replace('.','_')+'.bin',points.buffer);
      }
    };
    let cacheSha256, midpointsSha256;
    if (mode==='tinyNeDO') {
      const base='/assets/character/body/eve-screen-test/ponytail/';
      const manifest=await fetch(base+'cache.json').then(r=>r.json());
      const binary=await fetch(base+manifest.file).then(r=>r.arrayBuffer());
      cacheSha256=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',binary)),v=>v.toString(16).padStart(2,'0')).join('');
      if (manifest.midpoints) {
        const data=await fetch(base+manifest.midpoints.file).then(r=>r.arrayBuffer());
        midpointsSha256=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),v=>v.toString(16).padStart(2,'0')).join('');
        if(midpointsSha256!==manifest.midpoints.sha256)throw Error('Half-frame stream changed during the audit');
      }
    }
    return {mode,frameCount:dancer.frameCount,frameTime:dancer.frameTime,cacheSha256,midpointsSha256,meshes:meshes.map(({id,count,triangles})=>({id,count,triangles}))};
  },mode);
  if(mode==='tinyNeDO'){
    const rigid = JSON.parse(await readFile(path.join(tmp,'rigid','mesh.json'),'utf8'));
    assert.deepEqual(meshes.meshes, rigid.meshes);
  }
  await writeFile(path.join(stage,'mesh.json'),JSON.stringify(meshes,null,2));
  for(let begin=0;begin<frames.length;begin+=20){
    await page.evaluate(frames=>window.capturePony(frames),frames.slice(begin,begin+20));
    if(begin===0 || (begin+20)%100===0) console.log(`${mode} ${Math.min(begin+20,frames.length)}/${frames.length}`);
  }
  console.log('Finished '+stage);
} finally { await browser.close(); }
