import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('../../',import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root,'reports/meadow-dance/diaochan-costume/geometry.json'));
await mkdir(path.dirname(output),{recursive:true});
const frames = process.env.COSTUME_FRAMES?.split(',').map(Number) ?? (process.env.COSTUME_ALL==='1' ?
  Array.from({length:745},(_,i)=>i+1) : [1,96,...Array.from({length:12},(_,i)=>349+i),439,555,579,584]);
assert.ok(frames.every(f=>Number.isFinite(f)&&1<=f&&f<=745));
const origin = process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/';
const stage=await mkdtemp(path.join(os.tmpdir(),'ss-dw8-meshes-'));
const browser=await chromium.launch({channel:'chrome'});
const costumes=process.env.COSTUME_MODE?[process.env.COSTUME_MODE]:['feitian','diaochan-dw8'];
assert.ok(costumes.every(c=>c==='feitian'||c==='diaochan-dw8'));
const assets=[];
try {
  for(const costume of costumes){
    const folder=path.join(stage,costume);
    await mkdir(folder);
    const page=await browser.newPage();
    page.on('response',response=>{
      const pathname=new URL(response.url()).pathname;
      if(pathname.includes('/cloth/diaochan-dw8/') && /\.(glb|json|bin)$/.test(pathname)){
        assets.push(response.body().then(data=>[pathname,createHash('sha256').update(data).digest('hex')]));
      }
    });
    await page.route('**/__dw8_scene__',r=>r.fulfill({contentType:'text/html',body:'<!doctype html><script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>'}));
    await page.route('**/__dw8_mesh__/*',async r=>{
      const filename=new URL(r.request().url()).pathname.split('/').pop();
      assert.match(filename,/^[\w.-]+\.bin$/);
      await writeFile(path.join(folder,filename),r.request().postDataBuffer());
      await r.fulfill({status:200,body:'ok'});
    });
    await page.goto(new URL('/__dw8_scene__',origin).href);
    const manifest=await page.evaluate(async costume=>{
      const {loadDancer}=await import('/scenes/meadow_dance/dancer.mjs');
      const T=await import('/node_modules/three/build/three.module.js');
      const d=await loadDancer({dancerHead:'eve',hairMode:'tinyNeDO',costume});
      if(d.costume!==costume)throw Error('Unexpected costume '+d.costume);
      const list=[{mesh:d.body,part:'body',name:'Aera'}];
      const original={'split-skirt':'skirt','long-ribbon':'sash',belt:'belt',bandeau:'top','dance-lining':'lining'};
      d.garment.group.traverseVisible(mesh=>{
        if(mesh.isMesh)list.push({mesh,part:mesh.userData.costumePart??original[mesh.name]??mesh.name,name:mesh.name});
      });
      const pony=d.ponytail?.mesh;
      if(pony)list.push({mesh:pony,part:'ponytail',name:pony.name});
      const region=bone=>{
        const name=bone.toLowerCase();
        const side=name.endsWith('_l')?'left':name.endsWith('_r')?'right':'center';
        if (/thigh/.test(name)) return side+'Thigh';
        if (/calf|shin/.test(name)) return side+'Calf';
        if (/foot|ball|toe/.test(name)) return side+'Foot';
        if (/upperarm/.test(name)) return side+'UpperArm';
        if (/lowerarm/.test(name)) return side+'Forearm';
        if (/hand|thumb|index|middle|ring|pinky/.test(name)) return side+'Hand';
        if (/clavicle/.test(name)) return side+'Clavicle';
        if (/spine|pelvis/.test(name)) return 'torso';
        return 'other';
      };
      const post=async(name,data)=>{
        const r=await fetch('/__dw8_mesh__/'+name+'.bin',{method:'POST',body:data});
        if(!r.ok) throw Error('Could not save '+name);
      };
      const regions=[];
      const meshInfo=[];
      for(const [i,item] of list.entries()){
        const g=item.mesh.geometry, index=g.index?.array??Uint32Array.from({length:g.attributes.position.count},(_,i)=>i);
        const start=Math.max(0,g.drawRange.start||0),end=Math.min(start+g.drawRange.count,index.length);
        const drawn=Array.from(index.subarray(start,end));
        const vertices=[...new Set(drawn)], remap=new Map(vertices.map((v,k)=>[v,k]));
        const faces=Uint32Array.from(drawn,v=>remap.get(v));
        await post('index'+i,faces.buffer);
        if(i===0){
          const joints=g.attributes.skinIndex, weights=g.attributes.skinWeight, bones=item.mesh.skeleton.bones;
          const names=bones.map(b=>region(b.name));
          const faceRegion=new Uint8Array(faces.length/3);
          for(let f=0;f<faceRegion.length;f++){
            const scores=new Map();
            for(const v of drawn.slice(3*f,3*f+3))for(let k=0;k<4;k++){
              const r=names[joints.getComponent(v,k)], w=weights.getComponent(v,k);
              scores.set(r,(scores.get(r)??0)+w);
            }
            const key=[...scores].sort((a,b)=>b[1]-a[1])[0][0];
            if(!regions.includes(key))regions.push(key);
            faceRegion[f]=regions.indexOf(key);
          }
          await post('body-regions',faceRegion.buffer);
        }
        item.vertices=vertices;
        meshInfo.push({name:item.name,part:item.part,vertices:vertices.length,triangles:faces.length/3});
      }
      const v=new T.Vector3(), points=new Float32Array(meshInfo.reduce((n,m)=>n+m.vertices*3,0));
      window.captureDw8=async frames=>{
        for(const frame of frames){
          d.apply((frame-1)*d.frameTime);
          let offset=0;
          for(const {mesh,vertices} of list)for(const i of vertices){
            mesh.getVertexPosition(i,v).applyMatrix4(mesh.matrixWorld).toArray(points,offset);offset+=3;
          }
          await post('f'+String(frame),points.buffer);
        }
      };
      return {costume,clothMode:d.clothMode,regions,meshes:meshInfo};
    },costume);
    for(let i=0;i<frames.length;i+=30)await page.evaluate(fs=>window.captureDw8(fs),frames.slice(i,i+30));
    await writeFile(path.join(folder,'meshes.json'),JSON.stringify(manifest));
    await page.close();
  }
  const costumeAssetSha256=Object.fromEntries(await Promise.all(assets));
  const garmentSha256=Object.entries(costumeAssetSha256).find(([p])=>p.endsWith('/garments.glb'))?.[1];
  if(costumes.includes('diaochan-dw8')) assert.ok(garmentSha256);
  await writeFile(path.join(stage,'run.json'),JSON.stringify({origin,frames,costumes,costumeAssetSha256,garmentSha256}));
  execFileSync('blender',['-b','-P',path.join(root,'tools/scene-generation/measure-diaochan-costume.py'),'--',stage,output],{stdio:'inherit'});
} finally {
  await browser.close();
  await rm(stage,{recursive:true});
}
