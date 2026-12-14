import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {TinyNedoWebGPUSolver} from '../../physics/vendor/tiny-nedo/engine.js';
import {buildClothFromIndexedMesh} from '../../physics/vendor/tiny-nedo/mesh.js';
import {createContactGuides} from './contact-guides.js';
import {makeColliders,capsuleDepth} from '../../physics/colliders.js';

const url=s=>new URL(s,import.meta.url).href;
const sha=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
const toBase64=arr=>{let s='';const b=new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);for(let i=0;i<b.length;i+=20000)s+=String.fromCharCode(...b.subarray(i,i+20000));return btoa(s);};
const limits=(reg,y)=>reg==='ribbon'?[.135,.78,.968,.81]:[.035+.09*Math.min(1,Math.max(0,1.02-y)),.87,.955,.79];
async function dancer(){
 const [{createGarment},{loadFeitian}]=await Promise.all([import('../garment/garment.mjs'),import('../../motion/player.js')]);
 const actor=(await new GLTFLoader().loadAsync(url('../../../../body/metahuman_hanfu/hanfu-dancer.glb'))).scene;
 const basis=new THREE.Group();basis.position.set(-.00142,.003134,-.028837);basis.scale.setScalar(.9511874053791936);basis.add(actor);basis.updateMatrixWorld(true);
 const cloth=await createGarment(THREE,actor,null,{loadHighRes:false}),motion=await loadFeitian(actor);
 return {envelope:createContactGuides(THREE,actor,cloth.proxy,(await (await fetch(url('../garment/proxy.json'))).json()).fit),proxy:cloth.proxy,frameCount:motion.frameCount,duration:motion.duration,pose:time=>{motion.apply(time);basis.updateMatrixWorld(true);},
  targets:out=>cloth.sampleTargets(out),capsules:makeColliders(THREE,actor)};
}
function synthetic(){
 let t=0;const rest=[],indices=[],pins=[],regions=[];const n=18,k=8;for(let r=0;r<k;r++)for(let j=0;j<n;j++){
  let a=2*Math.PI*j/n;rest.push(.21*Math.cos(a),1.20-.06*r,.17*Math.sin(a));pins.push(r===0?1:0);regions.push(r===0?'band':'skirt');
  if(r<k-1){let i=r*n+j,h=r*n+(j+1)%n;indices.push(i,h,i+n,h,h+n,i+n);}}
 return {proxy:{rest:new Float32Array(rest),indices:new Uint32Array(indices),pins,regions},frameCount:30,duration:29/30,pose:s=>t=s,
 targets:out=>{for(let i=0;i<out.length;i++)out[i]=rest[i]+(i%3===0?.05*Math.sin(t*6):0);},capsules:()=>[{name:'test',a:[0,.5,0],b:[0,1.1,0],radius:.07}]};
}
export async function bake(options={}){
 const sample=options.fixture?synthetic():await dancer(), {proxy}=sample, {rest,indices,pins,regions}=proxy,N=rest.length/3;
 const frameTime=sample.duration/(sample.frameCount-1),F=Math.min(options.limit||sample.frameCount,sample.frameCount);
 if(!Number.isInteger(N)||regions.length!==N||pins.length!==N||!indices.length)throw Error('Invalid garment proxy');
 const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});if(!adapter)throw Error('No WebGPU adapter');
 const features=adapter.features.has('shader-f16')?['shader-f16']:[];
 const device=await adapter.requestDevice({requiredFeatures:features});
 const errors=[];device.addEventListener('uncapturederror',e=>errors.push(e.error.message));device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('Device lost: '+info.message);});
 device.pushErrorScope('validation');
 const mesh=buildClothFromIndexedMesh(rest,indices,{density:.24,kb:.00016,pinMask:pins,clusterSize:16});
 const xyz=new Float32Array(N*3),G0=new Float32Array(N*4),G1=new Float32Array(N*4),params=new Float32Array(N*4);
 sample.pose(0);sample.targets(xyz);const initial=sample.envelope?.evaluate(xyz).target||xyz;
 for(let i=0;i<N;i++){params.set(pins[i]?[0,1,1,0]:limits(regions[i],rest[3*i+1]),i*4);
  for(let k=0;k<3;k++){G0[4*i+k]=mesh.positions[4*i+k]=initial[3*i+k];}G0[4*i+3]=pins[i]?1:0;}
 const solver=await TinyNedoWebGPUSolver.load(device,mesh,url('../../physics/vendor/tiny-nedo'),{preferSubgroups:false});
 if(!solver.isV3)throw Error('V3 graph/weights were not activated');
 const gpuArray=a=>{const b=device.createBuffer({size:a.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});device.queue.writeBuffer(b,0,a);return b;};
 const gPrev=gpuArray(G0),gNow=gpuArray(G0),opt=gpuArray(params);
 const mod=device.createShaderModule({code:await (await fetch(url('../../physics/guides.wgsl'))).text()});
 const compilation=await mod.getCompilationInfo();for(const m of compilation.messages)console.log("WGSL",m.lineNum,m.message); const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module:mod,entryPoint:'transport'}});
 const bg=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[solver.posCurrBuf,solver.velCurrBuf,gPrev,gNow,opt].map((buffer,binding)=>({binding,resource:{buffer}}))});
 const initErr=await device.popErrorScope();if(initErr||errors.length)throw Error(initErr?.message||errors.join('\n'));
 const batch=12,size=N*16;const staging=device.createBuffer({size:size*batch,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const step={dt:frameTime,substeps:2,iterations:5,mu:30,ka:30,gravity:9.81,damping:2.7,contactRadius:.007,queryRadius:.032,
  contactStiffness:18000,friction:.30,floorY:.003,enableEE:true};
 const stats={};for(const name of new Set(regions))stats[name]={vertexCount:regions.filter(r=>r===name).length,pinCount:0,samples:0,maxDrift:0,sumDriftSq:0,pinMaxError:0,simOnlySq:0,rawSolverSq:0,
   guideInside:0,solvedInside:0,guideDeepest:0,solvedDeepest:0};
 for(let i=0;i<N;i++)if(pins[i])stats[regions[i]].pinCount++;
 let previousCaps=null;const errorStats={minY:1e9,maxY:-1e9,maxDelta:0,saturated:0};const blockEntries=[];
 for(let start=0;start<F;start+=batch){
  const end=Math.min(start+batch,F);blockEntries.length=0;
  for(let f=start;f<end;f++){
   sample.pose(f*frameTime);sample.targets(xyz);const envelope=sample.envelope?.evaluate(xyz),driven=envelope?.target||xyz;const caps=sample.capsules();for(let j=0;j<caps.length;j++)if(previousCaps){
    const c=caps[j],p=previousCaps[j];c.vel=c.a.map((x,k)=>((x-p.a[k])+(c.b[k]-p.b[k]))/(2*frameTime));}
   for(let i=0;i<N;i++){G1[4*i]=driven[3*i];G1[4*i+1]=driven[3*i+1];G1[4*i+2]=driven[3*i+2];G1[4*i+3]=pins[i]?1:0;}
   device.queue.writeBuffer(gPrev,0,G0);device.queue.writeBuffer(gNow,0,G1);solver.setPinTargets(G1);solver.setCapsules(caps);
   const enc=device.createCommandEncoder();const cp=enc.beginComputePass();cp.setPipeline(pipe);cp.setBindGroup(0,bg);cp.dispatchWorkgroups(Math.ceil(N/64));cp.end();
   solver.encodeStep(enc,step);enc.copyBufferToBuffer(solver.posCurrBuf,0,staging,(f-start)*size,size);device.queue.submit([enc.finish()]);
   G0.set(G1);blockEntries.push([new Float32Array(xyz),caps,envelope]);previousCaps=caps;
  }
  await staging.mapAsync(GPUMapMode.READ,0,(end-start)*size);const result=new Float32Array(staging.getMappedRange(0,(end-start)*size));
  const words=new Int16Array((end-start)*3*N);
  for(let f=start;f<end;f++){const [guide,caps,envelope]=blockEntries[f-start];const drive=envelope?.target||guide;
   const o=(f-start)*N*4,sol=result.slice(o,o+N*4);if(envelope)sample.envelope.correct(sol,guide,envelope);
   for(let i=0;i<N;i++){
   const a=(f-start)*N*4+4*i,b=3*i,q=(f-start)*N*3+b,x=sol[4*i],y=sol[4*i+1],z=sol[4*i+2],dx=x-guide[b],dy=y-guide[b+1],dz=z-guide[b+2],r=Math.hypot(dx,dy,dz);
   if(!Number.isFinite(r)||r>3)throw Error('Unstable solve at '+f+' vertex '+i+': '+r);
   const s=stats[regions[i]];const rx=result[a]-drive[b],ry=result[a+1]-drive[b+1],rz=result[a+2]-drive[b+2];s.rawSolverSq+=rx*rx+ry*ry+rz*rz;s.maxDrift=Math.max(s.maxDrift,r);s.sumDriftSq+=r*r;s.samples++;const sd=Math.hypot(x-drive[b],y-drive[b+1],z-drive[b+2]);s.simOnlySq+=sd*sd;if(pins[i])s.pinMaxError=Math.max(s.pinMaxError,sd);
   errorStats.minY=Math.min(errorStats.minY,y);errorStats.maxY=Math.max(errorStats.maxY,y);errorStats.maxDelta=Math.max(errorStats.maxDelta,r);
   let rawPen=0,simPen=0;for(const c of caps){rawPen=Math.max(rawPen,capsuleDepth(guide[b],guide[b+1],guide[b+2],c));simPen=Math.max(simPen,capsuleDepth(x,y,z,c));}
   if(rawPen>.001)s.guideInside++;if(simPen>.001)s.solvedInside++;s.guideDeepest=Math.max(s.guideDeepest,rawPen);s.solvedDeepest=Math.max(s.solvedDeepest,simPen);
   for(const [k,d] of [[0,dx],[1,dy],[2,dz]]){const v=Math.round(d*10000);if(Math.abs(v)>32767)throw Error('cache coordinate overflow');words[q+k]=v;}
  }}staging.unmap();await window.writeBakeChunk(toBase64(words));if(errors.length)throw Error(errors.join('\n'));
  if(start===0||end===F||start%(batch*8)===0)console.log('Free Feitian / tinyNeDO v3 '+end+'/'+F);
 }
 for(const s of Object.values(stats)){s.rmsDrift=Math.sqrt(s.sumDriftSq/s.samples);s.rawSolverRms=Math.sqrt(s.rawSolverSq/s.samples);delete s.rawSolverSq;s.solverResidualRms=Math.sqrt(s.simOnlySq/s.samples);delete s.sumDriftSq;delete s.simOnlySq;}
 const meta={schema:'ss-feitian-nedo/1',file:'positions.i16.bin',frameCount:F,frameTime,duration:(F-1)*frameTime,vertexCount:N,triangles:indices.length/3,
  metresPerUnit:.0001,storage:'little-endian interleaved int16 XYZ. Add to interpolated pose guides. End sample is retained; no loop transition.',precision:solver.hasF16?'f16':'f32',source:'tinyNeDO',
  commit:'d191873e9884e951caafde9fc64914d63d9a00c0',model:'tiny_nedo_v3_w32',v3Active:solver.isV3,fixture:!!options.fixture,bodyContourSampleVertices:sample.envelope?.samples||0,stats,step,errorStats,
  regions:Array.from(new Set(regions)),restSha256:await sha(rest),indicesSha256:await sha(indices),adapter:adapter.info?.description||adapter.info?.architecture||'Unknown',
  notes:'Aera four-piece fitting. The independent skirt and long ribbon share one collision solve; only their waist/shoulder attachments are pinned. Every pose uses the fitted source, v3 neural weights, moving skeletal capsules and edge-edge self-contact. RawSolverRms measures actual NeDO output against the driven guide before contact finishing; solverResidualRms is the final residual against that guide. These counts are proxy vertex/capsule measurements, not render-mesh penetration or winding tests.'};
 if(!options.fixture){meta.inputs={};for(const name of ["../garment/proxy.json","../garment/garment.mjs","../../motion/feitian.bin","../../motion/clip.json","../../motion/player.js","../../../../body/metahuman_hanfu/hanfu-dancer.glb","../../wardrobe-study/feitian-garments.glb","./contact-guides.js","./shoulder-bridge.js","./bake.js","../../physics/colliders.js","../../physics/guides.wgsl","../../physics/vendor/tiny-nedo/engine.js","../../physics/vendor/tiny-nedo/mesh.js","../../physics/vendor/tiny-nedo/step_sequence.js","../../physics/vendor/tiny-nedo/uniforms.js","../../physics/vendor/tiny-nedo/shaders/physics_grad.wgsl","../../physics/vendor/tiny-nedo/shaders/tet_grad.wgsl","../../physics/vendor/tiny-nedo/shaders/planar_dat.wgsl","../../physics/vendor/tiny-nedo/shaders/tiny_nedo_v3_super.wgsl","../../physics/vendor/tiny-nedo/shaders/"+(solver.hasF16?"tiny_nedo_v2_f16":"tiny_nedo_v2")+".wgsl","../../physics/vendor/tiny-nedo/weights/tiny_nedo_v3_w32."+meta.precision+".bin"]){const r=await fetch(url(name));if(!r.ok)throw Error('Missing bake input '+name);meta.inputs[name]=await sha(await r.arrayBuffer());}} staging.destroy();device.destroy();return meta;
}
