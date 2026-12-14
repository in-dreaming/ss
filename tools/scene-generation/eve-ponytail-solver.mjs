import * as T from 'three';
import { loadDancer } from '../../scenes/meadow_dance/dancer.mjs';
import { makeColliders } from '../../assets/character/dance/feitian-demo/physics/colliders.js';
import { buildClothFromIndexedMesh } from '../../assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/mesh.js';
import { TinyNedoWebGPUSolver } from '../../assets/character/dance/feitian-demo/physics/vendor/tiny-nedo/engine.js';
import { makeRibbonContact, makeSkinContact, projectHairBehind } from './eve-hair-ribbon-contact.mjs';

const physics = '/assets/character/dance/feitian-demo/physics/';
const eve = '/assets/character/body/eve-screen-test/';
const sides = 6;
const up = new T.Vector3(0, 1, 0);
const smooth = T.MathUtils.smoothstep;
const v = (x=0, y=0, z=0) => new T.Vector3(x, y, z);
const fetchJson = async path => {
  const r = await fetch(path);
  if (!r.ok) throw Error('Missing bake input: ' + path);
  return r.json();
};

// A triangulated tube with closed cross-sections gives NeDO stretch/bending faces and 1-ring
// adjacency. Its diameter is the dense inner bundle, not the farthest flyaway.
function makeRings(centers, radii, initialAxis) {
  const points = new Float32Array(centers.length * sides * 3);
  let axis = initialAxis.clone();
  let previous;
  const rotation = new T.Quaternion();
  for (let i=0; i<centers.length; i++) {
    const tangent = centers[Math.min(i+1,centers.length-1)].clone().sub(centers[Math.max(0,i-1)]).normalize();
    if (previous) axis.applyQuaternion(rotation.setFromUnitVectors(previous, tangent));
    axis.addScaledVector(tangent,-axis.dot(tangent));
    if (axis.lengthSq()<1e-8) axis.copy(up).cross(tangent);
    axis.normalize();
    const transverse = tangent.clone().cross(axis).normalize();
    for (let k=0; k<sides; k++) {
      const angle = 2*Math.PI*k/sides;
      centers[i].clone().addScaledVector(axis, radii[i]*Math.cos(angle))
        .addScaledVector(transverse, radii[i]*Math.sin(angle)).toArray(points,3*(i*sides+k));
    }
    previous = tangent;
  }
  return points;
}

function coordinates4(points, pins) {
  const out = new Float32Array(pins.length*4);
  for (let i=0;i<pins.length;i++) {
    out.set(points.subarray(3*i,3*i+3),4*i);
    out[4*i+3] = pins[i];
  }
  return out;
}

// A convex envelope per 45 mm height slice of the actual animated skirt.
// Its 16 separating planes follow the moving cloth, including its lateral swing.
const planeDirs = Array.from({length:16},(_,i)=>[Math.cos(Math.PI*i/8),Math.sin(Math.PI*i/8)]);
function skirtEnvelope(mesh) {
  const vertices = mesh.geometry.attributes.position, p = v(), rows = new Map();
  const band = .045;
  let minY=Infinity, maxY=-Infinity;
  for(let i=0;i<vertices.count;i++) {
    p.fromBufferAttribute(vertices,i).applyMatrix4(mesh.matrixWorld);
    minY=Math.min(minY,p.y); maxY=Math.max(maxY,p.y);
    const y=Math.floor(p.y/band);
    if(!rows.has(y)) rows.set(y,new Float64Array(16).fill(-Infinity));
    const ext=rows.get(y);
    for(let j=0;j<16;j++) ext[j]=Math.max(ext[j],p.x*planeDirs[j][0]+p.z*planeDirs[j][1]);
  }
  return (point,pad,apply) => {
    if(point.y < minY || point.y > maxY) return 0;
    const bin=Math.floor(point.y/band);
    const row=rows.get(bin) ?? rows.get(bin-1) ?? rows.get(bin+1);
    if(!row) return 0;
    let best=Infinity, plane=0;
    for(let j=0;j<16;j++) {
      const d=row[j]+pad-point.x*planeDirs[j][0]-point.z*planeDirs[j][1];
      if(d<=0) return 0;
      if(d<best) {best=d;plane=j;}
    }
    if(apply) {point.x+=best*planeDirs[plane][0];point.z+=best*planeDirs[plane][1];}
    return best;
  };
}

function capsuleContact(point, cap, padding, apply) {
  const seg=cap.direction;
  const normal=point.clone().sub(cap.start);
  normal.addScaledVector(seg,-T.MathUtils.clamp(normal.dot(seg)/cap.lengthSq,0,1));
  const distance=normal.length(), depth=cap.radius+padding-distance;
  if(depth<=0) return 0;
  if(apply) point.addScaledVector(distance>1e-9?normal.multiplyScalar(1/distance):v(0,0,-1),depth);
  return depth;
}

function correctCenters(centers, guides, lengths, pinCount, contact) {
  // NeDO solves the shell. Reinstate strand inextensibility and the render
  // envelope after averaging each ring, feeding the corrected shell back to GPU.
  for(let i=0;i<pinCount;i++) centers[i].copy(guides[i]);
  for(let iteration=0;iteration<12;iteration++) {
    for(let i=centers.length-1;i>pinCount;i--) {
      const delta=centers[i].clone().sub(centers[i-1]);
      const len=delta.length();
      if(len>1e-8) {
        delta.multiplyScalar(.44*(len-lengths[i])/len);
        centers[i].sub(delta); centers[i-1].add(delta);
      }
    }
    for(let i=pinCount;i<centers.length;i++) {
      const delta=centers[i].clone().sub(centers[i-1]);
      if(delta.lengthSq()<1e-12) delta.copy(guides[i]).sub(guides[i-1]);
      centers[i].copy(centers[i-1]).addScaledVector(delta.normalize(),lengths[i]);
      contact(centers[i],i,true);
    }
  }
}

async function makeBakingContext(frameCount) {
  const [proxy,dancer]=await Promise.all([
    fetchJson(eve+'ponytail/proxy.json'),loadDancer({dancerHead:'eve',hairMode:'rigid'}),
  ]);
  const rest = proxy.restCenters.map(p=>v(...p)), count=rest.length, pinCount=proxy.pinCount;
  if(count<4 || pinCount<1 || pinCount>=count || frameCount>dancer.frameCount) throw Error('Invalid ponytail or clip');
  const bone = name => dancer.actor.getObjectByName(name).getWorldPosition(v());
  const hairMesh=dancer.headSocket.getObjectByName('EVE_ponytail');
  if(!hairMesh?.isMesh)throw Error('Missing fitted EVE ponytail render mesh');
  const bodyCaps=makeColliders(T,dancer.actor);
  const ribbonContact=makeRibbonContact(dancer.garment.group.getObjectByName('long-ribbon'),T);
  const bandeauContact=makeRibbonContact(dancer.garment.group.getObjectByName('bandeau'),T);
  const skirtContact=makeRibbonContact(dancer.skirt,T);
  const skinContact=makeSkinContact(dancer.body,T);
  const scale=dancer.headSocket.getWorldScale(v()).x;
  const radii=proxy.radii95.map(r=>scale*T.MathUtils.clamp(r*.46,.012,.038));
  const lengths=rest.map((p,i)=>i?p.distanceTo(rest[i-1])*scale:0);
  const arc=[];let total=0;for(const length of lengths){total+=length;arc.push(total);}
  const pins=Uint8Array.from({length:count*sides},(_,i)=>i<pinCount*sides?1:0);
  const indices=[];
  for(let i=0;i<count-1;i++)for(let k=0;k<sides;k++) {
    const a=i*sides+k,b=i*sides+(k+1)%sides;
    indices.push(a,b,a+sides,b,b+sides,a+sides);
  }
  const matrix=new T.Matrix4(),inverse=new T.Matrix4();
  function sample(frame) {
    dancer.apply(frame*dancer.frameTime);
    skinContact.refit();
    matrix.copy(hairMesh.matrixWorld); inverse.copy(matrix).invert();
    const anchor=rest[0].clone().applyMatrix4(matrix);
    const across=bone('upperarm_l').sub(bone('upperarm_r'));across.y=0;across.normalize();
    const forward=across.clone().cross(up).normalize(), axis=v(1,0,0).transformDirection(matrix);
    const guides=[anchor];
    for(let i=1;i<count;i++) {
      const segment=rest[i].clone().sub(rest[i-1]);
      const headTangent=segment.clone().transformDirection(matrix);
      const bodyTangent=across.clone().multiplyScalar(segment.x).addScaledVector(up,segment.y)
        .addScaledVector(forward,segment.z).normalize();
      // Rest shape influence transitions from the head to the torso. Free lengths
      // stay gravity-oriented while their inertia is solved in world coordinates.
      const tangent=headTangent.lerp(bodyTangent,i<pinCount?0:smooth(arc[i],.09,.40)).normalize();
      guides.push(guides[i-1].clone().addScaledVector(tangent,lengths[i]));
    }
    const caps=bodyCaps();
    caps.push({name:'scalp',a:v(0,.034,.006).applyMatrix4(matrix).toArray(),
      b:v(0,.125,.012).applyMatrix4(matrix).toArray(),radius:.072*scale});
    caps.push({name:'neck',a:bone('neck_01').toArray(),b:v(0,-.007,-.005).applyMatrix4(matrix).toArray(),radius:.048*scale});
    const shapes=caps.map(c=>{
      const start=v(...c.a),direction=v(...c.b).sub(start);
      return {...c,start,direction,lengthSq:Math.max(1e-12,direction.lengthSq())};
    });
    const skirt=skirtEnvelope(dancer.skirt);
    function contact(point,i,apply) {
      const pad=proxy.radii[i]*scale+.008;
      let depth=0;
      for(const shape of shapes){
        if(shape.name==='scalp' && arc[i]<.14) continue;
        depth=Math.max(depth,capsuleContact(point,shape,pad+.004,apply));
      }
      const skirtDepth=skirt(point,pad,apply);
      return Math.max(depth,skirtDepth,skinContact(point,pad,apply),
        bandeauContact(point,pad,apply),skirtContact(point,pad,apply),ribbonContact(point,pad,apply));
    }
    return {guides,axis,caps,contact,backward:forward.clone().negate()};
  }
  return {proxy,dancer,rest,count,pinCount,radii,lengths,arc,pins,indices,matrix,inverse,sample};
}

export async function bakePonytail(frameCount) {
  const {proxy,dancer,rest,count,pinCount,radii,lengths,arc,pins,indices,inverse,sample}=await makeBakingContext(frameCount);
  const first=sample(0), firstRing=makeRings(first.guides,radii,first.axis);
  const mesh=buildClothFromIndexedMesh(firstRing,Uint32Array.from(indices),{pinMask:pins,kb:.00024,density:.17,clusterSize:16});
  const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
  if(!adapter)throw Error('No WebGPU adapter for the ponytail bake');
  const device=await adapter.requestDevice({requiredFeatures:adapter.features.has('shader-f16')?['shader-f16']:[]});
  const errors=[];device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  const solver=await TinyNedoWebGPUSolver.load(device,mesh,physics+'vendor/tiny-nedo',{preferSubgroups:false});
  if(!solver.isV3)throw Error('Missing tiny_nedo_v3_w32 graph or weights');
  const buffer=arr=>{
    const buf=device.createBuffer({size:arr.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(buf,0,arr);return buf;
  };
  const firstGuide=coordinates4(firstRing,pins), params=new Float32Array(firstGuide.length);
  for(let i=0;i<count;i++)for(let k=0;k<sides;k++){
    const free=smooth(arc[i],.055,.6);
    params.set(i<pinCount?[0,1,1,0]:[.045+.41*free,.82-.50*free,.94+.023*free,.79+.06*free],4*(i*sides+k));
  }
  const prevBuffer=buffer(firstGuide),nextBuffer=buffer(firstGuide),paramBuffer=buffer(params);
  const shader=await (await fetch(physics+'guides.wgsl')).text();
  const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module:device.createShaderModule({code:shader}),entryPoint:'transport'}});
  const bind=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:
    [solver.posCurrBuf,solver.velCurrBuf,prevBuffer,nextBuffer,paramBuffer].map((buffer,binding)=>({binding,resource:{buffer}}))});
  const staging=device.createBuffer({size:firstGuide.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const step={dt:dancer.frameTime,substeps:2,iterations:5,mu:38,ka:38,gravity:9.81,damping:3.2,
    contactRadius:.004,queryRadius:.024,contactStiffness:15000,friction:.27,floorY:.002,enableEE:true};
  const cache=new Float32Array(frameCount*count*3);
  let previous=firstGuide,previousCaps=null,rawSq=0,correctedSq=0,guideSq=0,samples=0;
  const stats={maxPinErrorM:0,maxSegmentErrorM:0,maxPostContactDepthM:0,maxTipGuideExcursionM:0};
  for(let frame=0;frame<frameCount;frame++){
    const {guides,axis,caps,contact}=sample(frame);
    const now=coordinates4(makeRings(guides,radii,axis),pins);
    if(previousCaps) caps.forEach((c,i)=>{c.vel=c.a.map((x,k)=>(x-previousCaps[i].a[k]+c.b[k]-previousCaps[i].b[k])/(2*step.dt));});
    solver.setCapsules(caps);solver.setPinTargets(now);
    device.queue.writeBuffer(prevBuffer,0,previous);device.queue.writeBuffer(nextBuffer,0,now);
    const encoder=device.createCommandEncoder(), pass=encoder.beginComputePass();
    pass.setPipeline(pipe);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(pins.length/64));pass.end();
    solver.encodeStep(encoder,step);
    encoder.copyBufferToBuffer(solver.posCurrBuf,0,staging,0,now.byteLength);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const solved=new Float32Array(staging.getMappedRange()).slice();staging.unmap();
    const raw=rest.map((_,i)=>{
      const p=v();
      for(let k=0;k<sides;k++)p.add(v().fromArray(solved,4*(i*sides+k)));
      return p.divideScalar(sides);
    });
    const centers=raw.map(p=>p.clone());
    correctCenters(centers,guides,lengths,pinCount,contact);
    const section=makeRings(centers,radii,axis);
    for(let j=0;j<pins.length;j++)solved.set(section.subarray(3*j,3*j+3),4*j);
    device.queue.writeBuffer(solver.posCurrBuf,0,solved);
    for(let i=0;i<count;i++){
      const p=centers[i], loc=p.clone().applyMatrix4(inverse);
      if(!Number.isFinite(loc.lengthSq()) || loc.length()>3) throw Error('Unstable ponytail at frame '+frame+' station '+i);
      loc.toArray(cache,3*(frame*count+i));
      if(i<pinCount){stats.maxPinErrorM=Math.max(stats.maxPinErrorM,loc.distanceTo(rest[i]));continue;}
      rawSq+=raw[i].distanceToSquared(guides[i]);correctedSq+=p.distanceToSquared(raw[i]);guideSq+=p.distanceToSquared(guides[i]);samples++;
      stats.maxSegmentErrorM=Math.max(stats.maxSegmentErrorM,Math.abs(p.distanceTo(centers[i-1])-lengths[i]));
      stats.maxPostContactDepthM=Math.max(stats.maxPostContactDepthM,contact(p,i,false));
    }
    stats.maxTipGuideExcursionM=Math.max(stats.maxTipGuideExcursionM,centers.at(-1).distanceTo(guides.at(-1)));
    previous=now;previousCaps=caps;
    if(errors.length)throw Error(errors.join('\n'));
    if((frame+1)%100===0) console.log('Ponytail tinyNeDO v3 '+(frame+1)+'/'+frameCount);
  }
  stats.rawSolverVsGuideRmsM=Math.sqrt(rawSq/samples);
  stats.postCorrectionVsRawRmsM=Math.sqrt(correctedSq/samples);
  stats.finalVsGuideRmsM=Math.sqrt(guideSq/samples);
  const manifest={schema:'ss-eve-ponytail-nedo/1',file:'centers.f32.bin',frameCount,frameTime:dancer.frameTime,
    stationCount:count,restCenters:proxy.restCenters,pinCount,space:'EVE GLB local metres; frame/station/XYZ, float32 little endian',
    model:'tiny_nedo_v3_w32',v3Active:solver.isV3,precision:solver.hasF16?'f16':'f32',adapter:adapter.info?.architecture,
    proxyVertices:pins.length,proxyTriangles:indices.length/3,step,stats};
  const bytes=new Uint8Array(cache.buffer);let text='';
  for(let i=0;i<bytes.length;i+=16000)text+=String.fromCharCode(...bytes.subarray(i,i+16000));
  device.destroy();dancer.dispose();
  return {manifest,positions:btoa(text)};
}

// Each original neural sample stays intact. At the intermediate pose, sample
// the animated skin/cloth BVHs and correct only overlaps of the swept bundle.
export async function refinePonytailMidpoints(manifest, positions) {
  const {frameCount,stationCount}=manifest;
  const source=new Float32Array(Uint8Array.from(atob(positions),c=>c.charCodeAt(0)).buffer);
  const {dancer,rest,count,pinCount,sample,matrix,inverse}=await makeBakingContext(frameCount);
  if(stationCount!==count || source.length!==frameCount*count*3)throw Error('Incompatible native cache');
  const dest=new Float32Array((frameCount-1)*count*3);
  const stats={maxMoveM:0,maxTipMoveM:0,maxSegmentErrorM:0,changedSamples:0,maxInputContactDepthM:0,maxOutputContactDepthM:0};
  let totalSq=0;
  for(let f=0;f<frameCount-1;f++){
    const {guides,backward,contact}=sample(f+.5);
    const original=rest.map((_,i)=>v().fromArray(source,3*(f*count+i))
      .lerp(v().fromArray(source,3*((f+1)*count+i)),.5).applyMatrix4(matrix));
    const centers=original.map(p=>p.clone());
    const lengths=original.map((p,i)=>i?p.distanceTo(original[i-1]):0);
    for(let i=0;i<pinCount;i++)centers[i].copy(guides[i]);
    // Compare orthogonal push-out with a bounded posterior exit. Pick the
    // smaller valid motion when sheets fold close together.
    const resolve=(point,i)=>{
      const depth=contact(point,i,false);
      stats.maxInputContactDepthM=Math.max(stats.maxInputContactDepthM,depth);
      if(depth<.00010)return;
      const before=point.clone();
      contact(point,i,true);
      if(contact(point,i,false)>.001) {
        const alternate=before.clone();
        const distance=projectHairBehind(alternate,backward,.055,p=>contact(p,i,false));
        if(distance>0 && (distance<point.distanceTo(before)*1.25 || contact(point,i,false)>.003))point.copy(alternate);
      }
    };
    for(let iteration=0;iteration<5;iteration++) {
      for(let i=pinCount;i<count;i++) {
        const delta=centers[i].clone().sub(centers[i-1]);
        const length=delta.length(), diff=length-lengths[i];
        if(Math.abs(diff)>.001 && length>.0001) {
          delta.multiplyScalar((i===pinCount?.7:.37)*diff/length);
          centers[i].sub(delta);
          if(i>pinCount)centers[i-1].add(delta);
        }
        // Station spheres alone can miss a crossing between two stations.
        if(i>pinCount) {
          const mid=centers[i].clone().lerp(centers[i-1],.5), corrected=mid.clone();
          resolve(corrected,i); corrected.sub(mid);
          centers[i-1].add(corrected);centers[i].add(corrected);
        }
        resolve(centers[i],i);
      }
    }
    let max=0;
    for(let i=0;i<count;i++) {
      const move=centers[i].distanceTo(original[i]);
      totalSq+=move*move; max=Math.max(max,move);
      if(i>=pinCount){
        stats.maxOutputContactDepthM=Math.max(stats.maxOutputContactDepthM,contact(centers[i],i,false));
        stats.maxSegmentErrorM=Math.max(stats.maxSegmentErrorM,Math.abs(centers[i].distanceTo(centers[i-1])-lengths[i]));
      }
      centers[i].clone().applyMatrix4(inverse).toArray(dest,3*(f*count+i));
    }
    stats.maxMoveM=Math.max(stats.maxMoveM,max);
    stats.maxTipMoveM=Math.max(stats.maxTipMoveM,centers.at(-1).distanceTo(original.at(-1)));
    if(max>.0001)stats.changedSamples++;
    if((f+1)%200===0)console.log('Ponytail swept contact '+(f+1)+'/'+(frameCount-1));
  }
  stats.rmsMoveM=Math.sqrt(totalSq/Math.max(1,(frameCount-1)*count));
  dancer.dispose();
  const bytes=new Uint8Array(dest.buffer);let text='';
  for(let i=0;i<bytes.length;i+=16000)text+=String.fromCharCode(...bytes.subarray(i,i+16000));
  return {positions:btoa(text),stats};
}
