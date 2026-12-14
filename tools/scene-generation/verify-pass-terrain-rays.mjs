// Ground truth from ordinary two-sided triangle rays in the exported GLB.
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { Ray, Vector3, MathUtils } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createCalibration } from '../../scenes/meadow_dance/camera.mjs';
import { calibrateSun } from '../../scenes/meadow_dance/lighting.mjs';
import { buildPassSurface } from '../../scenes/meadow_dance/surface.mjs';

const folder=new URL('../../scenes/meadow_dance/calibration/',import.meta.url);
const read=name=>readFile(new URL(name,folder));
const json=async name=>JSON.parse(await read(name));
const meta=await json('terrain-horizon.json'),model=await json('camera.json');
const [glb,raw,atlas]=await Promise.all([read(meta.meshFile),read(model.depth.file),read(meta.file)]);
const gltf=await new GLTFLoader().parseAsync(glb.buffer.slice(glb.byteOffset,glb.byteOffset+glb.byteLength),'');
const far=gltf.scene.children[0].geometry;
const depth=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4);
const calibration=createCalibration(model,depth);
const near=buildPassSurface(calibration,depth,model.depth.width,model.depth.height);
const pixels=meta.width*meta.height;
const sites=[[143,116],[509,143],[949,100],[1059,100],[696,539],[804,574],[752,526],[872,581]];
const {radToDeg,degToRad}=MathUtils;

function meshData(geometry) {
  const p=geometry.getAttribute('position');
  return {vertices:Array.from({length:p.count},(_,i)=>new Vector3().fromBufferAttribute(p,i)),
          indices:geometry.index.array, box:geometry.boundingBox??(geometry.computeBoundingBox(),geometry.boundingBox)};
}
const terrain=meshData(far),foreground=meshData(near.geometry);
const uvs=far.getAttribute('uv'),byPixel=new Int32Array(pixels).fill(-1);
const inv=calibration.camera.matrixWorldInverse;
// A deliberately conservative sensitivity test: remove every triangle
// within one coarse texel of a measured near foreground sample.
const nextToForeground=terrain.vertices.map((_,i)=>{
  const cx=Math.floor(uvs.getX(i)*model.depth.width),cy=Math.floor(uvs.getY(i)*model.depth.height);
  for(let y=Math.max(0,cy-2);y<=Math.min(model.depth.height-1,cy+2);y++)
    for(let x=Math.max(0,cx-2);x<=Math.min(model.depth.width-1,cx+2);x++){
      const d=depth[y*model.depth.width+x];
      if(d>0&&d<meta.minDepth)return true;
    }
  return false;
});
let maxError=0,maxRelativeJump=0;
const z=terrain.vertices.map((p,i)=>{
  const u=uvs.getX(i),v=uvs.getY(i),q=p.clone().applyMatrix4(inv),d=-q.z;
  byPixel[Math.floor(v*meta.height)*meta.width+Math.floor(u*meta.width)]=i;
  maxError=Math.max(maxError,Math.hypot(model.cx+model.fx*q.x/d-u*model.width, model.cy-model.fy*q.y/d-v*model.height));
  return d;
});
for(let j=0;j<terrain.indices.length;j+=3){
  const a=z[terrain.indices[j]],b=z[terrain.indices[j+1]],c=z[terrain.indices[j+2]];
  maxRelativeJump=Math.max(maxRelativeJump,Math.max(a,b,c)/Math.min(a,b,c)-1);
}
assert.ok(maxError<.001 && maxRelativeJump<.12001 && Math.min(...z)>=meta.minDepth);
assert.equal(terrain.vertices.length,meta.vertices);
assert.equal(terrain.indices.length,meta.triangles*3);
assert.equal(atlas.length,pixels*meta.layers);

const morningCast=calibrateSun(calibration).castPerMeter;
const morning=new Vector3(-morningCast[0],1,-morningCast[2]).normalize();
const lat=degToRad(32),dec=Math.asin(Math.sin(lat)*morning.y),bearing=Math.atan2(morning.z,morning.x);
function sun(hour) {
  const h=degToRad((hour-12)*15);
  const elevation=radToDeg(Math.asin(Math.sin(lat)*Math.sin(dec)+Math.cos(lat)*Math.cos(dec)*Math.cos(h)));
  const east=-Math.cos(dec)*Math.sin(h),north=Math.cos(lat)*Math.sin(dec)-Math.sin(lat)*Math.cos(dec)*Math.cos(h);
  return {azimuth:(radToDeg(bearing+Math.atan2(north,east))+360)%360,elevation};
}
const ray=new Ray(),hit=new Vector3();
function horizonContact(origin,azimuth,bias) {
  const a=degToRad(azimuth),cs=Math.cos(a),sn=Math.sin(a),v=terrain.vertices;
  const forward=v.map(p=>cs*(p.x-origin.x)+sn*(p.z-origin.z));
  const cross=v.map(p=>-sn*(p.x-origin.x)+cs*(p.z-origin.z));
  let highest=0,result=null,interiorAngle=0;
  for(let j=0;j<terrain.indices.length;j+=3)for(let k=0;k<3;k++){
    const i0=terrain.indices[j+k],i1=terrain.indices[j+(k+1)%3],c0=cross[i0],c1=cross[i1];
    if(c0*c1>0||Math.abs(c0-c1)<1e-9)continue;
    const t=c0/(c0-c1),d=forward[i0]+t*(forward[i1]-forward[i0]);
    if(d<=bias)continue;
    const h=v[i0].y+t*(v[i1].y-v[i0].y)-origin.y,angle=radToDeg(Math.atan2(h,d));
    if(angle>interiorAngle){
      const idx=terrain.indices;
      if(!nextToForeground[idx[j]]&&!nextToForeground[idx[j+1]]&&!nextToForeground[idx[j+2]])interiorAngle=angle;
    }
    if(angle>highest){
      highest=angle;
      const contact=v[i0].clone().lerp(v[i1],t),camera=contact.clone().applyMatrix4(inv);
      result={angle,distanceXZ:d,heightAboveReceiver:h,footprints:d/(bias/1.5),point:contact.toArray(),
        projectedReference:[(model.cx+model.fx*camera.x/-camera.z)*1440/model.width,(model.cy-model.fy*camera.y/-camera.z)*810/model.height]};
    }
  }
  return {...result,interiorAngle,angle:highest};
}
function blocked(mesh,origin,az,elev,minHorizontal) {
  const a=degToRad(az),e=degToRad(elev),cosE=Math.cos(e);
  ray.set(origin,new Vector3(cosE*Math.cos(a),Math.sin(e),cosE*Math.sin(a)));
  if(!ray.intersectsBox(mesh.box))return false;
  const {indices,vertices}=mesh;
  for(let i=0;i<indices.length;i+=3){
    if(ray.intersectTriangle(vertices[indices[i]],vertices[indices[i+1]],vertices[indices[i+2]],false,hit) &&
       hit.distanceTo(origin)*cosE>minHorizontal)return true;
  }
  return false;
}
const rows=[],differences=[],counts={layerRays:0,layerMatch:0,dayRays:0,dayMatch:0,dayNearHits:0};
for(const [x,y] of sites){
  const index=Math.floor(y*meta.height/810)*meta.width+Math.floor(x*meta.width/1440),id=byPixel[index];
  assert.notEqual(id,-1);
  const origin=terrain.vertices[id].clone(),footprint=z[id]*model.width/(meta.width*model.fx);
  origin.y+=.06*footprint;
  const horizon=layer=>atlas[(layer%meta.layers)*pixels+index]*meta.angleMaxDeg/255;
  const row={reference:[x,y],vertex:id,depth:z[id],dayRays:0,dayMatch:0,dayNearHits:0,layerRays:0,layerMatch:0,
    horizonContacts:[7,8.75,17,18].map(hour=>({hour,...horizonContact(origin,sun(hour).azimuth,1.5*footprint)}))};
  const edgeChanges=[];
  for(let minute=15*60;minute<19*60;minute+=2){
    const {azimuth,elevation}=sun(minute/60);
    const {angle,interiorAngle}=horizonContact(origin,azimuth,1.5*footprint);
    if(elevation>interiorAngle&&elevation<=angle)edgeChanges.push(minute);
  }
  row.eveningNearEdgeSensitivity={extraLitMinutes:edgeChanges.length*2,sampleMinutes:edgeChanges};
  for(const layer of [1,7,13,21,27,33,39,45,51,57,63]){
    const h=horizon(layer);
    for(const delta of [-1,1]){
      if(h+delta<=0||h+delta>=90)continue;
      const actual=blocked(terrain,origin,layer*meta.angleStepDeg,h+delta,1.5*footprint);
      row.layerRays++;
      if(actual===(delta<0))row.layerMatch++;
      else differences.push({reference:[x,y],layer,horizon:h,elevation:h+delta,actualBlocked:actual});
    }
  }
  for(let minute=300;minute<=1155;minute+=15){
    const {azimuth,elevation}=sun(minute/60);
    if(elevation<=0)continue;
    const layer=azimuth/meta.angleStepDeg,k=Math.floor(layer);
    const h=horizon(k)+(horizon(k+1)-horizon(k))*(layer-k);
    const actual=blocked(terrain,origin,azimuth,elevation,1.5*footprint);
    const nearHit=blocked(foreground,origin,azimuth,elevation,0);
    row.dayRays++;
    if(actual===(h>elevation))row.dayMatch++;
    else differences.push({reference:[x,y],minute,azimuth,elevation,horizon:h,actualBlocked:actual});
    if(nearHit)row.dayNearHits++;
  }
  rows.push(row);
  for(const k of Object.keys(counts))counts[k]+=row[k];
}
const report={verification:'Two-sided Three.Ray.intersectTriangle on parsed float32 GLB; positive solar elevations only. Independent of the edge-plane intersection used to build the atlas. All eight reference points are sampled at their nearest coarse vertex.',
  caveat:'A horizon field treats every elevation below the upper silhouette as solid. A triangle mesh with missing depth or disconnected slopes can transmit a ray below that silhouette. Off-grid azimuths are linearly interpolated; rays grazing the local footprint exclusion can differ.',
  eveningNearEdgeSensitivity:'15:00 to 18:58 inclusive, every two solar minutes. Within each exact solar azimuth compare the full mesh horizon against the horizon after excluding all facets with any vertex within +/-2 source depth pixels of a positive depth <18. Counts are cumulative extra sun-visible minutes at the eight fixed centres, not a measured physical error bound or an offset for an entire region.',
  nearCasters:'Direct rays separately tested against buildPassSurface(), the production near pass, without the dancer or grass.',
  counts,maxGlbReprojectionErrorPixels:maxError,minGlbDepth:Math.min(...z),maxGlbDepth:Math.max(...z),
  maxTriangleRelativeDepthJump:maxRelativeJump,nearTriangles:foreground.indices.length/3,rows,differences};
const output=new URL('../../reports/meadow-dance/relight/valley/',import.meta.url);
await mkdir(output,{recursive:true});
await writeFile(new URL('geometry-ray-check.json',output),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({counts,maxError,maxRelativeJump,differences:differences.length}));
