/** Build the visible relief and its directional terrain horizons from the calibrated plate.
 * Run with Node: node tools/scene-generation/build-pass-terrain.mjs
 */
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';

const folder = new URL('../../scenes/meadow_dance/calibration/', import.meta.url);
const modelBytes = await readFile(new URL('camera.json', folder));
const model = JSON.parse(modelBytes);
const depthBytes = await readFile(new URL(model.depth.file, folder));
const digest = value => createHash('sha256').update(value).digest('hex');
if (digest(depthBytes) !== model.depth.sha256) throw Error('Depth does not match the calibration');
const depth = new Float32Array(depthBytes.buffer, depthBytes.byteOffset, depthBytes.byteLength / 4);
const width = Math.ceil(model.depth.width / 2), height = Math.ceil(model.depth.height / 2);
const n = width * height, layers = 64, minDepth = 18;
const px = new Float64Array(n), py = new Float64Array(n), pz = new Float64Array(n), z = new Float64Array(n);
const pose = model.cameraToWorld;
let maxUVError = 0, maxDepth = 0;
for (let y = 0; y < height; ++y) for (let x = 0; x < width; ++x) {
  const i = y * width + x, u = (x + .5) / width, v = (y + .5) / height;
  const sx = Math.floor(u * model.depth.width), sy = Math.floor(v * model.depth.height);
  const base = depth[sy * model.depth.width + sx];
  if (!(base > minDepth)) continue;
  // Each vertex follows the original camera ray. Reject opposite sides of a
  // depth jump before averaging this 2x2 patch in inverse depth.
  let invSum = 0, count = 0;
  for (let oy = 0; oy <= 1; oy++) for (let ox = 0; ox <= 1; ox++) {
    const d = depth[(sy-oy)*model.depth.width + sx-ox];
    if (d > minDepth && Math.abs(d-base) < .06*base) { invSum += 1/d; count++; }
  }
  const d = count / invSum;
  z[i] = d;
  maxDepth = Math.max(maxDepth,d);
  const a = (u * model.width - model.cx) * d / model.fx;
  const b = (model.cy - v * model.height) * d / model.fy;
  px[i] = pose[0][0]*a + pose[0][1]*b - pose[0][2]*d + pose[0][3];
  py[i] = pose[1][0]*a + pose[1][1]*b - pose[1][2]*d + pose[1][3];
  pz[i] = pose[2][0]*a + pose[2][1]*b - pose[2][2]*d + pose[2][3];
  const wx=px[i]-pose[0][3], wy=py[i]-pose[1][3], wz=pz[i]-pose[2][3];
  const local = k => wx*pose[0][k] + wy*pose[1][k] + wz*pose[2][k];
  maxUVError = Math.max(maxUVError,Math.hypot(model.cx+model.fx*local(0)/-local(2)-u*model.width,
                                           model.cy-model.fy*local(1)/-local(2)-v*model.height));
}

const triangles = [], seenEdges = new Set(), aEdges = [], bEdges = [];
const used = new Uint8Array(n);
const depthJump = .12;
function connect(a,b,c) {
  const lo = Math.min(z[a],z[b],z[c]), hi = Math.max(z[a],z[b],z[c]);
  if (lo <= minDepth || hi-lo > depthJump*lo) return;
  triangles.push(a,b,c);
  used[a]=used[b]=used[c]=1;
  for (const [s,t] of [[a,b],[b,c],[c,a]]) {
    const m=Math.min(s,t), k=Math.max(s,t), id=m*n+k;
    if (!seenEdges.has(id)) { seenEdges.add(id); aEdges.push(m); bEdges.push(k); }
  }
}
function separation(a,b) { return z[a]&&z[b] ? Math.abs(Math.log(z[a]/z[b])) : Infinity; }
for (let y=0;y<height-1;y++) for(let x=0;x<width-1;x++) {
  const a=y*width+x, b=a+1, c=a+width, d=c+1;
  if (separation(a,d)<separation(b,c)) { connect(a,c,d); connect(a,d,b); }
  else { connect(a,c,b); connect(b,c,d); }
}

const vertices = [...used.keys()].filter(i=>used[i]);
const nEdges=aEdges.length, aEdge=Int32Array.from(aEdges),bEdge=Int32Array.from(bEdges);
const forward=new Float64Array(n), cross=new Float64Array(n);
const nearBias = new Float64Array(n), lift = new Float64Array(n);
for(const i of vertices) {
  const footprint=z[i]*model.width/(width*model.fx);
  nearBias[i]=1.5*footprint; // neighbouring facets represent the receiver's local shape
  lift[i]=.06*footprint;
}
const horizons = new Uint8Array(layers*n);
const low=new Float64Array(nEdges),high=new Float64Array(nEdges),slopeS=new Float64Array(nEdges),slopeY=new Float64Array(nEdges);
const startS=new Float64Array(nEdges), startY=new Float64Array(nEdges);
for(let layer=0;layer<layers;layer++) {
  const angle=2*Math.PI*layer/layers, dx=Math.cos(angle), dz=Math.sin(angle);
  let lo=Infinity, hi=-Infinity;
  for(const i of vertices) {
    forward[i]=dx*px[i]+dz*pz[i]; cross[i]=-dz*px[i]+dx*pz[i];
    lo=Math.min(lo,cross[i]); hi=Math.max(hi,cross[i]);
  }
  // Intersect the vertical sun plane with terrain triangle edges. On each
  // sliced facet the elevation slope is fractional-linear in horizontal
  // distance and its maximum is attained at an edge. Empty space supplies
  // no occluder. This also works for folds / disjoint slopes along one ray.
  const binSize=.40, bins=Array.from({length:Math.floor((hi-lo)/binSize)+1},()=>[]);
  for(let e=0;e<nEdges;e++) {
    let a=aEdge[e], b=bEdge[e]; if(cross[a]>cross[b]) [a,b]=[b,a];
    const diff=cross[b]-cross[a];
    if(diff<1e-10)continue; // collinear hits are covered by neighbouring edges
    low[e]=cross[a]; high[e]=cross[b]; startS[e]=forward[a]; startY[e]=py[a];
    slopeS[e]=(forward[b]-forward[a])/diff; slopeY[e]=(py[b]-py[a])/diff;
    const first=Math.floor((low[e]-lo)/binSize),last=Math.floor((high[e]-lo)/binSize);
    for(let k=first;k<=last;k++)bins[k].push(e);
  }
  for(const i of vertices) {
    const t=cross[i],s=forward[i],h=py[i]+lift[i],bias=nearBias[i];
    let maxSlope=0;
    for(const e of bins[Math.floor((t-lo)/binSize)]) {
      if(t<low[e] || t>high[e])continue;
      const a=t-low[e], ds=startS[e]+a*slopeS[e]-s;
      if(ds<=bias)continue;
      const dh=startY[e]+a*slopeY[e]-h;
      if(dh>maxSlope*ds)maxSlope=dh/ds;
    }
    horizons[layer*n+i]=Math.round(Math.atan(maxSlope)*510/Math.PI);
  }
}

function makeGlb() {
  const remap=new Uint32Array(n), positions=new Float32Array(3*vertices.length),uv=new Float32Array(2*vertices.length);
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  vertices.forEach((i,j)=>{
    remap[i]=j;positions.set([px[i],py[i],pz[i]],j*3);
    uv.set([((i%width)+.5)/width,(Math.floor(i/width)+.5)/height],2*j);
    for(let k=0;k<3;k++){min[k]=Math.min(min[k],positions[3*j+k]);max[k]=Math.max(max[k],positions[3*j+k]);}
  });
  const indices=Uint32Array.from(triangles,i=>remap[i]);
  const arrays=[positions,uv,indices].map(arr=>Buffer.from(arr.buffer));
  const payload=Buffer.concat(arrays);
  let offset=0;
  const views=arrays.map((buf,j)=>{const view={buffer:0,byteOffset:offset,byteLength:buf.length,target:j===2?34963:34962};offset+=buf.length;return view;});
  const gltf={asset:{version:'2.0',generator:'ss calibrated pass terrain'},scene:0,scenes:[{nodes:[0]}],
    nodes:[{mesh:0}],meshes:[{name:'Observed mountains and valley',primitives:[{attributes:{POSITION:0,TEXCOORD_0:1},indices:2}]}],
    buffers:[{byteLength:payload.length}],bufferViews:views,accessors:[
      {bufferView:0,componentType:5126,count:vertices.length,type:'VEC3',min,max},
      {bufferView:1,componentType:5126,count:vertices.length,type:'VEC2'},
      {bufferView:2,componentType:5125,count:indices.length,type:'SCALAR'}]};
  const json=Buffer.from(JSON.stringify(gltf));
  const padded=Buffer.alloc(Math.ceil(json.length/4)*4,0x20);json.copy(padded);
  const header=Buffer.alloc(20);header.write('glTF');header.writeUInt32LE(2,4);header.writeUInt32LE(28+padded.length+payload.length,8);
  header.writeUInt32LE(padded.length,12);header.write('JSON',16);
  const bin=Buffer.alloc(8);bin.writeUInt32LE(payload.length,0);bin.writeUInt32LE(0x004e4942,4);
  return Buffer.concat([header,padded,bin,payload]);
}
const glb=makeGlb();
const meta={file:'terrain-horizon.r8',meshFile:'terrain-relief.glb',width,height,layers,
  angleStepDeg:360/layers,angleMaxDeg:90,minDepth,maxDepth,depthJumpFraction:depthJump,
  azimuthConvention:'atan2(worldZ,worldX)',layout:'[azimuth][top-to-bottom y][x], R8 UNORM; 0-1 = 0-90 degrees',
  vertices:vertices.length,triangles:triangles.length/3,maxReprojectionErrorPx:maxUVError,
  nearExclusion:'Reject heights within 1.5 local horizontal camera-pixel footprints; receiver origin lift is 0.06 footprint.',
  source:'MoGe camera-axis depth in camera.json, reprojected to scene metres. Only mutually continuous observed triangles cast. Open azimuths have horizon elevation zero.',
  cameraSha256:digest(modelBytes),depthSha256:digest(depthBytes),meshSha256:digest(glb),sha256:digest(horizons)};
await Promise.all([writeFile(new URL(meta.file,folder),horizons),writeFile(new URL(meta.meshFile,folder),glb),
  writeFile(new URL('terrain-horizon.json',folder),JSON.stringify(meta,null,2)+'\n')]);
console.log(JSON.stringify(meta,null,2));
