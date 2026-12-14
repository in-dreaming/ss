import { readFile } from 'node:fs/promises';
import { createCalibration } from '../../scenes/meadow_dance/camera.mjs';
import { buildPassSurface } from '../../scenes/meadow_dance/surface.mjs';

// Rectangles chosen on the original registered photograph, before rendering snow.
// Top-left reference 1440×810, values [centreX, centreY, radiusX, radiusY].
export const areas = {
  grass: [310,706,25,8], gravel: [674,708,24,10],
  top: [1039,624,11,2], side: [1050,604,15,5],
  shelf: [1034,637,12,2], recess: [1107,632,15,2],
  foliage: [540,738,350,55], actor: [743,547,5,4], sky: [710,32,16,7],
  mast: [1247,270,2,14], flag: [1289,447,4,6],
};

// Independent upward ray test: intersect projected triangles exactly at the
// sampled world XZ, irrespective of the production exposure texture and shader.
export async function verifySnowGeometry() {
  const folder = new URL('../../scenes/meadow_dance/calibration/',import.meta.url);
  const model=JSON.parse(await readFile(new URL('camera.json',folder),'utf8'));
  const buf=await readFile(new URL(model.depth.file,folder));
  const depth=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4);
  const mesh=buildPassSurface(createCalibration(model,depth),depth,model.depth.width,model.depth.height);
  const pos=mesh.geometry.attributes.position.array,idx=mesh.geometry.index.array;
  const size=.035,bins=new Map();
  for(let i=0;i<idx.length;i+=3){
    const a=idx[i]*3,b=idx[i+1]*3,c=idx[i+2]*3;
    const lower=k=>Math.floor(Math.min(pos[a+k],pos[b+k],pos[c+k])/size);
    const upper=k=>Math.floor(Math.max(pos[a+k],pos[b+k],pos[c+k])/size);
    for(let x=lower(0);x<=upper(0);x++)for(let z=lower(2);z<=upper(2);z++){
      const key=x+','+z;
      if (!bins.has(key)) bins.set(key,[]);
      bins.get(key).push(i);
    }
  }
  const clearance=(x,y)=>{
    const p=mesh.pointAt(x/1440,y/810);
    if (!p) return null;
    let highest=p.y;
    for(const i of bins.get(Math.floor(p.x/size)+','+Math.floor(p.z/size))??[]){
      const a=idx[i]*3,b=idx[i+1]*3,c=idx[i+2]*3;
      const qx=p.x-pos[a],qz=p.z-pos[a+2],ux=pos[b]-pos[a],uz=pos[b+2]-pos[a+2];
      const vx=pos[c]-pos[a],vz=pos[c+2]-pos[a+2],den=ux*vz-vx*uz;
      if (Math.abs(den)<1e-13) continue;
      const u=(qx*vz-vx*qz)/den,v=(ux*qz-qx*uz)/den;
      if (u<0||v<0||u+v>1) continue;
      highest=Math.max(highest,pos[a+1]+u*(pos[b+1]-pos[a+1])+v*(pos[c+1]-pos[a+1]));
    }
    return highest-p.y;
  };
  const report={};
  for(const name of ['top','side','shelf','recess']){
    const [cx,cy,rx,ry]=areas[name],heights=[];
    for(let y=cy-ry;y<=cy+ry;y++)for(let x=cx-rx;x<=cx+rx;x++){
      const h=clearance(x,y);if(h!==null)heights.push(h);
    }
    heights.sort((a,b)=>a-b);
    report[name]={hits:heights.length,blockedFraction:heights.filter(v=>v>.022).length/heights.length,
      medianBlockerClearanceMetres:heights[Math.floor(heights.length*.5)]};
  }
  mesh.dispose();return report;
}
