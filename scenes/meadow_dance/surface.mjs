import { BufferAttribute, BufferGeometry, MathUtils, Vector3 } from 'three';

// The input is a registered image of positive, metric optical-axis depths.
// Top-left image coordinates run from (0,0) to (1,1). Sky/invalid samples
// can be encoded as zero, NaN or infinity. The photograph supplies all colour.
export function buildPassSurface(calibration, depth, width, height) {
  if (width < 2 || height < 2 || depth.length !== width*height) throw Error('无效的垭口深度图尺寸');
  const cols = Math.min(width, 768), rows = Math.max(2, Math.round(cols*height/width));
  const nx = cols-1, ny = rows-1, n = cols*rows;
  // Unproject the centres of the model pixels. Extend the outermost sample
  // by half a pixel to cover the full photograph at its four borders.
  const coordinates = count => Float64Array.from({length: count}, (_,i) =>
    i === 0 ? 0 : i === count-1 ? 1 : (i+.5)/count);
  const us = coordinates(cols), vs = coordinates(rows);
  function gridCoordinate(uv,count) {
    if (count === 2) return uv;
    const center = uv*count-.5;
    if (center < 1) return uv*count/1.5;
    if (center > count-2) return count-1-(1-uv)*count/1.5;
    return center;
  }
  const rawZ = new Float32Array(n), z = new Float32Array(n);
  const world = new Float32Array(n*3), ground = new Float32Array(n);
  const p = new Vector3(), a = new Vector3(), b = new Vector3();
  const cameraHeight = calibration.camera.position.y;
  const nearLimit = 18; // metres; the set, dancer and its cast shadow lie in the near field
  for (let y=0; y<rows; y++) for (let x=0; x<cols; x++) {
    const i = y*cols+x, u=us[x], v=vs[y];
    const sourceX = Math.min(width-1, Math.floor(u*width));
    const sourceY = Math.min(height-1, Math.floor(v*height));
    const d = depth[sourceY*width+sourceX];
    if (!(d > .05 && d < nearLimit)) continue;
    rawZ[i] = d;
    calibration.pointAtDepth(u,v,d,p).toArray(world,3*i);
  }

  // Correct centimetric depth noise on the calibrated walkable plane. The
  // predicate uses both measured height and local surface inclination so a
  // nearby vertical stone face keeps its relief. Never infer a missing sample.
  const snap = new Float32Array(n);
  for (let y=0; y<rows; y++) for (let x=0; x<cols; x++) {
    const i=y*cols+x, d=rawZ[i];
    if (!d) continue;
    const l=i-Math.min(x,2), r=i+Math.min(nx-x,2);
    const t=i-Math.min(y,2)*cols, bot=i+Math.min(ny-y,2)*cols;
    const span=Math.max(.07,d*.065);
    if ([l,r,t,bot].some(j=>!rawZ[j] || Math.abs(rawZ[j]-d)>span)) continue;
    a.fromArray(world,r*3).sub(p.fromArray(world,l*3));
    b.fromArray(world,t*3).sub(p.fromArray(world,bot*3));
    const up=a.cross(b).normalize().y;
    const heightError=Math.abs(world[3*i+1]);
    ground[i] = MathUtils.smoothstep(up,.48,.87)*(1-MathUtils.smoothstep(heightError,.045,.16));
    snap[i] = MathUtils.smoothstep(ground[i],.18,.59);
  }
  let validSamples=0, planeSamples=0;
  for (let i=0; i<n; i++) {
    const d=rawZ[i];
    if (!d) continue;
    validSamples++;
    z[i]=d;
    if (!snap[i]) continue;
    const u=us[i%cols], v=vs[Math.floor(i/cols)];
    // Height varies linearly with optical-axis depth along a camera ray.
    const drop = cameraHeight - world[3*i+1];
    if (drop <= 0) continue;
    const groundDepth = d * cameraHeight / drop;
    z[i]=MathUtils.lerp(d,groundDepth,snap[i]);
    calibration.pointAtDepth(u,v,z[i],p).toArray(world,i*3);
    if (snap[i]>.999) planeSamples++;
  }

  const positions = new Float32Array(validSamples * 3);
  const uvs = new Float32Array(validSamples * 2);
  const gridIndex = new Int32Array(n).fill(-1);
  let next = 0;
  for (let i=0; i<n; i++) {
    if (!z[i]) continue;
    gridIndex[i] = next;
    positions.set(world.subarray(3*i, 3*i+3), 3*next);
    uvs[2*next] = us[i%cols];
    uvs[2*next+1] = 1-vs[Math.floor(i/cols)];
    next++;
  }

  const indices = [];
  function emit(i,j,k) { indices.push(gridIndex[i],gridIndex[j],gridIndex[k]); }
  function continuous(i,j,k) {
    const low=Math.min(rawZ[i],rawZ[j],rawZ[k]), high=Math.max(rawZ[i],rawZ[j],rawZ[k]);
    return low>0 && high-low < Math.max(.055,low*.047);
  }
  const cells=new Uint8Array(nx*ny);
  for(let y=0; y<ny; y++) for(let x=0; x<nx; x++) {
    const i=y*cols+x, j=i+1, k=i+cols, l=k+1, cell=y*nx+x;
    if(!(rawZ[i] || rawZ[j] || rawZ[k] || rawZ[l])) continue;
    const crossA=continuous(i,k,j), crossB=continuous(j,k,l);
    const mainA=continuous(i,k,l), mainB=continuous(i,l,j);
    const nMain=Number(mainA)+Number(mainB), nCross=Number(crossA)+Number(crossB);
    const main=nMain>nCross || (nMain===nCross && Math.abs(rawZ[i]-rawZ[l])<Math.abs(rawZ[j]-rawZ[k]));
    const first=main?mainA:crossA, second=main?mainB:crossB;
    cells[cell]=Number(first)+2*Number(second)+4*Number(main);
    if(first) emit(i,k,main?l:j);
    if(second) {
      if(main) emit(i,l,j);
      else emit(j,k,l);
    }
  }
  const geometry=new BufferGeometry();
  geometry.setAttribute('position',new BufferAttribute(positions,3));
  geometry.setAttribute('uv',new BufferAttribute(uvs,2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  function at(u,v,confidenceOnly,out) {
    if(!(u>=0 && u<=1 && v>=0 && v<=1)) return confidenceOnly?0:null;
    const gx=gridCoordinate(u,cols), gy=gridCoordinate(v,rows);
    const x=Math.min(nx-1,Math.floor(gx)), y=Math.min(ny-1,Math.floor(gy));
    const dx=gx-x, dy=gy-y, flags=cells[y*nx+x], i=y*cols+x;
    let p1,p2,p3,w1,w2,w3,first;
    if(flags&4) {
      first=dx<=dy; p1=i; p2=first?i+cols:i+cols+1; p3=first?i+cols+1:i+1;
      w1=1-Math.max(dx,dy); w2=first?dy-dx:dy; w3=first?dx:dx-dy;
    } else {
      first=dx+dy<=1; p1=first?i:i+1; p2=i+cols; p3=first?i+1:i+cols+1;
      w1=first?1-dx-dy:1-dy; w2=first?dy:1-dx; w3=first?dx:dx+dy-1;
    }
    if(!(flags & (first?1:2))) return confidenceOnly?0:null;
    if(confidenceOnly) return w1*ground[p1]+w2*ground[p2]+w3*ground[p3];
    const d=1/(w1/z[p1]+w2/z[p2]+w3/z[p3]);
    return calibration.pointAtDepth(u,v,d,out);
  }
  return {
    geometry,
    pointAt:(u,v,out=new Vector3())=>at(u,v,false,out),
    groundConfidence:(u,v)=>at(u,v,true),
    statistics:{ grid:[cols,rows], validSamples, planeSamples, nearLimit,
      triangles:indices.length/3 },
    dispose(){ geometry.dispose(); },
  };
}
