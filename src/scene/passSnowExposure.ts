import { DataTexture, LinearFilter, RGBAFormat, Vector3, type BufferGeometry } from 'three/webgpu';

interface NearSurface {
  geometry: BufferGeometry;
}
interface Silhouette { referenceSize: [number, number]; outline: [number, number][] }

function isInside(x: number, y: number, outline: [number, number][]) {
  let inside = false;
  for (let i=0,j=outline.length-1; i<outline.length; j=i++) {
    const [ax,ay] = outline[j]!, [bx,by] = outline[i]!;
    if ((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax) inside=!inside;
  }
  return inside;
}

// Project each triangle along the fall direction onto XZ. Binning is only an
// acceleration structure: the height hit is evaluated at the exact receiver
// coordinate by barycentric interpolation, without quantising to a shadow texel.
function countOpenRays(geometry: BufferGeometry, points: Float32Array, valid: number[],
  openness: Uint8Array, driftX: number, driftZ: number) {
  const p = geometry.getAttribute('position'), index = geometry.getIndex()!;
  const vx = new Float32Array(p.count), vy = new Float32Array(p.count), vz = new Float32Array(p.count);
  let minX=Infinity,minZ=Infinity,maxX=-Infinity,maxZ=-Infinity;
  for(let i=0;i<p.count;i++){
    const y=p.getY(i), x=p.getX(i)-driftX*y, z=p.getZ(i)-driftZ*y;
    vx[i]=x; vy[i]=y; vz[i]=z;
    minX=Math.min(x,minX);maxX=Math.max(x,maxX);minZ=Math.min(z,minZ);maxZ=Math.max(z,maxZ);
  }
  const cell=.055, nx=1+Math.floor((maxX-minX)/cell), nz=1+Math.floor((maxZ-minZ)/cell);
  const bins: (number[] | undefined)[] = new Array(nx*nz);
  const inverseArea = new Float64Array(index.count/3), top = new Float32Array(index.count/3);
  const ids = index.array;
  for(let t=0;t<inverseArea.length;t++) {
    const a=ids[3*t]!,b=ids[3*t+1]!,c=ids[3*t+2]!;
    const ax=vx[a]!,bx=vx[b]!,cx=vx[c]!,az=vz[a]!,bz=vz[b]!,cz=vz[c]!;
    const det=(bx-ax)*(cz-az)-(bz-az)*(cx-ax);
    if(Math.abs(det)<1e-10) continue;
    inverseArea[t]=1/det; top[t]=Math.max(vy[a]!,vy[b]!,vy[c]!);
    const x0=Math.max(0,Math.floor((Math.min(ax,bx,cx)-minX)/cell));
    const x1=Math.min(nx-1,Math.floor((Math.max(ax,bx,cx)-minX)/cell));
    const z0=Math.max(0,Math.floor((Math.min(az,bz,cz)-minZ)/cell));
    const z1=Math.min(nz-1,Math.floor((Math.max(az,bz,cz)-minZ)/cell));
    for(let iz=z0;iz<=z1;iz++) for(let ix=x0;ix<=x1;ix++) (bins[iz*nx+ix]??=[]).push(t);
  }
  for(const i of valid) {
    const y=points[3*i+1]!,x=points[3*i]!-driftX*y,z=points[3*i+2]!-driftZ*y;
    const ix=Math.floor((x-minX)/cell), iz=Math.floor((z-minZ)/cell);
    // ~one input depth pixel at the cairn. Surface self-hits and sub-pixel
    // jitter should not shelter snow. Opposite ledges are centimetres apart.
    const lift=.012, origin=y+lift;
    let blocked=false;
    if(ix>=0&&ix<nx&&iz>=0&&iz<nz) {
      const candidates=bins[iz*nx+ix];
      if(candidates) for(const t of candidates) {
        if(top[t]!<=origin) continue;
        const a=ids[3*t]!,b=ids[3*t+1]!,c=ids[3*t+2]!;
        const ax=vx[a]!,az=vz[a]!,dx=x-ax,dz=z-az, inv=inverseArea[t]!;
        const wb=(dx*(vz[c]!-az)-dz*(vx[c]!-ax))*inv;
        const wc=((vx[b]!-ax)*dz-(vz[b]!-az)*dx)*inv;
        if(wb<-.00001||wc<-.00001||wb+wc>1.00001) continue;
        const hit=vy[a]! + wb*(vy[b]!-vy[a]!) + wc*(vy[c]!-vy[a]!);
        if(hit>origin){blocked=true;break;}
      }
    }
    if(!blocked) openness[i]=openness[i]!+1;
  }
}

/** Number of unobstructed fall directions, out of five, at each supplied
 * world point. Also used where deep snow reveals ground outside the plate. */
export function countSnowAccess(geometry: BufferGeometry, points: Float32Array, valid: number[]) {
  const result = new Uint8Array(points.length/3);
  for (const [dx,dz] of [[0,0],[.06,0],[-.06,0],[0,.06],[0,-.06]] as const)
    countOpenRays(geometry,points,valid,result,dx,dz);
  return result;
}

/**
 * Fixed-camera receiver properties, in the same top-left coordinates as
 * optical-axis depth: sky openness, encoded normal.y, support, valid sample.
 * All near triangles can shelter a receiver, including the static flag rig.
 */
export function createPassSnowExposure(near: NearSurface, width: number, height: number,
  sampleNormal: (u:number,v:number,out:Vector3)=>boolean, cairn: Silhouette) {
  const data=new Uint8Array(4*width*height), points=new Float32Array(3*width*height);
  const valid:number[]=[];
  const p=new Vector3(),n=new Vector3();
  const pos=near.geometry.getAttribute('position'),uv=near.geometry.getAttribute('uv');
  const cairnVertices=new Uint8Array(pos.count);
  const [rw,rh]=cairn.referenceSize, polygon=cairn.outline;
  const xMin=Math.min(...polygon.map(q=>q[0])),xMax=Math.max(...polygon.map(q=>q[0]));
  const yMin=Math.min(...polygon.map(q=>q[1])),yMax=Math.max(...polygon.map(q=>q[1]));
  // Near vertices retain the measured position even if a neighbouring depth
  // discontinuity prevented triangulation. This also serves the plate fallback
  // that fills those native G-buffer gaps. Near geometry still uses GL UVs here.
  for(let j=0;j<pos.count;j++) {
    const u=uv.getX(j),v=1-uv.getY(j);
    const x=Math.min(width-1,Math.floor(width*u)),y=Math.min(height-1,Math.floor(height*v)),i=y*width+x;
    if(!sampleNormal(u,v,n))continue;
    p.fromBufferAttribute(pos,j);
    p.toArray(points,3*i);valid.push(i);
    const sx=rw*u,sy=rh*v;
    const isCairn=sx>=xMin&&sx<=xMax&&sy>=yMin&&sy<=yMax&&isInside(sx,sy,polygon);
    cairnVertices[j]=Number(isCairn);
    // The pass has a calibrated zero-height support plane. Allow the low
    // vegetation, gravel and small rocks standing on that plane. The measured
    // cairn silhouette adds its elevated stones. This rejects raised banner
    // fabric and upright pole from this single, jointly textured photo mesh.
    const groundSupport=Math.max(0,Math.min(1,(.40-p.y)/.10));
    data[4*i+1]=Math.round(127.5*(1+n.y));
    data[4*i+2]=Math.round(255*(isCairn?1:groundSupport));
    data[4*i+3]=255;
  }
  const openness = countSnowAccess(near.geometry,points,valid);
  for(const i of valid)data[4*i]=openness[i]!*51;
  const texture=new DataTexture(data,width,height,RGBAFormat);
  texture.minFilter=texture.magFilter=LinearFilter;
  texture.needsUpdate=true;
  return {texture,cairnVertices};
}
