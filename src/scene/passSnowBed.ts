import { MathUtils, Vector3, type BufferGeometry, type PerspectiveCamera } from 'three/webgpu';
import { countSnowAccess } from './passSnowExposure.js';
import { alpineSnowCapacityMm } from './alpineSnowHistory.js';

export function snowDrift(x: number, z: number) {
  return .5 + .25 * Math.sin(6.1*x + 2.7*z) + .25 * Math.sin(2.3*x - 5.1*z);
}

/** Fill between measured ground surfaces in XZ. As the bed rises, nearer
 * ground outside the original frame becomes visible on the same camera rays. */
export function createPassSnowBed(source: BufferGeometry, camera: PerspectiveCamera,
  floor: Float32Array, minX: number, minZ: number, cell: number, cols: number, rows: number,
  observed: { width:number; height:number; grid:Int32Array; support:Float32Array }) {
  const nearest = new Int32Array(floor.length).fill(-1);
  const grade = new Float32Array(floor.length), support = new Float32Array(floor.length);
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const k = j*cols+i;
    if (!Number.isFinite(floor[k])) continue;
    nearest[k] = k;
    const samples: number[] = [];
    for (let z = Math.max(0,j-2); z <= Math.min(rows-1,j+2); z++) {
      for (let x = Math.max(0,i-2); x <= Math.min(cols-1,i+2); x++) {
        const h = floor[z*cols+x]!;
        if (Math.abs(h - floor[k]!) < .24) samples.push(h);
      }
    }
    samples.sort((a,b)=>a-b);
    grade[k] = Math.min(floor[k]!,samples[Math.floor(samples.length*.30)]!);
    support[k] = MathUtils.smoothstep(samples.length,4,10);
  }
  // A nearest measured cell supplies a local grade estimate at small gaps
  // and at the camera-facing boundary. Interior gaps are bridged only across
  // neighbouring cells; extended strips outside the frustum are bounded.
  function propagate(step: number) {
    for (let j = step>0 ? 1 : rows-2; j>=0 && j<rows; j+=step) {
      for (let i = step>0 ? 1 : cols-2; i>=0 && i<cols; i+=step) {
        const k = j*cols+i;
        if (nearest[k] === k) continue;
        let current = nearest[k]!;
        let distance = current < 0 ? Infinity : (i-current%cols)**2+(j-Math.floor(current/cols))**2;
        for (const m of [k-step,k-step*cols,k-step*(cols+1)]) {
          const seed = nearest[m]!;
          if (seed < 0) continue;
          const d = (i-seed%cols)**2+(j-Math.floor(seed/cols))**2;
          if (d < distance) { distance=d; current=seed; }
        }
        nearest[k] = current;
      }
    }
  }
  propagate(1); propagate(-1);
  const points: number[] = [], test: number[] = [], rates: number[] = [], indices: number[] = [], normals: number[] = [];
  const vertex = new Int32Array(floor.length).fill(-1);
  const keys: number[] = [];
  const p = new Vector3(), measured = new Vector3(), referenceDepth = alpineSnowCapacityMm/1000;
  const focal = .5*observed.height*camera.projectionMatrix.elements[5]!;
  const sourcePosition = source.getAttribute('position');
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const k = j*cols+i, seed = nearest[k]!;
    if (seed < 0) continue;
    const d = cell * Math.hypot(i-seed%cols,j-Math.floor(seed/cols));
    if (d > .70) continue;
    const x = minX+i*cell, z = minZ+j*cell, drift = snowDrift(x,z);
    let y = grade[seed]! - (.007 + .006*drift);
    const eyeZ = -p.set(x,y,z).applyMatrix4(camera.matrixWorldInverse).z;
    // Beyond the well-sampled near field the measured relief already carries
    // the thin cover. Fade the gap fill while a full-depth rise shrinks from
    // eight to five samples in the calibrated depth camera.
    let weight = support[seed]! * MathUtils.smoothstep(focal*referenceDepth/eyeZ,5,8);
    if (weight<=0) continue;
    p.set(x,y,z).project(camera);
    if (Math.abs(p.x)<1 && Math.abs(p.y)<1) {
      if (d > .18) continue;
      const u=Math.floor((p.x+1)*.5*observed.width), v=Math.floor((1-p.y)*.5*observed.height);
      const id = observed.grid[v*observed.width+u]!;
      if (id < 0 || observed.support[id]! < .35) continue;
      const measuredZ = -measured.fromBufferAttribute(sourcePosition,id).applyMatrix4(camera.matrixWorldInverse).z;
      // No ground extends over a farther valley pixel simply because its XZ
      // cell lies beside a crest. A low nearby clast can still stand above
      // the inferred bed on the same ray.
      weight *= 1-MathUtils.smoothstep(Math.abs(eyeZ-measuredZ),.30,.66);
      if (weight<=0) continue;
    }
    y -= (1-weight)*referenceDepth;
    const rate = (.74 + .26*drift)*weight;
    vertex[k] = rates.length; keys.push(k);
    points.push(x,y,z); rates.push(rate);
    // A clast lower than the growing free surface ceases to intercept new
    // flakes there. Using the original rock-base access through full depth
    // would anchor a bare slot permanently at every overhanging pebble.
    test.push(x, y+referenceDepth*rate, z);
  }
  const access = countSnowAccess(source,new Float32Array(test),Array.from({length:rates.length},(_,i)=>i));
  const top = Float32Array.from(rates,(rate,i)=>points[i*3+1]! + referenceDepth*rate*access[i]!/5);
  // A snow slope can advance laterally into hollows, bounded by its angle of
  // repose. Rock still wins the hardware depth test wherever its top stands
  // above the continuous bed. Large sheltered regions retain their opening.
  function neighbourAt(k: number, dx: number, dz: number) {
    const x = k%cols + dx, z = Math.floor(k/cols) + dz;
    return x>=0 && x<cols && z>=0 && z<rows ? vertex[z*cols+x]! : -1;
  }
  const adjacent = [[-1,0],[1,0],[0,-1],[0,1]] as const;
  for (let sweep = 0; sweep < 2; sweep++) {
    const prior = top.slice();
    for (let i=0; i<rates.length; i++) {
      const limit = points[3*i+1]! + referenceDepth*rates[i]!;
      for (const [dx,dz] of adjacent) {
        const neighbour = neighbourAt(keys[i]!,dx,dz);
        if (neighbour>=0) top[i] = Math.max(top[i]!,Math.min(limit,prior[neighbour]! - .7*cell));
      }
    }
  }
  for (let i = 0; i < rates.length; i++) {
    const k=keys[i]!;
    rates[i] = Math.max(0,(top[i]! - points[3*i+1]!)/referenceDepth);
    const surface = (dx: number,dz: number) => top[neighbourAt(k,dx,dz)] ?? top[i]!;
    p.set(surface(-1,0)-surface(1,0),2*cell,surface(0,-1)-surface(0,1)).normalize();
    normals.push(p.x,p.y,p.z);
    if (k%cols===cols-1 || k>=floor.length-cols) continue;
    const a=i, b=vertex[k+1]!, c=vertex[k+cols]!, e=vertex[k+cols+1]!;
    if (b>=0 && c>=0) indices.push(a,c,b);
    if (b>=0 && c>=0 && e>=0) indices.push(b,c,e);
  }
  return {points,normals,rates,indices};
}
