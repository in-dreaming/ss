import {
  BufferAttribute, BufferGeometry, Color, DoubleSide, MathUtils, Mesh, MeshStandardMaterial,
  type DataTexture, type PerspectiveCamera,
} from 'three/webgpu';
import { createPassSnowBed, snowDrift } from './passSnowBed.js';
import { alpineSnowCapacityMm } from './alpineSnowHistory.js';

/** A shutter-independent morph of a closed snow cap on measured rock ledges and
 * a snow bed among the gravel. The ordinary opaque passes see the same vertices
 * as the visibility and shadow passes. All distances here are world metres. */
export function createPassSnowVolume(source: BufferGeometry, exposure: DataTexture, cairn: Uint8Array, camera: PerspectiveCamera) {
  const sourcePos = source.getAttribute('position'), uv = source.getAttribute('uv');
  const normal = source.getAttribute('normal'), triangles = source.index!.array;
  const { width, height, data } = exposure.image;
  if (!data) throw Error('雪层缺少近场遮挡数据');
  const n = sourcePos.count;
  const grid = new Int32Array(width * height).fill(-1), texel = new Int32Array(n);
  const support = new Float32Array(n), openness = new Float32Array(n), upness = new Float32Array(n);
  const retention = new Float32Array(n), baseY = new Float32Array(n);
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = sourcePos.getX(i), z = sourcePos.getZ(i);
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
    const u = Math.min(width - 1, Math.floor(uv.getX(i) * width));
    const v = Math.min(height - 1, Math.floor((1 - uv.getY(i)) * height));
    const k = 4 * (v * width + u);
    texel[i] = k / 4; grid[k / 4] = i;
    if (!data[k + 3]) continue;
    openness[i] = Number(data[k]) / 255;
    upness[i] = Math.max(0, Number(data[k + 1]) / 127.5 - 1);
    support[i] = Number(data[k + 2]) / 255;
  }

  // Estimate the local ground beneath pebbles from the lowest measured points
  // of 8 cm neighbourhoods. Interpolation keeps the level continuous across
  // cells. Tall rocks still get their thin coating on the original material.
  const cell = .08;
  minX -= .8; maxX += .8; minZ -= .8; maxZ += .8;
  const columns = Math.ceil((maxX - minX) / cell) + 2, rows = Math.ceil((maxZ - minZ) / cell) + 2;
  const floor = new Float32Array(columns * rows).fill(Infinity);
  for (let i = 0; i < n; i++) {
    if (cairn[i] || support[i]! < .35) continue;
    const ix = Math.round((sourcePos.getX(i) - minX) / cell), iz = Math.round((sourcePos.getZ(i) - minZ) / cell);
    const k = iz * columns + ix;
    floor[k] = Math.min(floor[k]!, sourcePos.getY(i));
  }
  function groundFloor(x: number, y: number, z: number) {
    const gx = (x - minX) / cell, gz = (z - minZ) / cell;
    const ix = Math.floor(gx), iz = Math.floor(gz), dx = gx - ix, dz = gz - iz;
    let sum = 0, weight = 0;
    for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
      const h = floor[(iz + j) * columns + ix + k]!;
      if (!Number.isFinite(h)) continue;
      const w = (k ? dx : 1 - dx) * (j ? dz : 1 - dz);
      sum += w * h; weight += w;
    }
    return weight > 0 ? MathUtils.clamp(sum / weight, y - .22, y) : y;
  }
  for (let i = 0; i < n; i++) {
    const x = sourcePos.getX(i), y = sourcePos.getY(i), z = sourcePos.getZ(i);
    const up = upness[i]!, opening = openness[i]!, available = opening * support[i]!;
    // Broad undulations provide a world-locked, continuous fill level. The
    // first few millimetres occupy pore space before the opaque layer emerges.
    const drift = snowDrift(x,z);
    const pores = .004 + .006 * drift;
    if (cairn[i]) {
      retention[i] = available * up * up * MathUtils.smoothstep(up, .06, .81);
      baseY[i] = y - pores;
    } else {
      const floorY = groundFloor(x, y, z);
      // Smooth photographed roughness towards the bed under deep snow, so
      // protruding clasts disappear at their own height above local ground.
      retention[i] = available * (.61 + .26 * drift + .13 * up);
      baseY[i] = floorY - pores;
    }
  }

  // Normals and sky access change at individual depth pixels. Smooth within
  // a *single physical ledge* before extracting its cap contour. Sampling
  // across a step would incorrectly transfer snow into the shelf below it.
  const smoothedCatch = retention.slice();
  for (let i = 0; i < n; i++) {
    if (!cairn[i] || openness[i]! < .15) continue;
    const k = texel[i]!, x = sourcePos.getX(i), y = sourcePos.getY(i), z = sourcePos.getZ(i);
    let total = 0, weighted = 0;
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      const j = grid[k + width * dy + dx] ?? -1;
      if (j < 0 || !cairn[j] || openness[j]! < .15) continue;
      const distance = Math.hypot(x - sourcePos.getX(j), z - sourcePos.getZ(j));
      const heightDifference = Math.abs(y - sourcePos.getY(j));
      const weight = Math.max(0, 1 - distance/.06) * Math.max(0, 1 - heightDifference/.026);
      weighted += weight * retention[j]!; total += weight;
    }
    smoothedCatch[i] = weighted / total;
  }
  retention.set(smoothedCatch);
  const topSource: number[] = [], topIndex: number[] = [], remap = new Int32Array(n).fill(-1);
  const rimTriangles: number[] = [];
  // Ignore isolated near-pixel islands. The original grain coating can still
  // frost them, whereas a deep independent cap needs a finite supporting slab.
  const component = Int32Array.from({length:n}, (_, i) => i), count = new Uint32Array(n);
  function root(i: number) {
    while (component[i] !== i) { component[i] = component[component[i]!]!; i = component[i]!; }
    return i;
  }
  const boundary = new Map<number, [number, number]>();
  function vertex(i: number) {
    if (remap[i]! < 0) { remap[i] = topSource.length; topSource.push(i); }
    return remap[i]!;
  }
  function markEdge(a: number, b: number) {
    const key = Math.min(a, b) * n + Math.max(a, b);
    if (!boundary.delete(key)) boundary.set(key, [a, b]);
  }
  let cairnTopTriangles = 0;
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i]!, b = triangles[i + 1]!, c = triangles[i + 2]!;
    if (cairn[a] !== cairn[b] || cairn[b] !== cairn[c]) continue;
    const minCatch = Math.min(retention[a]!, retention[b]!, retention[c]!);
    if (minCatch < (cairn[a] ? .16 : .045)) continue;
    if (cairn[a]) {
      if ((retention[a]! + retention[b]! + retention[c]!) / 3 < .265) continue;
      // A downward-facing depth fold cannot be a cap, even where the normal
      // map averages two faces on opposite sides of the same silhouette.
      const bx = sourcePos.getX(b) - sourcePos.getX(a), bz = sourcePos.getZ(b) - sourcePos.getZ(a);
      const cx = sourcePos.getX(c) - sourcePos.getX(a), cz = sourcePos.getZ(c) - sourcePos.getZ(a);
      if (bz * cx <= bx * cz) continue;
      rimTriangles.push(a,b,c);
      component[root(b)] = root(a); component[root(c)] = root(a);
      continue;
    }
    topIndex.push(vertex(a), vertex(b), vertex(c));
  }
  for (let t = 0; t < rimTriangles.length; t+=3) count[root(rimTriangles[t]!)]!++;
  const neighbours = new Map<number, Set<number>>();
  function connect(a: number,b: number) {
    const adjacent = neighbours.get(a) ?? new Set<number>();
    adjacent.add(b); neighbours.set(a, adjacent);
  }
  for (let t = 0; t < rimTriangles.length; t+=3) {
    const a = rimTriangles[t]!, b = rimTriangles[t+1]!, c = rimTriangles[t+2]!;
    if (count[root(a)]! < 18) continue;
    topIndex.push(vertex(a),vertex(b),vertex(c)); cairnTopTriangles++;
    for (const [u,v] of [[a,b],[b,c],[c,a]] as const) { markEdge(u,v); connect(u,v); connect(v,u); }
  }
  // On each connected cap, settle grain-height variations across neighbouring
  // triangles. The mean is taken on absolute elevation at full depth so an
  // isolated point on an angular support does not sprout a vertical spike.
  const settled = new Float32Array(n), fullDepth = alpineSnowCapacityMm/1000;
  for (const i of neighbours.keys()) settled[i] = baseY[i]! + fullDepth * retention[i]!;
  for (let step = 0; step < 5; step++) {
    const previous = settled.slice();
    for (const [i, adjacent] of neighbours) {
      let total = 0;
      for (const j of adjacent) total += previous[j]!;
      settled[i] = .45 * previous[i]! + .55 * total / adjacent.size;
    }
  }
  for (const i of neighbours.keys()) retention[i] = MathUtils.clamp((settled[i]! - baseY[i]!) / fullDepth, .10, 1);

  // Average edge normals around each boundary vertex. A slightly rounded lip
  // and a closed wall connect the free surface back to its supporting ledge.
  const rimX = new Float32Array(n), rimZ = new Float32Array(n);
  const outline = new Map<number, number[]>();
  function outlineEdge(a: number, b: number) {
    const ring = outline.get(a);
    if (ring) ring.push(b);
    else outline.set(a,[b]);
  }
  for (const [a, b] of boundary.values()) {
    const dx = sourcePos.getX(b) - sourcePos.getX(a), dz = sourcePos.getZ(b) - sourcePos.getZ(a);
    const length = Math.hypot(dx, dz);
    if (length < 1e-7) continue;
    for (const i of [a, b]) { rimX[i]! -= dz/length; rimZ[i]! += dx/length; }
    outlineEdge(a,b); outlineEdge(b,a);
  }
  const rimShiftX = new Float32Array(n), rimShiftZ = new Float32Array(n);
  for (const [i, adjacent] of outline) {
    if (adjacent.length !== 2) continue;
    const [a,b] = adjacent as [number,number];
    rimShiftX[i] = .43 * ((sourcePos.getX(a)+sourcePos.getX(b))/2 - sourcePos.getX(i));
    rimShiftZ[i] = .43 * ((sourcePos.getZ(a)+sourcePos.getZ(b))/2 - sourcePos.getZ(i));
  }
  // Smooth outward-facing normals along each contour. Individual registration
  // pixel edges would otherwise create alternating light and dark stripes.
  for (let step = 0; step < 4; step++) {
    const oldX = rimX.slice(), oldZ = rimZ.slice();
    for (const [i, adjacent] of outline) {
      if (adjacent.length !== 2) continue;
      const [a,b] = adjacent as [number,number];
      rimX[i] = .5*oldX[i]! + .25*(oldX[a]! + oldX[b]!);
      rimZ[i] = .5*oldZ[i]! + .25*(oldZ[a]! + oldZ[b]!);
    }
  }
  const pos: number[] = [], deltas: number[] = [], normals: number[] = [];
  const indices = [...topIndex];
  function addVertex(i: number, y: number, outward: number, lift: number, nx: number, ny: number, nz: number) {
    const radius = Math.hypot(rimX[i]!, rimZ[i]!) || 1;
    const length = Math.hypot(nx, ny, nz) || 1;
    pos.push(sourcePos.getX(i) + rimShiftX[i]!, y, sourcePos.getZ(i) + rimShiftZ[i]!);
    deltas.push(outward * rimX[i]! / radius, lift, outward * rimZ[i]! / radius);
    normals.push(nx/length, ny/length, nz/length);
    return pos.length / 3 - 1;
  }
  for (const i of topSource) {
    const radial = Math.hypot(rimX[i]!, rimZ[i]!);
    const rim = radial > 1e-6;
    const catchRate = retention[i]!;
    // The cap is softer and closer to level than the angular source stone.
    const normalShare = cairn[i] ? .5 : .24;
    const nx = normalShare * normal.getX(i) + (rim ? .25 * rimX[i]! / radial : 0);
    const nz = normalShare * normal.getZ(i) + (rim ? .25 * rimZ[i]! / radial : 0);
    addVertex(i, baseY[i]!, rim ? .05 * catchRate : 0, catchRate * (rim ? .94 : 1),
      nx, 1 - normalShare + normalShare * Math.max(0, normal.getY(i)), nz);
  }
  const liftedTopCount = pos.length / 3;
  const bed = createPassSnowBed(source,camera,floor,minX,minZ,cell,columns,rows,{width,height,grid,support});
  for (let i=0; i<bed.rates.length; i++) {
    pos.push(bed.points[3*i]!,bed.points[3*i+1]!,bed.points[3*i+2]!);
    normals.push(bed.normals[3*i]!,bed.normals[3*i+1]!,bed.normals[3*i+2]!);
    deltas.push(0,bed.rates[i]!,0);
  }
  for (const index of bed.indices) indices.push(liftedTopCount+index);
  for (const [a, b] of boundary.values()) {
    const edgeX = sourcePos.getX(b) - sourcePos.getX(a), edgeZ = sourcePos.getZ(b) - sourcePos.getZ(a);
    const len = Math.hypot(edgeX, edgeZ) || 1, nx = -edgeZ/len, nz = edgeX/len;
    const end = (i: number) => {
      const originalY = sourcePos.getY(i), catchRate = retention[i]!;
      const radius = Math.hypot(rimX[i]!,rimZ[i]!);
      const sx = radius < 1e-5 ? nx : rimX[i]!/radius;
      const sz = radius < 1e-5 ? nz : rimZ[i]!/radius;
      const mid = addVertex(i, baseY[i]!, .105 * catchRate, .52 * catchRate, sx, .14, sz);
      const foot = addVertex(i, originalY - .003, 0, 0, sx, 0, sz);
      return [remap[i]!, mid, foot] as const;
    };
    const A = end(a), B = end(b);
    indices.push(A[0], A[1], B[1], A[0], B[1], B[0], A[1], A[2], B[2], A[1], B[2], B[1]);
  }

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  geometry.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
  geometry.setIndex(indices);
  // One metre per unit influence. The same GPU morph runs for the shadow map,
  // G-buffer, velocity and occlusion. Time edits require no vertex uploads.
  const offsets = new Float32Array(deltas);
  geometry.morphTargetsRelative = true;
  geometry.morphAttributes.position = [new BufferAttribute(offsets, 3)];
  geometry.computeBoundingSphere();
  const material = new MeshStandardMaterial({ color: new Color(.83, .88, .93), roughness: .93, side: DoubleSide });
  const mesh = new Mesh(geometry, material);
  mesh.name = 'Accumulated snow on gravel and layered cairn';
  mesh.castShadow = mesh.receiveShadow = true;
  geometry.setDrawRange(0, 0);
  let loadMm = 0;
  const update = (mm: number) => {
    loadMm = Math.max(0, mm);
    mesh.morphTargetInfluences![0] = loadMm / 1000;
    geometry.setDrawRange(0, loadMm > 4 ? indices.length : 0);
  };
  let lastStatsLoad = -1;
  const stats = { sourceGrid: [width, height], groundTopTriangles: (topIndex.length + bed.indices.length) / 3 - cairnTopTriangles,
    cairnTopTriangles, cairnSideTriangles: boundary.size * 4, referenceLoadMm: 0, maxGroundRiseMm: 0, maxCairnRiseMm: 0 };
  return { mesh, update, get stats() {
    if (loadMm !== lastStatsLoad) {
      lastStatsLoad = loadMm;
      stats.referenceLoadMm = loadMm;
      stats.maxGroundRiseMm = 0; stats.maxCairnRiseMm = 0;
      for (let j = 0; j < liftedTopCount; j++) {
        const i = topSource[j]!, rise = offsets[j*3+1]! * loadMm + 1000 * (baseY[i]! - sourcePos.getY(i));
        if (cairn[i]) stats.maxCairnRiseMm = Math.max(stats.maxCairnRiseMm, rise);
        else stats.maxGroundRiseMm = Math.max(stats.maxGroundRiseMm, rise);
      }
    }
    return { ...stats };
  }, dispose() { geometry.dispose(); material.dispose(); } };
}
