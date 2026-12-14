// Find an open rim after welding UV seams for adjacency only. The render mesh
// retains its original UVs and normals, including the shoulder/body seam.
function openRims(geometry, indices) {
  const position = geometry.attributes.position;
  const welded = new Map(), representatives = [], ids = [];
  for (let i = 0; i < position.count; i++) {
    const key = [position.getX(i), position.getY(i), position.getZ(i)]
      .map(value => Math.round(value * 1e5)).join(',');
    if (!welded.has(key)) {
      welded.set(key, representatives.length);
      representatives.push(i);
    }
    ids.push(welded.get(key));
  }
  const stride = representatives.length, edges = new Map();
  for (let i = 0; i < indices.length; i += 3) {
    const tri = [ids[indices[i]], ids[indices[i+1]], ids[indices[i+2]]];
    if (new Set(tri).size !== 3) continue;
    for (let j = 0; j < 3; j++) {
      const a = tri[j], b = tri[(j+1)%3];
      const edge = Math.min(a,b)*stride+Math.max(a,b);
      edges.set(edge, (edges.get(edge) ?? 0)+1);
    }
  }
  const links = new Map();
  function link(a,b) {
    if (!links.has(a)) links.set(a, []);
    links.get(a).push(b);
  }
  for (const [edge, count] of edges) if (count === 1) {
    const a = Math.floor(edge/stride), b = edge%stride;
    link(a,b); link(b,a);
  }
  const visited = new Set(), loops = [];
  for (const start of links.keys()) {
    if (visited.has(start)) continue;
    let current = start, prev = -1;
    const loop = [];
    while (!visited.has(current) && links.get(current)?.length === 2) {
      visited.add(current);
      loop.push(representatives[current]);
      const next = links.get(current).find(id => id !== prev);
      prev = current; current = next;
    }
    if (current === start && loop.length >= 3) loops.push(loop);
  }
  return loops;
}

function rimOrientation(rim) {
  // Both loops start at the front of the throat and advance in the same
  // direction. Arc length accommodates the two different mesh resolutions.
  const area = rim.reduce((sum, {p}, i) => {
    const next = rim[(i+1)%rim.length].p;
    return sum + p.x*next.z-next.x*p.z;
  },0);
  if (area < 0) rim.reverse();
  const start = rim.reduce((a,b,i) => b.p.z > rim[a].p.z ? i : a,0);
  const result = [...rim.slice(start),...rim.slice(0,start)];
  const arc = [0];
  result.forEach(({p},i) => arc.push(arc[i]+p.distanceTo(result[(i+1)%result.length].p)));
  return {ring:result, arc:arc.map(value => value/arc.at(-1))};
}

function skinColors(THREE, mesh) {
  const image = mesh.material.map?.image, uv = mesh.geometry.attributes.uv;
  const result = new THREE.Color();
  if (!image || !uv) return () => mesh.material.color;
  const canvas = document.createElement('canvas');
  canvas.width = Math.min(image.width,512); canvas.height = Math.min(image.height,512);
  const ctx = canvas.getContext('2d', {willReadFrequently:true});
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  const pixels = ctx.getImageData(0,0,canvas.width,canvas.height).data;
  return i => {
    const u = uv.getX(i), v = mesh.material.map.flipY ? 1-uv.getY(i) : uv.getY(i);
    const x = Math.min(canvas.width-1,Math.max(0,Math.floor(u*canvas.width)));
    const y = Math.min(canvas.height-1,Math.max(0,Math.floor(v*canvas.height)));
    const offset = 4*(y*canvas.width+x);
    return result.setRGB(pixels[offset]/255,pixels[offset+1]/255,pixels[offset+2]/255,THREE.SRGBColorSpace)
      .multiply(mesh.material.color);
  };
}

export function fitEveNeck(THREE, actor, eveScene, headSocket) {
  const findSkin = (root, name) => {
    let skin;
    root.traverse(node => { if (node.isMesh && node.material?.name === name) skin = node; });
    if (!skin) throw Error('缺少试镜皮肤 ' + name);
    return skin;
  };
  const original = findSkin(actor,'Face skin'), face = findSkin(eveScene,'EVE skin');
  const geometry = original.geometry, position = geometry.attributes.position;
  const head = original.skeleton.bones.indexOf(headSocket.parent);
  if (head < 0) throw Error('颈部骨架缺少试镜头骨');
  // The FBX-derived mesh node has a 0.01 scale, but its weighted rest
  // positions are in metres. Invert the actual skinning transform for the
  // head joint rather than using the mesh node's transform on its own.
  const toOriginal = original.matrixWorld.clone().multiply(original.bindMatrixInverse)
    .multiply(headSocket.parent.matrixWorld).multiply(original.skeleton.boneInverses[head])
    .multiply(original.bindMatrix).invert().multiply(face.matrixWorld);
  const sourceIndex = mesh => mesh.geometry.index?.array ?? Array.from(
    {length:mesh.geometry.attributes.position.count},(_,i)=>i);
  const topCandidates = openRims(face.geometry,sourceIndex(face)).map(rim => rim.map(i => ({
    i, p:new THREE.Vector3().fromBufferAttribute(face.geometry.attributes.position,i).applyMatrix4(toOriginal),
  })));
  const meanY = rim => rim.reduce((sum,v)=>sum+v.p.y,0)/rim.length;
  const top = topCandidates.sort((a,b)=>meanY(a)-meanY(b))[0];
  if (!top) throw Error('EVE 脖根缺少开放边');
  const cutoff = Math.min(...top.map(v=>v.p.y)) - .004;
  const kept = [], originalIndex = sourceIndex(original);
  for (let i=0;i<originalIndex.length;i+=3) {
    const a=originalIndex[i], b=originalIndex[i+1], c=originalIndex[i+2];
    if (Math.max(position.getY(a),position.getY(b),position.getY(c)) <= cutoff) kept.push(a,b,c);
  }
  const lowerRims = openRims(geometry,kept).map(rim => rim.map(i=>({
    i,p:new THREE.Vector3().fromBufferAttribute(position,i),
  })));
  const lower = lowerRims.sort((a,b)=>meanY(b)-meanY(a))[0];
  if (!lower || lowerRims.length < 2) throw Error('Aera 颈肩裁切缺少闭合边 ' +
    JSON.stringify({cutoff, kept:kept.length, lower:lowerRims.map(r=>[r.length,meanY(r)]), upper:top.length,
      ymax:geometry.boundingBox?.max.y, ymin:geometry.boundingBox?.min.y}));
  geometry.setIndex(kept);

  // Both ends of the strip reuse their actual rim positions. At the top all
  // weights follow EVE's socket. At the bottom they match the animated collar.
  const bottom = rimOrientation(lower), upper = rimOrientation(top);
  // Match the lower neck to the body in albedo space. Use the two original
  // textures at the stitch rather than sampling a lit screenshot. The blend
  // dies out below the jaw, so facial features retain their source texture.
  const bodyColor = skinColors(THREE,original), faceColor = skinColors(THREE,face);
  const meanColor = (rim, read) => {
    const mean = new THREE.Color(0,0,0);
    for (const {i} of rim) mean.add(read(i));
    return mean.multiplyScalar(1/rim.length);
  };
  const from = meanColor(upper.ring,faceColor), to = meanColor(bottom.ring,bodyColor);
  const ratio = new THREE.Color(...['r','g','b'].map(k =>
    THREE.MathUtils.clamp(to[k]/Math.max(from[k],.01),.35,1.8)));
  const maxY = Math.max(...upper.ring.map(({p})=>p.y));
  const pivot = upper.ring.reduce((v,{p})=>v.add(p),new THREE.Vector3())
    .multiplyScalar(1/upper.ring.length);
  const heading = p => Math.atan2(p.z-pivot.z,p.x-pivot.x);
  const ordered = upper.ring.map(({p})=>({angle:heading(p),y:p.y})).sort((a,b)=>a.angle-b.angle);
  ordered.push({angle:ordered[0].angle + 2*Math.PI,y:ordered[0].y});
  const tint = new THREE.Color(), samplePoint = new THREE.Vector3();
  const adjustAt = p => {
    if (p.y >= maxY+.045) return tint.setRGB(1,1,1);
    let angle=heading(p);
    if (angle<ordered[0].angle) angle += 2*Math.PI;
    let k=1;
    while (k<ordered.length-1 && ordered[k].angle < angle) k++;
    const a=ordered[k-1], b=ordered[k];
    const y=THREE.MathUtils.lerp(a.y,b.y,(angle-a.angle)/Math.max(b.angle-a.angle,1e-6));
    const blend=1-THREE.MathUtils.smoothstep(p.y,y,y+.045);
    return tint.setRGB(1,1,1).lerp(ratio,blend);
  };
  const sourcePos=face.geometry.attributes.position;
  const multipliers=new Float32Array(sourcePos.count*3);
  for(let i=0;i<sourcePos.count;i++){
    samplePoint.fromBufferAttribute(sourcePos,i).applyMatrix4(toOriginal);
    adjustAt(samplePoint).toArray(multipliers,3*i);
  }
  face.geometry.setAttribute('color',new THREE.Float32BufferAttribute(multipliers,3));
  face.material=face.material.clone();
  face.material.vertexColors=true;
  const vertices = [], normals = [], colors = [], bones = [], weights = [], triangles = [];
  const normal = new THREE.Vector3(), normalMatrix = new THREE.Matrix3().getNormalMatrix(toOriginal);
  for (const [rim,mesh] of [[bottom.ring,original],[upper.ring,face]]) {
    const sample = mesh===face ? faceColor : bodyColor;
    for (const {i,p} of rim) {
      vertices.push(p.x,p.y,p.z);
      normal.fromBufferAttribute(mesh.geometry.attributes.normal,i);
      if (mesh===face) normal.applyNormalMatrix(normalMatrix);
      normals.push(normal.x,normal.y,normal.z);
      const color = sample(i).clone();
      if(mesh===face) color.multiply(adjustAt(p));
      colors.push(color.r,color.g,color.b);
      for (let k=0;k<4;k++) {
        bones.push(mesh===face ? head : geometry.attributes.skinIndex.getComponent(i,k));
        weights.push(mesh===face ? Number(k===0) : geometry.attributes.skinWeight.getComponent(i,k));
      }
    }
  }
  const n=bottom.ring.length, m=upper.ring.length;
  for (let b=0,t=0; b<n || t<m;) {
    const low=b%n, high=n+t%m;
    if (b<n && (t===m || bottom.arc[b+1] <= upper.arc[t+1])) {
      triangles.push(low,high,(++b)%n);
    } else {
      triangles.push(low,high,n+(++t)%m);
    }
  }
  const strip = new THREE.BufferGeometry();
  for (const [name,array] of [['position',vertices],['normal',normals],['color',colors]]) {
    strip.setAttribute(name,new THREE.Float32BufferAttribute(array,3));
  }
  strip.setAttribute('skinIndex',new THREE.Uint16BufferAttribute(bones,4));
  strip.setAttribute('skinWeight',new THREE.Float32BufferAttribute(weights,4));
  strip.setIndex(triangles);
  const bridge = new THREE.SkinnedMesh(strip,new THREE.MeshStandardMaterial({
    name:'EVE neck transition',vertexColors:true,roughness:.64,
  }));
  bridge.name='Skinned neck seam';
  bridge.position.copy(original.position); bridge.quaternion.copy(original.quaternion); bridge.scale.copy(original.scale);
  original.parent.add(bridge);
  bridge.bindMode=original.bindMode;
  bridge.bind(original.skeleton,original.bindMatrix);
}
