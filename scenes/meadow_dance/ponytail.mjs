const base = new URL('../../assets/character/body/eve-screen-test/ponytail/', import.meta.url);

async function fetchAsset(url, cache) {
  const response = await fetch(url,{cache});
  if (!response.ok) throw Error('马尾模拟资源读取失败 ' + url.pathname);
  return response;
}

async function sha256(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  return Array.from(digest, b=>b.toString(16).padStart(2,'0')).join('');
}

async function verifiedBytes(file, hash, reload) {
  const url = new URL(file,base);
  url.searchParams.set('sha256',hash);
  const bytes = await (await fetchAsset(url,reload ? 'reload' : 'default')).arrayBuffer();
  if (await sha256(bytes) !== hash) throw Error('马尾模拟资源散列不匹配 ' + file);
  return bytes;
}

async function loadCapture(motion) {
  for (let attempt=0; attempt<2; attempt++) {
    const cache = await (await fetchAsset(new URL('cache.json',base),'no-store')).json();
    const proxyHash = cache.inputs?.['assets/character/body/eve-screen-test/ponytail/proxy.json'];
    if (cache.schema !== 'ss-eve-ponytail-nedo/1' || cache.v3Active !== true ||
        cache.model !== 'tiny_nedo_v3_w32' || cache.file !== 'centers.f32.bin' ||
        cache.space !== 'EVE GLB local metres; frame/station/XYZ, float32 little endian' ||
        !/^[0-9a-f]{64}$/.test(cache.sha256) || !/^[0-9a-f]{64}$/.test(proxyHash) ||
        cache.frameCount !== motion.frameCount || !Number.isFinite(cache.frameTime) ||
        Math.abs(cache.frameTime-motion.frameTime)>1e-6) {
      throw Error('马尾缓存的 tinyNeDO 模型、坐标单位或动作版本不匹配');
    }
    const mid = cache.midpoints;
    if (mid !== undefined && (!mid || mid.file !== 'midpoints.f32.bin' ||
        mid.sampleCount !== cache.frameCount-1 || !/^[0-9a-f]{64}$/.test(mid.sha256))) {
      throw Error('马尾半帧碰撞缓存与《飞天》不匹配');
    }
    try {
      const [centers,proxyBytes,midpoints] = await Promise.all([
        verifiedBytes(cache.file,cache.sha256,attempt>0),
        verifiedBytes('proxy.json',proxyHash,attempt>0),
        mid ? verifiedBytes(mid.file,mid.sha256,attempt>0) : null,
      ]);
      return { cache, centers, midpoints, proxy:JSON.parse(new TextDecoder().decode(proxyBytes)) };
    } catch (error) {
      // A bake may replace the two files between reads. Re-read the manifest
      // and both versioned resources together once before reporting failure.
      if (attempt) throw error;
    }
  }
}

function copyAttribute(attribute) {
  const result = new Float32Array(attribute.count * attribute.itemSize);
  for (let i = 0; i < attribute.count; i++) {
    for (let k = 0; k < attribute.itemSize; k++) {
      result[i * attribute.itemSize + k] = attribute.getComponent(i,k);
    }
  }
  return result;
}

// Shortest tangent rotations produce a parallel-transport frame along the
// curve. Rebuild it from the pinned root each time, including random seeks.
function transport(THREE, points, frames, restTangent) {
  const last = frames.length - 1;
  const prev = new THREE.Vector3(), next = new THREE.Vector3(), delta = new THREE.Quaternion();
  for (let i = 0; i <= last; i++) {
    // Use the first fixed segment for both pins. Interior tangent bisectors
    // smooth the downstream card bends without rotating the anchored collar.
    const a = Math.max(0,i-1)*3, b = Math.min(last, i < 2 ? 1 : i+1)*3;
    next.set(points[b]-points[a],points[b+1]-points[a+1],points[b+2]-points[a+2]);
    if (next.lengthSq() < 1e-12) next.copy(i ? prev : restTangent);
    else next.normalize();
    if (i) frames[i].copy(frames[i-1]).premultiply(delta.setFromUnitVectors(prev,next));
    else frames[0].setFromUnitVectors(restTangent,next);
    prev.copy(next);
  }
}

export function createPonytailBinding(THREE, mesh, proxy) {
  const geometry = mesh.geometry, source = geometry.getAttribute('position');
  const stationCount = proxy.stationCount;
  if (source.count !== proxy.vertexCount || stationCount < 3 || proxy.pinCount !== 2 ||
      proxy.restCenters.length !== stationCount) throw Error('原马尾网格与代理不匹配');
  const rest = Float32Array.from(proxy.restCenters.flat()), centers = rest.slice();
  const attributes = {};
  for (const name of ['position','normal','tangent']) {
    const original = geometry.getAttribute(name);
    if (!original) continue;
    const values = copyAttribute(original);
    const attribute = new THREE.BufferAttribute(values.slice(),original.itemSize).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute(name,attribute);
    attributes[name] = { values, attribute };
  }
  const position = attributes.position, normal = attributes.normal, tangent = attributes.tangent;
  const count = source.count, segment = new Uint16Array(count), weight = new Float32Array(count);
  const residual = new Float32Array(count*3);
  for (let i=0; i<count; i++) {
    const offset = i*3, x = position.values[offset], y = position.values[offset+1], z = position.values[offset+2];
    let closest = Infinity;
    for (let j=0; j<stationCount-1; j++) {
      const k = j*3, dx = rest[k+3]-rest[k], dy = rest[k+4]-rest[k+1], dz = rest[k+5]-rest[k+2];
      const ax = x-rest[k], ay = y-rest[k+1], az = z-rest[k+2];
      const w = Math.min(1,Math.max(0,(ax*dx + ay*dy + az*dz)/(dx*dx + dy*dy + dz*dz)));
      const rx = ax-dx*w, ry = ay-dy*w, rz = az-dz*w;
      const d = rx*rx + ry*ry + rz*rz;
      if (d >= closest) continue;
      closest = d;
      segment[i] = j; weight[i] = w;
      residual[offset] = rx; residual[offset+1] = ry; residual[offset+2] = rz;
    }
  }
  const originTangent = new THREE.Vector3(rest[3]-rest[0],rest[4]-rest[1],rest[5]-rest[2]).normalize();
  const frames = () => Array.from({length:stationCount},()=>new THREE.Quaternion());
  const restInv = frames(), rotations = frames();
  transport(THREE,rest,restInv,originTangent);
  for (const frame of restInv) frame.invert();
  const q = new THREE.Quaternion(), p = new THREE.Vector3();
  const bounds = geometry.boundingBox ??= new THREE.Box3();
  const sphere = geometry.boundingSphere ??= new THREE.Sphere();
  const dirty = () => {
    for (const {attribute} of Object.values(attributes)) attribute.needsUpdate = true;
    bounds.getBoundingSphere(sphere);
  };
  function apply() {
    transport(THREE,centers,rotations,originTangent);
    for (let j=0; j<stationCount; j++) rotations[j].multiply(restInv[j]).normalize();
    bounds.makeEmpty();
    for (let i=0; i<count; i++) {
      const j = segment[i], w = weight[i], v = 3*i, k = 3*j;
      // The centre is interpolated separately so rotating a wide cross
      // section never collapses it the way a blend of two matrices could.
      q.copy(rotations[j]).slerp(rotations[j+1],w);
      p.fromArray(residual,v).applyQuaternion(q);
      p.x += centers[k] + (centers[k+3]-centers[k])*w;
      p.y += centers[k+1] + (centers[k+4]-centers[k+1])*w;
      p.z += centers[k+2] + (centers[k+5]-centers[k+2])*w;
      p.toArray(position.attribute.array,v);
      bounds.expandByPoint(p.fromArray(position.attribute.array,v));
      if (normal) p.fromArray(normal.values,v).applyQuaternion(q).toArray(normal.attribute.array,v);
      if (tangent) p.fromArray(tangent.values,4*i).applyQuaternion(q).toArray(tangent.attribute.array,4*i);
    }
    dirty();
  }
  function restore() {
    centers.set(rest);
    for (const {values,attribute} of Object.values(attributes)) attribute.array.set(values);
    geometry.computeBoundingBox();
    dirty();
  }
  return { mesh, centers, apply, restore, stationAtVertex:i=>segment[i]+weight[i] };
}

export async function loadPonytail(THREE, eveScene, motion) {
  const {cache,centers,midpoints,proxy} = await loadCapture(motion);
  const validCenters = points => Array.isArray(points) && points.length === proxy.stationCount &&
    points.every(p=>Array.isArray(p) && p.length === 3 && p.every(Number.isFinite));
  if (proxy.schema !== 'ss-eve-ponytail-proxy/1' || proxy.units !== 'metres' ||
      proxy.space !== 'EVE replacement.scene local, +Y up, +Z forward' ||
      !Number.isInteger(proxy.stationCount) || proxy.stationCount < 3 ||
      cache.pinCount !== proxy.pinCount || cache.stationCount !== proxy.stationCount ||
      !validCenters(proxy.restCenters) || !validCenters(cache.restCenters) ||
      cache.restCenters.some((p,j)=>p.some((v,k)=>Math.abs(v-proxy.restCenters[j][k])>1e-5))) {
    throw Error('马尾代理、NeDO 缓存与《飞天》版本不匹配');
  }
  const mesh = eveScene.getObjectByName(proxy.mesh);
  if (!mesh?.isMesh) throw Error('缺少 EVE 原马尾发片 ' + proxy.mesh);
  const stride = 3*cache.stationCount;
  if (centers.byteLength !== cache.frameCount*stride*Float32Array.BYTES_PER_ELEMENT ||
      (midpoints && midpoints.byteLength !== (cache.frameCount-1)*stride*Float32Array.BYTES_PER_ELEMENT) ||
      await sha256(copyAttribute(mesh.geometry.getAttribute('position'))) !== proxy.positionsSha256) {
    throw Error('马尾缓存尺寸或发片绑定版本不匹配');
  }
  const binary = new Float32Array(centers);
  const between = midpoints ? new Float32Array(midpoints) : null;
  if (!binary.every(Number.isFinite) || (between && !between.every(Number.isFinite))) {
    throw Error('马尾 NeDO 缓存尺寸或坐标错误');
  }
  const binding = createPonytailBinding(THREE,mesh,proxy);
  const pins = binding.centers.slice(0,3*proxy.pinCount);
  function sample(seconds) {
    const time = Math.max(0,Math.min(cache.frameCount-1,seconds/motion.frameTime));
    const index = Math.floor(time), fraction = time-index;
    const a = index*stride, b = Math.min(index+1,cache.frameCount-1)*stride;
    const hasMidpoint = between !== null && index < cache.frameCount-1;
    const start = hasMidpoint && fraction >= .5 ? between : binary;
    const end = hasMidpoint && fraction < .5 ? between : binary;
    const endOffset = end === between ? a : b;
    const w = hasMidpoint ? (fraction < .5 ? 2*fraction : 2*fraction-1) : fraction;
    binding.centers.set(pins);
    for (let i=pins.length; i<stride; i++) {
      binding.centers[i] = start[a+i] + (end[endOffset+i]-start[a+i])*w;
    }
    binding.apply();
  }
  return {...binding,sample};
}
