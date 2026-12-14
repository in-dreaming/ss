// Corrections were measured against Aera's actual deformed body in the fitting
// stage. Convert each vector through that vertex's blended skin Jacobian so
// the original material, UVs, skinned draw and scene shadows remain intact.
const folder = new URL('../../assets/character/cloth/diaochan-dw8/',import.meta.url);

export async function loadDiaochanSkirtContact(THREE, garment, motion) {
  const descriptor = await fetch(new URL('skirt-contact.json',folder),{cache:'no-store'});
  if (!descriptor.ok) throw Error('貂蝉裙摆贴体缓存读取失败');
  const manifest = await descriptor.json();
  if (manifest.frameCount !== motion.frameCount || manifest.frameTime !== motion.frameTime ||
      !/^[a-f0-9]{64}$/.test(manifest.sha256)) throw Error('貂蝉裙摆缓存与动作版本不匹配');
  const url = new URL(manifest.file,folder);
  url.searchParams.set('sha256',manifest.sha256);
  const response = await fetch(url);
  if (!response.ok) throw Error('貂蝉裙摆贴体位移读取失败');
  const bytes = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  if (Array.from(hash,v=>v.toString(16).padStart(2,'0')).join('') !== manifest.sha256) {
    throw Error('貂蝉裙摆位移校验失败');
  }
  const offsets = new Float32Array(bytes);
  const draws = [], palettes = new Map();
  let stride = 0;
  function bind(mesh, sources) {
    if (!mesh?.isSkinnedMesh || mesh.bindMode !== THREE.AttachedBindMode) throw Error('裙片缺少活动蒙皮');
    const g = mesh.geometry, attr = g.attributes;
    if (attr.position.count !== sources.length || !attr.normal) throw Error('裙片与贴体顶点不匹配 '+mesh.name);
    const position = attr.position.clone(), normal = attr.normal.clone();
    position.setUsage(THREE.DynamicDrawUsage); normal.setUsage(THREE.DynamicDrawUsage);
    const originalNormal = attr.normal.clone();
    g.setAttribute('position',position); g.setAttribute('normal',normal);
    g.computeVertexNormals();
    const geometricNormal = normal.clone();
    const rest = position.clone();
    if (!palettes.has(mesh.skeleton)) {
      palettes.set(mesh.skeleton,Array.from(mesh.skeleton.bones,()=>new THREE.Matrix3()));
    }
    draws.push({mesh,g,position,normal,originalNormal,geometricNormal,rest,sources,
      invBind:new THREE.Matrix3().setFromMatrix4(mesh.bindMatrix).invert(), palette:palettes.get(mesh.skeleton)});
  }
  for (const part of manifest.parts) {
    const mesh = garment.group.getObjectByName(part.mesh);
    const map = new Int32Array(mesh.geometry.attributes.position.count).fill(-1);
    part.active.forEach((v,i)=>{map[v]=stride+3*i;});
    bind(mesh,map);
    bind(garment.group.getObjectByName(part.inner),Int32Array.from(part.innerToActive,i=>stride+3*i));
    stride+=3*part.active.length;
  }
  if (offsets.length!==motion.frameCount*stride || !offsets.every(Number.isFinite)) {
    throw Error('貂蝉裙摆位移尺寸或坐标无效');
  }
  const matrix = new THREE.Matrix4(), skin = new THREE.Matrix3();
  const shift = new THREE.Vector3(), base = new THREE.Vector3(), n = new THREE.Vector3();
  const q = new THREE.Quaternion();
  function apply(seconds) {
    const f = Math.max(0,Math.min(motion.frameCount-1,seconds/motion.frameTime));
    const first = Math.floor(f), w = f-first, a = first*stride, b = Math.min(first+1,motion.frameCount-1)*stride;
    for (const [skeleton,palette] of palettes) {
      skeleton.bones.forEach((bone,i)=>palette[i].setFromMatrix4(matrix.multiplyMatrices(bone.matrixWorld,skeleton.boneInverses[i])));
    }
    for (const draw of draws) {
      const {mesh,position,sources,rest,normal} = draw;
      const {skinIndex,skinWeight} = mesh.geometry.attributes;
      for (let i=0;i<position.count;i++) {
        const k=sources[i];
        if (k<0) continue;
        shift.fromArray(offsets,a+k).lerp(base.fromArray(offsets,b+k),w);
        skin.elements.fill(0);
        for(let l=0;l<4;l++) {
          const weight=skinWeight.getComponent(i,l);
          if (!weight) continue;
          const joint=draw.palette[skinIndex.getComponent(i,l)].elements;
          for(let element=0;element<9;element++)skin.elements[element]+=weight*joint[element];
        }
        shift.applyMatrix3(skin.invert()).applyMatrix3(draw.invBind).add(base.fromBufferAttribute(rest,i));
        position.setXYZ(i,shift.x,shift.y,shift.z);
      }
      position.needsUpdate=true;
      draw.g.computeVertexNormals();
      // Retain the author's normal offsets across smooth seams and lining.
      for(let i=0;i<position.count;i++) {
        q.setFromUnitVectors(base.fromBufferAttribute(draw.geometricNormal,i),n.fromBufferAttribute(normal,i));
        n.fromBufferAttribute(draw.originalNormal,i).applyQuaternion(q);
        normal.setXYZ(i,n.x,n.y,n.z);
      }
      normal.needsUpdate=true;
    }
  }
  return {apply,sha256:manifest.sha256};
}
