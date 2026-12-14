// The fitted GLB has the Aera rest pose in actor-space metres. Reuse its
// authored UVs, submeshes, PBR materials, joint weights and inverse binds.
// Only the bone objects change: the live bones are animated by Feitian.
export function mountDiaochanCostume(THREE, actor, source) {
  actor.updateMatrixWorld(true);
  source.updateMatrixWorld(true);
  const bones = new Map();
  actor.traverse(node => { if (node.isBone) bones.set(node.name,node); });
  const parts = [];
  source.traverse(node => { if (node.isMesh) parts.push(node); });
  if (!parts.length) throw Error('貂蝉舞衣没有渲染网格');
  const group = new THREE.Group();
  group.name = 'DW8 Diao Chan costume';
  const skeletons = new Map();
  for (const part of parts) {
    if (!part.isSkinnedMesh) throw Error('貂蝉舞衣缺少 Aera 蒙皮 ' + part.name);
    const original = part.skeleton;
    let live = skeletons.get(original);
    if (!live) {
      const liveBones = original.bones.map(bone => {
        const target = bones.get(bone.name);
        if (!target) throw Error('貂蝉舞衣需要缺失的 Aera 骨骼 ' + bone.name);
        return target;
      });
      live = new THREE.Skeleton(liveBones,original.boneInverses.map(m=>m.clone()));
      skeletons.set(original,live);
    }
    group.attach(part);
    part.bind(live,part.bindMatrix);
  }
  for (const original of skeletons.keys()) original.dispose();
  actor.add(group);
  const skirt = parts.find(part => part.userData.costumePart === 'skirt') ??
    parts.find(part => /skirt|qunbai|qunpian|裙/i.test(part.name));
  return { group, skirt };
}
