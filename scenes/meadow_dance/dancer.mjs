import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { loadFeitian } from '../../assets/character/dance/feitian-demo/motion/player.js';
import { createGarment } from '../../assets/character/dance/feitian-demo/free-fit/garment/garment.mjs';
import { loadClothCache } from '../../assets/character/dance/feitian-demo/free-fit/physics/playback.js';
import { loadSkinContact } from '../../assets/character/dance/feitian-demo/free-fit/skin-contact/playback.mjs';
import { attachDanceShoes } from './shoes.mjs';

const characterAssets = new URL('../../assets/character/', import.meta.url);
async function readJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('缺少舞者资源 ' + url.pathname);
  return response.json();
}

// Same linear blend as SkinnedMesh, measured on every vertex of the rendered shoe.
// Only the lowest vertex needs a full XYZ transform.
function shoeProbe(mesh) {
  const { position, skinIndex, skinWeight } = mesh.geometry.attributes;
  const points = new Float64Array(3 * position.count);
  const joints = new Uint16Array(4 * position.count);
  const weights = new Float64Array(joints.length);
  const used = new Set();
  const vertex = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    vertex.fromBufferAttribute(position, i).applyMatrix4(mesh.bindMatrix).toArray(points, 3 * i);
    for (let k = 0; k < 4; k++) {
      const slot = 4 * i + k;
      joints[slot] = skinIndex.getComponent(i, k);
      weights[slot] = skinWeight.getComponent(i, k);
      if (weights[slot]) used.add(joints[slot]);
    }
  }
  const matrices = new Float64Array(mesh.skeleton.bones.length * 16);
  const transform = new THREE.Matrix4();
  const sole = new THREE.Vector3();
  return () => {
    for (const j of used) {
      transform.multiplyMatrices(mesh.skeleton.bones[j].matrixWorld, mesh.skeleton.boneInverses[j]);
      transform.toArray(matrices, j * 16);
    }
    let min = Infinity;
    let id = 0;
    for (let i = 0; i < position.count; i++) {
      const x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
      let height = 0;
      for (let k = 4 * i; k < 4 * i + 4; k++) {
        const w = weights[k];
        if (!w) continue;
        const j = 16 * joints[k];
        height += w * (matrices[j + 1] * x + matrices[j + 5] * y + matrices[j + 9] * z + matrices[j + 13]);
      }
      if (height < min) { id = i; min = height; }
    }
    sole.set(0, 0, 0);
    for (let k = 4 * id; k < 4 * id + 4; k++) {
      if (!weights[k]) continue;
      transform.fromArray(matrices, joints[k] * 16);
      vertex.fromArray(points, 3 * id).applyMatrix4(transform);
      sole.addScaledVector(vertex, weights[k]);
    }
    return sole;
  };
}

export async function loadDancer({ applyContactTravel = true, dancerHead = 'aera', hairMode = 'rigid', costume = 'feitian', costumeContact = true } = {}) {
  if (hairMode !== 'rigid' && hairMode !== 'tinyNeDO') throw Error('不支持的马尾模式 ' + hairMode);
  if (costume !== 'feitian' && costume !== 'diaochan-dw8') throw Error('不支持的舞衣 ' + costume);
  const originalWardrobe = costume === 'feitian';
  const loader = new GLTFLoader();
  const [aera, clothing, cache, fit, clearance, contactTravel] = await Promise.all([
    loader.loadAsync(new URL('body/metahuman_hanfu/hanfu-dancer.glb', characterAssets).href),
    loader.loadAsync(new URL(originalWardrobe ? 'dance/feitian-demo/wardrobe-study/feitian-garments.glb' :
      'cloth/diaochan-dw8/garments.glb', characterAssets).href),
    originalWardrobe ? loadClothCache() : null, readJson(new URL('body/metahuman_hanfu/verification/fitting.json', characterAssets)),
    readJson(new URL('./foot-clearance.json', import.meta.url)),
    applyContactTravel ? readJson(new URL('./foot-travel.json', import.meta.url)) : null,
  ]);
  const group = new THREE.Group();
  group.name = 'Aera at the pass';
  const stage = new THREE.Group();
  const basis = new THREE.Group();
  group.add(stage);
  stage.add(basis);
  basis.scale.setScalar(fit.fittingActorScale);
  basis.position.fromArray(fit.fittingActorOffset);
  const actor = aera.scene;
  // Define the socket in the character's rest-space metres (+Y up, +Z face).
  // The MetaHuman bone's rest axes are rotated and its local units are cm.
  actor.updateMatrixWorld(true);
  const headBone = actor.getObjectByName('head');
  if (!headBone?.isBone) throw Error('Aera 缺少头骨');
  const headSocket = new THREE.Group();
  headSocket.name = 'Portrait head socket';
  const restAtHead = new THREE.Matrix4().makeTranslation(...headBone.getWorldPosition(new THREE.Vector3()).toArray());
  headSocket.matrix.copy(headBone.matrixWorld).invert().multiply(restAtHead);
  headSocket.matrixAutoUpdate = false;
  headBone.add(headSocket);
  let eveScene;
  if (dancerHead === 'eve') {
    const [replacement, anchors, { fitEveNeck }] = await Promise.all([
      loader.loadAsync(new URL('body/eve-screen-test/eve-head.glb', characterAssets).href),
      readJson(new URL('body/eve-screen-test/anchors.json', characterAssets)),
      import('./eve-neck.mjs'),
    ]);
    actor.traverse(mesh => {
      if (mesh.isMesh && /^(Teeth$|Eyes$|Eyelashes$|Hair \||Hairpin \|)/.test(mesh.material.name)) mesh.visible = false;
    });
    headSocket.add(replacement.scene);
    actor.updateMatrixWorld(true);
    // Both heads now rotate about Aera's animated pivot. Align the visual
    // eye midpoint as well, so the portrait aim and horizon eyeline match.
    const eyes = ['FACIAL_L_Eye','FACIAL_R_Eye'].map(name => actor.getObjectByName(name));
    if (eyes.some(eye => !eye?.isBone)) throw Error('Aera 缺少眼球标定骨骼');
    const targetEye = eyes[0].getWorldPosition(new THREE.Vector3())
      .lerp(eyes[1].getWorldPosition(new THREE.Vector3()), .5);
    const sourceEye = new THREE.Vector3().fromArray(anchors.eyeCenters.left)
      .lerp(new THREE.Vector3().fromArray(anchors.eyeCenters.right), .5);
    replacement.scene.position.add(headSocket.worldToLocal(targetEye).sub(sourceEye));
    actor.updateMatrixWorld(true);
    fitEveNeck(THREE, actor, replacement.scene, headSocket);
    eveScene = replacement.scene;
  }
  const diaochan = originalWardrobe ? null :
    (await import('./diaochan-costume.mjs')).mountDiaochanCostume(THREE,actor,clothing.scene);
  basis.add(actor);
  group.updateMatrixWorld(true);
  const [shoes, garment, motion] = await Promise.all([
    attachDanceShoes(actor), diaochan ?? createGarment(THREE, actor, clothing.scene), loadFeitian(actor),
  ]);
  const ponytail = eveScene && hairMode === 'tinyNeDO'
    ? await (await import('./ponytail.mjs')).loadPonytail(THREE,eveScene,motion)
    : undefined;
  const skirtContact = diaochan && costumeContact
    ? await (await import('./diaochan-skirt-contact.mjs')).loadDiaochanSkirtContact(THREE,diaochan,motion)
    : undefined;
  let activeHairMode = ponytail ? 'tinyNeDO' : 'rigid';
  let hairSeconds = 0;
  function setHairMode(mode) {
    if (mode === activeHairMode) return;
    if (mode === 'rigid') ponytail?.restore();
    else if (mode === 'tinyNeDO' && ponytail) ponytail.sample(hairSeconds);
    else throw Error('马尾模式未载入 ' + mode);
    activeHairMode = mode;
  }
  let restoreLook;
  if (originalWardrobe && new URLSearchParams(globalThis.location?.search).get('dancerLook') === 'feitian') {
    const { applyFeitianLook } = await import('./feitian-look.mjs');
    restoreLook = await applyFeitianLook(THREE, garment);
  }
  if ((cache && (cache.frameCount !== motion.frameCount || cache.frameTime !== motion.frameTime ||
      cache.vertexCount * 3 !== garment.proxy.rest.length || !cache.v3Active)) ||
      clearance.samples.length !== motion.frameCount || clearance.frameTime !== motion.frameTime ||
      !(clearance.metresPerUnit > 0) || !clearance.samples.every(Number.isFinite)) {
    throw new Error('舞者地面校准、衣裙与《飞天》动作版本不匹配');
  }
  if (originalWardrobe) stage.add(garment.group);
  if (contactTravel && (contactTravel.xz.length !== 2 * motion.frameCount ||
      contactTravel.frameTime !== motion.frameTime || !(contactTravel.metresPerUnit > 0))) {
    throw new Error('水平落脚轨迹与动作版本不匹配');
  }
  const skirt = diaochan ? diaochan.skirt : garment.group.getObjectByName('split-skirt');
  const contact = originalWardrobe ? await loadSkinContact(THREE, skirt, cache) : null;
  let body;
  const poseSkeletons = new Set();
  group.traverse(node => {
    if (!node.isMesh) return;
    if (node.isSkinnedMesh) poseSkeletons.add(node.skeleton);
    if (node.isSkinnedMesh && node.material?.name === 'Body skin') body = node;
    node.frustumCulled = false;
    node.castShadow = node.material?.name !== 'Eyelashes';
  });
  const targets = originalWardrobe ? new Float32Array(garment.proxy.rest.length) : null;
  const simulated = targets ? new Float32Array(targets.length) : null;
  const probeLeft = shoeProbe(shoes.left);
  const probeRight = shoeProbe(shoes.right);
  const feet = { left: new THREE.Vector3(), right: new THREE.Vector3() };
  let sourceClearance = 0;

  function apply(seconds) {
    const t = THREE.MathUtils.clamp(seconds, 0, motion.duration);
    // The garment transfer and contact cache are defined in the original fitting
    // stage. Isolate it during evaluation, then place body, shoes and cloth together.
    stage.matrixWorldAutoUpdate = false;
    stage.matrixWorld.identity();
    try {
      motion.apply(t);
      skirtContact?.apply(t);
      if (originalWardrobe) {
        garment.sampleTargets(targets);
        cache.apply(t, targets, simulated);
        garment.apply(targets, simulated, cache.sampleBelt(t, targets));
        contact.apply(t);
      }
      if (activeHairMode === 'tinyNeDO') ponytail.sample(t);
      hairSeconds = t;
      feet.left.copy(probeLeft());
      feet.right.copy(probeRight());
      const frame = Math.min(motion.frameCount - 1, t / motion.frameTime);
      const index = Math.floor(frame);
      const next = Math.min(index + 1, motion.frameCount - 1);
      const fraction = frame - index;
      sourceClearance = THREE.MathUtils.lerp(clearance.samples[index], clearance.samples[next], fraction) * clearance.metresPerUnit;
      stage.position.y = sourceClearance - Math.min(feet.left.y, feet.right.y);
      if (contactTravel) {
        const { xz, metresPerUnit } = contactTravel;
        stage.position.x = THREE.MathUtils.lerp(xz[2 * index], xz[2 * next], fraction) * metresPerUnit;
        stage.position.z = THREE.MathUtils.lerp(xz[2 * index + 1], xz[2 * next + 1], fraction) * metresPerUnit;
      }
    } finally {
      stage.matrixWorldAutoUpdate = true;
      group.updateWorldMatrix(true, false);
      group.updateMatrixWorld(true);
      // Skinning nodes normally update each skeleton at most once per browser
      // frame. Scrubbing can submit another pose within that same frame.
      for (const skeleton of poseSkeletons) skeleton.update();
    }
  }
  function measureSoles() {
    group.updateWorldMatrix(true, true);
    const left = feet.left.clone().applyMatrix4(stage.matrixWorld);
    const right = feet.right.clone().applyMatrix4(stage.matrixWorld);
    const floor = group.getWorldPosition(new THREE.Vector3()).y;
    const close = y => y - floor <= .002;
    const support = close(left.y) ? (close(right.y) ? 'both' : 'left') : close(right.y) ? 'right' : 'airborne';
    return { left, right, lowerY: Math.min(left.y, right.y), support,
      sourceClearance: sourceClearance * group.getWorldScale(new THREE.Vector3()).y, liftCorrection: stage.position.y };
  }
  function dispose() {
    restoreLook?.();
    const textures = new Set(), materials = new Set(), geometries = new Set(), skeletons = new Set();
    for (const object of [group, clothing.scene]) object.traverse(mesh => {
      if (!mesh.isMesh) return;
      geometries.add(mesh.geometry);
      if (mesh.skeleton) skeletons.add(mesh.skeleton);
      for (const mat of [].concat(mesh.material)) {
        materials.add(mat);
        for (const value of Object.values(mat)) if (value?.isTexture) textures.add(value);
      }
    });
    for (const item of [...skeletons, ...textures, ...materials, ...geometries]) item.dispose();
    group.removeFromParent();
  }
  apply(0);
  return {
    group, actor, body, shoes, skirt, garment, cache, contact, motion, headSocket, dancerHead, costume,
    clothMode: originalWardrobe ? 'tinyNeDO' : skirtContact ? 'skinned-contact' : 'skinned',
    skirtContact,
    ponytail, setHairMode, get hairMode() { return activeHairMode; },
    duration: motion.duration, frameTime: motion.frameTime, frameCount: motion.frameCount,
    apply, measureSoles, dispose,
  };
}
