import * as THREE from 'three';

export async function attachDanceShoes(actor) {
  let body;
  actor.traverse(node => { if (node.isSkinnedMesh && node.material.name === 'Body skin') body = node; });
  if (!body) throw new Error('找不到 Aera 的身体蒙皮');
  const response = await fetch(new URL('./dance-shoes.json', import.meta.url));
  if (!response.ok) throw new Error('舞鞋加载失败 ' + response.status);
  const fitted = await response.json();
  const material = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: .84, metalness: .02, side: THREE.DoubleSide, name: '绛色软底舞鞋',
  });
  const upper = new THREE.Color(0x773f46), welt = new THREE.Color(0x493638), edge = new THREE.Color(0xcfab82);
  const shoes = {};
  for (const [side, data] of Object.entries(fitted)) {
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(data.indices);
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.positions, 3));
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(data.joints, 4));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(data.weights, 4));
    const colors = [];
    for (let i = 0; i < data.trim.length; i++) {
      const height = data.positions[i * 3 + 1];
      const color = upper.clone().lerp(welt, 1 - THREE.MathUtils.smoothstep(height, .001, .007));
      color.lerp(edge, 1 - THREE.MathUtils.smoothstep(data.trim[i], .0009, .0024));
      colors.push(color.r, color.g, color.b);
    }
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    const shoe = new THREE.SkinnedMesh(geometry, material);
    shoe.name = 'dance-slipper-' + side;
    shoe.position.copy(body.position);
    shoe.quaternion.copy(body.quaternion);
    shoe.scale.copy(body.scale);
    shoe.bindMode = body.bindMode;
    shoe.bind(body.skeleton, body.bindMatrix);
    shoe.castShadow = shoe.receiveShadow = true;
    shoe.frustumCulled = false;
    body.parent.add(shoe);
    shoes[side] = shoe;
  }
  return shoes;
}
