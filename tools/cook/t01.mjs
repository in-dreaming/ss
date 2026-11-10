import { Document, NodeIO } from '@gltf-transform/core';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { COOKED, ROOT, log, readJson } from './util.mjs';

function boxGeometry() {
  const positions = [];
  const normals = [];
  const indices = [];
  const faces = [
    { n: [0, 0, 1], v: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    { n: [0, 0, -1], v: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
    { n: [1, 0, 0], v: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
    { n: [-1, 0, 0], v: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, 1, 0], v: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, -1, 0], v: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
  ];
  for (const face of faces) {
    const base = positions.length / 3;
    for (const vertex of face.v) {
      positions.push(...vertex);
      normals.push(...face.n);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { positions, normals, indices };
}

/** XYZ intrinsic Euler (radians) -> glTF quaternion [x, y, z, w]. */
function eulerToQuaternion([rx, ry, rz]) {
  const c1 = Math.cos(rx / 2);
  const c2 = Math.cos(ry / 2);
  const c3 = Math.cos(rz / 2);
  const s1 = Math.sin(rx / 2);
  const s2 = Math.sin(ry / 2);
  const s3 = Math.sin(rz / 2);
  return [
    s1 * c2 * c3 + c1 * s2 * s3,
    c1 * s2 * c3 - s1 * c2 * s3,
    c1 * c2 * s3 + s1 * s2 * c3,
    c1 * c2 * c3 - s1 * s2 * s3,
  ];
}

function sphereGeometry(segments = 24, rings = 16) {
  const positions = [];
  const normals = [];
  const indices = [];
  for (let ring = 0; ring <= rings; ring += 1) {
    const v = ring / rings;
    const phi = v * Math.PI;
    for (let segment = 0; segment <= segments; segment += 1) {
      const u = segment / segments;
      const theta = u * Math.PI * 2;
      const x = Math.sin(phi) * Math.cos(theta) * 0.5;
      const y = Math.cos(phi) * 0.5;
      const z = Math.sin(phi) * Math.sin(theta) * 0.5;
      positions.push(x, y, z);
      normals.push(x * 2, y * 2, z * 2);
    }
  }
  for (let ring = 0; ring < rings; ring += 1) {
    for (let segment = 0; segment < segments; segment += 1) {
      const a = ring * (segments + 1) + segment;
      const b = a + segments + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { positions, normals, indices };
}

export async function buildT01() {
  const spec = await readJson('scenes/procedural/T01.scene.json');
  const doc = new Document();
  const buffer = doc.createBuffer();
  const scene = doc.createScene('T01_color_bounce_box');
  const geometries = { box: boxGeometry(), sphere: sphereGeometry() };
  let meshes = 0;

  // P1.5: replay lightId values must reference an object id in this scene.
  // Record the binding inside the GLB so the asset is self-describing and
  // verify:p1 can check the GLB against T01.scene.json.
  const lightBindings = spec.objects
    .filter((object) => object.light)
    .map((object) => ({
      lightId: object.id,
      intensity: object.light.intensity,
      color: [...object.light.color],
    }));
  scene.setExtras({
    generator: 'enjin P1.5 procedural T01 cook',
    sourceScene: 'scenes/procedural/T01.scene.json',
    lightBindings,
  });

  for (const object of spec.objects) {
    if (!object.material || object.kind === 'fog_box') continue;
    const sphere = object.kind === 'sphere';
    const geometry = sphere ? geometries.sphere : geometries.box;
    const material = doc.createMaterial(`${object.id}_mat`)
      .setBaseColorFactor([...object.material.baseColor, object.material.alpha])
      .setMetallicFactor(object.material.metallic)
      .setRoughnessFactor(object.material.roughness)
      .setEmissiveFactor([...object.material.emissive])
      .setDoubleSided(object.material.doubleSided);
    if (object.material.alpha < 1) material.setAlphaMode('BLEND');

    const position = doc.createAccessor(`${object.id}_POSITION`)
      .setType('VEC3').setArray(new Float32Array(geometry.positions)).setBuffer(buffer);
    const normal = doc.createAccessor(`${object.id}_NORMAL`)
      .setType('VEC3').setArray(new Float32Array(geometry.normals)).setBuffer(buffer);
    const indices = doc.createAccessor(`${object.id}_INDICES`)
      .setType('SCALAR').setArray(new Uint32Array(geometry.indices)).setBuffer(buffer);
    const primitive = doc.createPrimitive()
      .setIndices(indices)
      .setAttribute('POSITION', position)
      .setAttribute('NORMAL', normal)
      .setMaterial(material);
    const mesh = doc.createMesh(object.id).addPrimitive(primitive);
    const node = doc.createNode(object.id)
      .setMesh(mesh)
      .setTranslation(object.transform.position)
      .setScale(object.transform.scale);
    if (object.transform.rotationEuler.some((angle) => angle !== 0)) {
      node.setRotation(eulerToQuaternion(object.transform.rotationEuler));
    }
    scene.addChild(node);
    meshes += 1;
  }

  const outDir = path.join(COOKED, 'procedural');
  await mkdir(outDir, { recursive: true });
  const outFile = path.join(outDir, 'T01.glb');
  await new NodeIO().write(outFile, doc);
  log(`T01 GLB written: ${path.relative(ROOT, outFile)} (${meshes} meshes)`);
  return outFile;
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('t01.mjs')) {
  await buildT01();
}
