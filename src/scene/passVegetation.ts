import {
  BufferAttribute, BufferGeometry, Color, DataTexture, DoubleSide, Group, InstancedMesh, LinearFilter,
  Matrix4, Mesh, MeshStandardMaterial, RGBAFormat, type InstancedBufferGeometry,
} from 'three/webgpu';

/** Reuse the planted sites, tuft geometry and botanical tissue from the fixed-camera
 * scene. Standard instance transforms allow the native depth, shadow and material
 * passes to draw the same silhouettes without the WebGL-specific vertex shader.
 */
export async function createPassVegetation(base: string, camera: unknown, surface: unknown, plate: HTMLImageElement) {
  const groundUrl = base+'ground.mjs', floraUrl = base+'flora.mjs';
  const [ground, flora] = await Promise.all([
    import(/* @vite-ignore */ groundUrl) as Promise<{buildGroundSites(c: unknown, s: unknown, i: HTMLImageElement): unknown[]}>,
    import(/* @vite-ignore */ floraUrl) as Promise<{createFlora(sites: unknown[]): {
      group: Group; update(state: Record<string,number>): void; dispose(): void;
    }}>,
  ]);
  const planted = flora.createFlora(ground.buildGroundSites(camera, surface, plate));
  planted.update({ density:.56, flowers:.36, wind:0, time:0 });
  const group = new Group();
  group.name = 'Alpine grass and wildflowers';
  const palette = new Uint8Array(32 * 8 * 4);
  // Linear reflectance of dry grass, stalks and the four flowering families.
  const low = [[.066,.077,.037],[.07,.096,.032],[.07,.096,.032],[.19,.14,.36],[.56,.35,.071],
    [.58,.32,.066],[.56,.54,.40],[.22,.15,.05]];
  const high = [[.30,.22,.082],[.24,.19,.071],[.24,.19,.071],[.49,.40,.68],[.76,.56,.18],
    [.81,.60,.16],[.78,.74,.61],[.40,.31,.144]];
  for (let y=0;y<8;y++) for (let x=0;x<32;x++) {
    const t = x/31, j = 4*(y*32+x);
    for (let k=0;k<3;k++) palette[j+k] = Math.round(255*(low[y]![k]!*(1-t)+high[y]![k]!*t));
    palette[j+3] = 255;
  }
  const map = new DataTexture(palette,32,8,RGBAFormat);
  map.minFilter = map.magFilter = LinearFilter;
  map.needsUpdate = true;
  const material = new MeshStandardMaterial({ map, roughness:.88, side:DoubleSide });
  material.name = 'Pass alpine grass and petals';
  const matrix = new Matrix4();
  const tint = new Color();
  const batches: {mesh: InstancedMesh; phases: Float32Array}[] = [];
  let instances = 0;
  for (const object of planted.group.children) {
    const old = object as Mesh<InstancedBufferGeometry>;
    if (!old.isMesh || !/^(grass|flowers) /.test(old.name)) continue;
    const input = old.geometry, count = input.instanceCount;
    if (!count) continue;
    const geometry = new BufferGeometry();
    geometry.setIndex(input.index!.clone());
    for (const a of ['position','normal']) geometry.setAttribute(a, input.getAttribute(a).clone());
    const tissue = input.getAttribute('tissue'), coords = new Float32Array(tissue.count*2);
    for (let i=0;i<tissue.count;i++) {
      coords[2*i] = (.5 + 31*(.65*tissue.getY(i)+.35*tissue.getZ(i))) / 32;
      coords[2*i+1] = (.5 + Math.round(tissue.getX(i))) / 8;
    }
    geometry.setAttribute('uv', new BufferAttribute(coords,2));
    const mesh = new InstancedMesh(geometry, material, count);
    mesh.name = old.name;
    const roots = input.getAttribute('root'), pose = input.getAttribute('sitePose');
    const substrate = input.getAttribute('substrate');
    const phases = new Float32Array(3*count);
    for (let i=0;i<count;i++) {
      const scale = pose.getZ(i), c = pose.getX(i)*scale, s = pose.getY(i)*scale;
      const x = roots.getX(i), z = roots.getZ(i);
      matrix.set(c,0,-s,x, 0,scale,0,roots.getY(i), s,0,c,z, 0,0,0,1);
      mesh.setMatrixAt(i,matrix);
      // Local reflectance of the photographed turf tints every planted clump.
      // Flowers keep more of their petal pigment than blades do.
      const share = old.name.startsWith('grass') ? .43 : .10;
      tint.setRGB(1-share + share*substrate.getX(i)/.15, 1-share + share*substrate.getY(i)/.13,
        1-share + share*substrate.getZ(i)/.055);
      mesh.setColorAt(i,tint);
      phases[3*i] = x*.73 + z*.39;
      phases[3*i+1] = x*1.42 - z*.71 + pose.getW(i)*1.6;
      phases[3*i+2] = scale;
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.receiveShadow = true;
    group.add(mesh);
    batches.push({mesh, phases});
    instances += count;
  }
  planted.dispose();
  let lastTime = NaN, lastStrength = NaN;
  function updateWind(seconds: number, strength: number) {
    if (seconds === lastTime && strength === lastStrength) return;
    lastTime = seconds;
    lastStrength = strength;
    for (const {mesh, phases} of batches) {
      const matrices = mesh.instanceMatrix.array;
      for (let i=0;i<mesh.count;i++) {
        // Shear local up so silhouettes bend while every calibrated root stays planted.
        const bend = strength * phases[3*i+2]! * (.38
          + .44 * Math.sin(phases[3*i]! - seconds*1.57)
          + .18 * Math.sin(phases[3*i+1]! - seconds*2.24));
        matrices[16*i+4] = .45*bend;
        matrices[16*i+6] = .16*bend;
      }
      mesh.instanceMatrix.needsUpdate = true;
    }
  }
  return {group, instances, updateWind, dispose() {
    for (const m of group.children) {
      const mesh = m as InstancedMesh;
      mesh.geometry.dispose();
      mesh.dispose();
    }
    map.dispose();
    material.dispose();
  }};
}
