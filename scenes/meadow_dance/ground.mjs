import { MathUtils, Vector3 } from 'three';

function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), state | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
  };
}

function readGroundPixels(image) {
  const width = 768;
  const height = Math.round(width * image.naturalHeight / image.naturalWidth);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  return (u, v) => {
    const x = Math.round(Math.max(0, Math.min(1, u)) * (width - 1));
    const y = Math.round(Math.max(0, Math.min(1, v)) * (height - 1));
    const offset = 4 * (y * width + x);
    return [pixels[offset], pixels[offset + 1], pixels[offset + 2]];
  };
}

const toLinear = Array.from({ length: 256 }, (_, i) => {
  const x = i / 255;
  return x <= .04045 ? x / 12.92 : Math.pow((x + .055) / 1.055, 2.4);
});

// Sample in square metres on the walkable plane, then attach the accepted roots
// to the same photographed surface that occludes the grass and supports the dancer.
export function buildGroundSites({ camera }, surface, image, seed = 431554475) {
  const radius = 11;
  const trials = Math.ceil(Math.PI * radius ** 2 * 230);
  const getRgb = readGroundPixels(image);
  const random = makeRandom(seed);
  const sites = [];
  const projected = new Vector3();
  const root = new Vector3();
  for (let i = 0; i < trials; i++) {
    const distance = radius * Math.sqrt(random());
    const angle = random() * 2 * Math.PI;
    const x = camera.position.x + distance * Math.cos(angle);
    const z = camera.position.z + distance * Math.sin(angle);
    projected.set(x, 0, z).project(camera);
    if (Math.abs(projected.x) > 1 || Math.abs(projected.y) > 1 || Math.abs(projected.z) > 1) continue;
    const u = (projected.x + 1) / 2, v = (1 - projected.y) / 2;
    const ground = surface.groundConfidence(u, v);
    if (ground <= 0) continue;

    // Green and ochre turf have less blue than the cool gravel, including in shade.
    const [r, g, b] = getRgb(u, v);
    const turf = MathUtils.smoothstep((g - b) / Math.max(32, r), .15, .39);
    const near = 1 - MathUtils.smoothstep(distance, 5.2, radius);
    const density = ground * near * (.015 + .985 * turf);
    if (random() >= density || !surface.pointAt(u, v, root)) continue;
    sites.push({
      x: root.x, y: root.y, z: root.z,
      color: [toLinear[r], toLinear[g], toLinear[b]],
      seed: random(), scale: (.55 + .35 * near) * (.74 + .26 * turf) * (.85 + .35 * random()),
      sedgeHabitat: ground * turf * near,
    });
  }
  return sites;
}
