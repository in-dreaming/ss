import { DataTexture, MathUtils, RGBAFormat, Vector3, type PerspectiveCamera } from 'three/webgpu';

/** Reuse the RGB-D receiver normals in the GBuffer and at unsupported plate edges.
 * Both normal sources are registered camera-space data, including the masked NB3 stone detail.
 */
export async function createPassNormals(
  base: string, field: {file: string; width: number; height: number}, camera: PerspectiveCamera,
) {
  const [raw, meta, tile] = await Promise.all([
    fetch(base + 'calibration/' + field.file),
    fetch(base + 'perception/mani-normal.json'),
    fetch(base + 'perception/mani-normal.png'),
  ]);
  if (!raw.ok || !meta.ok || !tile.ok) throw Error('垭口法线或石面细节缺失');
  const [bytes, registration, bitmap] = await Promise.all([
    raw.arrayBuffer(), meta.json() as Promise<{uvRect: [number, number, number, number]}>,
    tile.blob().then(blob => createImageBitmap(blob, {colorSpaceConversion: 'none', premultiplyAlpha: 'none'})),
  ]);
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width; canvas.height = bitmap.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw Error('无法读取玛尼堆法线');
  ctx.drawImage(bitmap, 0, 0); bitmap.close();
  const rock = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const [u0, v0, u1, v1] = registration.uvRect;
  const signed = new Int8Array(bytes), { width, height } = field;
  if (signed.length !== width * height * 3) throw Error('垭口法线尺寸无效');
  const world = new Uint8Array(width * height * 4);
  const n = new Vector3(), detail = new Vector3();
  for (let i = 0; i < width * height; i++) {
    n.fromArray(signed, i * 3);
    if (n.lengthSq() === 0) continue;
    n.normalize();
    const u = (i % width + .5) / width, v = (Math.floor(i / width) + .5) / height;
    if (u >= u0 && u < u1 && v >= v0 && v < v1) {
      const px = Math.floor((u-u0) / (u1-u0) * canvas.width);
      const py = Math.floor((v-v0) / (v1-v0) * canvas.height);
      const j = 4 * (py * canvas.width + px);
      detail.set(1 - 2 * rock[j]! / 255, 2 * rock[j+1]! / 255 - 1, 2 * rock[j+2]! / 255 - 1).normalize();
      const blend = .66 * rock[j+3]! / 255 * MathUtils.smoothstep(n.dot(detail), -.45, .15);
      n.lerp(detail, blend).normalize();
    }
    n.applyQuaternion(camera.quaternion);
    world[4*i] = Math.round(127.5 * (1+n.x));
    world[4*i+1] = Math.round(127.5 * (1+n.y));
    world[4*i+2] = Math.round(127.5 * (1+n.z));
    world[4*i+3] = 255;
  }
  const texture = new DataTexture(world, width, height, RGBAFormat);
  texture.needsUpdate = true;
  function sample(u: number, v: number, out: Vector3) {
    const x = MathUtils.clamp(Math.floor(u*width), 0, width-1);
    const y = MathUtils.clamp(Math.floor(v*height), 0, height-1);
    const i = 4 * (y * width + x);
    if (!world[i+3]) return false;
    out.set(world[i]! / 127.5 - 1, world[i+1]! / 127.5 - 1, world[i+2]! / 127.5 - 1).normalize();
    return true;
  }
  return {texture, sample};
}
