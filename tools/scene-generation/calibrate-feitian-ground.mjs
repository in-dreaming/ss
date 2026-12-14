import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { AnimationMixer, LoopOnce, Vector3 } from 'three';
import { BVHLoader } from 'three/addons/loaders/BVHLoader.js';

const root = new URL('../../', import.meta.url);
const motion = new URL('assets/character/dance/feitian-demo/motion/', root);
const read = async (name, base) => JSON.parse(await readFile(new URL(name, base), 'utf8'));
const [bvh, meta, retarget, fitting] = await Promise.all([
  readFile(new URL('assets/character/dance/dunhuang/01-1-FeiTian.bvh', root)),
  read('clip.json', motion), read('retarget-report.json', motion),
  read('assets/character/body/metahuman_hanfu/verification/fitting.json', root),
]);
const hash = createHash('sha256').update(bvh).digest('hex');
if (hash !== retarget.sourceSha256) throw Error('Source BVH differs from the Aera retarget');
const { skeleton, clip } = new BVHLoader().parse(bvh.toString('utf8'));
const hips = skeleton.bones[0];
const toes = ['LeftToe', 'RightToe'].map(name => hips.getObjectByName(name));
const mixer = new AnimationMixer(hips);
const action = mixer.clipAction(clip);
action.setLoop(LoopOnce);
action.clampWhenFinished = true;
action.play();
const metres = fitting.fittingActorScale * retarget.metresPerSourceUnit;
const p = new Vector3();
const lowToe = Array.from({ length: meta.frames }, (_, i) => {
  // The retarget substitutes source frame 1 for the discontinuous frame 0.
  mixer.setTime(Math.min(Math.max(1, i) * meta.frameTime, clip.duration - 1e-6));
  hips.updateMatrixWorld(true);
  return Math.min(...toes.map(toe => toe.getWorldPosition(p).y)) * metres;
});

// The monocular reconstruction has slow vertical drift even on a planted leg.
// A morphological opening follows that local ground level while keeping short
// upward toe excursions through weight transfers. The same rule covers every pose.
function filter(values, radius, reduce) {
  return values.map((_, i) => reduce(values.slice(Math.max(0, i - radius), i + radius + 1)));
}
const median = values => values.sort((a, b) => a - b)[values.length >> 1];
const low = filter(lowToe, 1, median);
const radius = Math.round(.47 / meta.frameTime);
const floor = filter(filter(low, radius, a => Math.min(...a)), radius, a => Math.max(...a));
const rise = low.map((v, i) => Math.max(0, v - floor[i] - .006));
const samples = rise.map((h, i) =>
  Math.round(10000 * ((rise[i - 1] ?? h) + 2 * h + (rise[i + 1] ?? h)) / 4));
const result = {
  sourceSha256: hash, frameTime: meta.frameTime, metresPerUnit: .0001,
  method: 'Lower BVH toe, three-sample median, 0.47 s radius morphological opening, 6 mm noise floor and 1:2:1 smoothing',
  samples,
};
await writeFile(new URL('scenes/meadow_dance/foot-clearance.json', root), JSON.stringify(result) + '\n');
