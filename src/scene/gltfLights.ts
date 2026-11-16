import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import type { LightSpec, PhotometricUnit, Vec3 } from '../render/lighting/lightTypes.js';

/**
 * §1.7 glTF 2.0 / Blender / OpenUSD light import.
 *
 * Supports, in priority order per node:
 *   - `KHR_lights_punctual`  (directional lx / point cd / spot cd)
 *   - `EXT_lights_ies`       (LM-63 URI or bufferView + multiplier/color)
 *   - `EXT_lights_area`      (rect / disk, intensity in nits)
 *   - `extras.enjinLight`    (Blender AREA / UsdLux bridge: tube, sphere,
 *                             hemisphere, projector/cookie, textured quad)
 *
 * Physical units are preserved verbatim in `LightSpec.unit` and folded into a
 * linear shader scalar by `effectiveIntensity()` in `LightDatabase.update()`.
 * No WGSL unit math, no hidden exposure scaling.
 */
type Json = Record<string, unknown>;

const asRecord = (v: unknown): Json | null =>
  typeof v === 'object' && v !== null && !Array.isArray(v) ? v as Json : null;
const asArray = (v: unknown): unknown[] => Array.isArray(v) ? v : [];
const asNumber = (v: unknown, fallback: number): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback;
const asVec3 = (v: unknown, fallback: Vec3): Vec3 =>
  Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === 'number')
    ? [v[0] as number, v[1] as number, v[2] as number]
    : fallback;
const asString = (v: unknown, fallback: string): string =>
  typeof v === 'string' && v.length > 0 ? v : fallback;

/** TRS / matrix node transform -> world position and world-space forward axis. */
function nodeFrame(node: Json): { position: Vec3; axis: Vec3 } {
  const matrix = new Matrix4();
  const rawMatrix = node['matrix'];
  if (Array.isArray(rawMatrix) && rawMatrix.length === 16
      && rawMatrix.every((n) => typeof n === 'number')) {
    matrix.fromArray(rawMatrix as number[]);
  } else {
    const t = asVec3(node['translation'], [0, 0, 0]);
    const r = node['rotation'];
    const q = Array.isArray(r) && r.length === 4 && r.every((n) => typeof n === 'number')
      ? new Quaternion(r[0] as number, r[1] as number, r[2] as number, r[3] as number)
      : new Quaternion();
    const s = asVec3(node['scale'], [1, 1, 1]);
    matrix.compose(
      new Vector3(t[0], t[1], t[2]), q, new Vector3(s[0], s[1], s[2]),
    );
  }
  const p = new Vector3().setFromMatrixPosition(matrix);
  // glTF lights shine down local -Z (KHR_lights_punctual). Extend to world.
  const axis = new Vector3(0, 0, -1).transformDirection(matrix).normalize();
  return { position: [p.x, p.y, p.z], axis: [axis.x, axis.y, axis.z] };
}

function commonFields(
  id: string,
  frame: { position: Vec3; axis: Vec3 },
  raw: Json,
): Pick<LightSpec, 'id' | 'enabled' | 'position' | 'direction' | 'color'> {
  return {
    id,
    enabled: raw['enabled'] !== false,
    position: asVec3(raw['position'], frame.position),
    direction: asVec3(raw['direction'], frame.axis),
    color: asVec3(raw['color'], [1, 1, 1]),
  };
}

const RAD_TO_DEG = 180 / Math.PI;

function punctualSpec(
  def: Json,
  id: string,
  frame: { position: Vec3; axis: Vec3 },
): LightSpec | null {
  const type = asString(def['type'], 'point');
  const colour = asVec3(def['color'], [1, 1, 1]);
  const intensity = asNumber(def['intensity'], 1);
  const base: LightSpec = {
    id,
    kind: type === 'directional' ? 'directional' : type === 'spot' ? 'spot' : 'point',
    enabled: true,
    intensity,
    color: colour,
    position: type === 'directional' ? frame.axis : frame.position,
    // KHR_lights_punctual: directional = lux, point/spot = candela.
    unit: type === 'directional' ? 'lx' : 'cd',
  };
  if (base.kind === 'directional') return base;
  const range = def['range'];
  const spot = asRecord(def['spot']);
  return {
    ...base,
    direction: frame.axis,
    ...(typeof range === 'number' ? { range } : {}),
    ...(spot ? {
      innerConeDegrees: asNumber(spot['innerConeAngle'], 0.3) * RAD_TO_DEG,
      outerConeDegrees: asNumber(spot['outerConeAngle'], Math.PI / 4) * RAD_TO_DEG,
    } : {}),
  };
}

function areaSpec(def: Json, id: string, frame: { position: Vec3; axis: Vec3 }): LightSpec {
  const type = asString(def['type'], 'rect') === 'disk' ? 'disk' : 'rect';
  const size = asNumber(def['size'], 1);
  const rect = asRecord(def['rect']) ?? {};
  const aspect = asNumber(rect['aspect'], 1);
  const width = type === 'rect' ? size * Math.max(0.05, aspect) : size;
  const height = type === 'rect' ? size : size;
  return {
    ...commonFields(id, frame, { color: def['color'] }),
    kind: type,
    shape: type,
    enabled: true,
    intensity: asNumber(def['intensity'], 1),
    // EXT_lights_area intensity is surface luminance (nits).
    unit: 'nt',
    width,
    height,
    ...(typeof def['range'] === 'number' ? { range: def['range'] as number } : {}),
  };
}

const ENJIN_KINDS = [
  'directional', 'point', 'spot', 'rect',
  'disk', 'tube', 'sphere', 'hemisphere', 'projector',
] as const;

function enjinSpec(def: Json, id: string, frame: { position: Vec3; axis: Vec3 }): LightSpec {
  const kindRaw = asString(def['type'], 'point');
  const kind: LightSpec['kind'] = kindRaw === 'tri'
    ? 'rect'
    : (ENJIN_KINDS as readonly string[]).includes(kindRaw)
      ? kindRaw as LightSpec['kind']
      : 'point';
  const unitRaw = def['unit'];
  const unit: PhotometricUnit | undefined =
    unitRaw === 'lm' || unitRaw === 'cd' || unitRaw === 'lx' || unitRaw === 'nt' || unitRaw === 'unitless'
      ? unitRaw
      : undefined;
  const shapeRaw = def['shape'] ?? (kindRaw === 'tri' ? 'tri' : undefined);
  const shape: LightSpec['shape'] = shapeRaw === 'tri'
    ? 'tri'
    : (ENJIN_KINDS as readonly string[]).includes(asString(shapeRaw, ''))
      && shapeRaw !== 'directional' && shapeRaw !== 'point' && shapeRaw !== 'spot'
      ? shapeRaw as LightSpec['shape']
      : undefined;
  const optionalNumber = (key: string): number | undefined => {
    const v = def[key];
    return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
  };
  const hasCookie = optionalNumber('cookieId') !== undefined;
  return {
    ...commonFields(id, frame, def),
    kind,
    enabled: def['enabled'] !== false,
    intensity: asNumber(def['intensity'], 1),
    ...(unit === undefined ? {} : { unit }),
    ...(shape === undefined ? {} : { shape }),
    ...(optionalNumber('range') === undefined ? {} : { range: optionalNumber('range')! }),
    ...(optionalNumber('width') === undefined ? {} : { width: optionalNumber('width')! }),
    ...(optionalNumber('height') === undefined ? {} : { height: optionalNumber('height')! }),
    ...(optionalNumber('extent') === undefined ? {} : { extent: optionalNumber('extent')! }),
    ...(optionalNumber('sourceRadius') === undefined ? {} : { sourceRadius: optionalNumber('sourceRadius')! }),
    ...(optionalNumber('innerConeDegrees') === undefined ? {} : { innerConeDegrees: optionalNumber('innerConeDegrees')! }),
    ...(optionalNumber('outerConeDegrees') === undefined ? {} : { outerConeDegrees: optionalNumber('outerConeDegrees')! }),
    ...(optionalNumber('iesProfileId') === undefined ? {} : { iesProfileId: optionalNumber('iesProfileId')! }),
    ...(optionalNumber('penumbraSoftness') === undefined ? {} : { penumbraSoftness: optionalNumber('penumbraSoftness')! }),
    ...(hasCookie ? { cookieId: optionalNumber('cookieId')! } : {}),
    ...(def['cookieOrtho'] === true ? { cookieOrtho: true } : {}),
    ...(def['twoSided'] === true ? { twoSided: true } : {}),
    ...(typeof def['castShadow'] === 'boolean' ? { castShadow: def['castShadow'] as boolean } : {}),
    ...(def['emissiveProxyCoupled'] === true ? { emissiveProxyCoupled: true } : {}),
    ...(Array.isArray(def['groundColor'])
      ? { groundColor: asVec3(def['groundColor'], [0.22, 0.2, 0.18]) }
      : {}),
  };
}

/**
 * Parse every light declared by a glTF JSON document. Returns a deterministic,
 * node-order-stable `LightSpec[]` ready for `LightDatabase.setSceneLights()`.
 * Unknown/unsupported extensions are skipped, never guessed.
 */
export function parseGltfLights(gltf: unknown): LightSpec[] {
  const root = asRecord(gltf);
  if (!root) return [];
  const extensions = asRecord(root['extensions']) ?? {};
  const punctual = asRecord(extensions['KHR_lights_punctual']);
  const area = asRecord(extensions['EXT_lights_area']);
  const ies = asRecord(extensions['EXT_lights_ies']);
  const punctualLights = asArray(punctual?.['lights']);
  const areaLights = asArray(area?.['lights']);
  const iesLights = asArray(ies?.['lights']);
  const nodes = asArray(root['nodes']);
  const out: LightSpec[] = [];

  for (let i = 0; i < nodes.length; i += 1) {
    const node = asRecord(nodes[i]);
    if (!node) continue;
    const frame = nodeFrame(node);
    const id = asString(node['name'], `gltf_light_${i}`);
    const ext = asRecord(node['extensions']) ?? {};
    const extras = asRecord(node['extras']) ?? {};

    // 1. Blender / OpenUSD bridge takes precedence: it is the only source
    //    that can express tube / sphere / projector / textured quad.
    const enjin = asRecord(extras['enjinLight'])
      ?? asRecord(extras['UsdLuxRectLight'])
      ?? asRecord(extras['UsdLuxCylinderLight'])
      ?? asRecord(extras['UsdLuxSphereLight'])
      ?? asRecord(extras['UsdLuxDiskLight']);
    if (enjin) {
      out.push(enjinSpec(enjin, id, frame));
      continue;
    }
    // 2. EXT_lights_area.
    const areaRef = asRecord(ext['EXT_lights_area']);
    const areaIndex = areaRef?.['light'];
    if (typeof areaIndex === 'number') {
      const def = asRecord(areaLights[areaIndex]);
      if (def) { out.push(areaSpec(def, id, frame)); continue; }
    }
    // 3. KHR_lights_punctual (+ optional IES profile bound to the same node).
    const punctualRef = asRecord(ext['KHR_lights_punctual']);
    const punctualIndex = punctualRef?.['light'];
    if (typeof punctualIndex === 'number') {
      const def = asRecord(punctualLights[punctualIndex]);
      if (def) {
        const spec = punctualSpec(def, id, frame);
        if (spec) {
          const iesRef = asRecord(ext['EXT_lights_ies']);
          const iesIndex = iesRef?.['light'];
          const iesDef = typeof iesIndex === 'number' ? asRecord(iesLights[iesIndex]) : null;
          const profileId = iesDef ? optionalProfileId(iesDef, Number(iesIndex)) : undefined;
          out.push(profileId === undefined ? spec : { ...spec, iesProfileId: profileId });
          continue;
        }
      }
    }
  }
  return out;
}

/**
 * EXT_lights_ies carries a URI or bufferView; this loader binds it to the
 * profile slot index. Consuming the actual LM-63 text is done by
 * `parseIesProfile()` on the runtime side (`setIesProfiles`).
 */
function optionalProfileId(def: Json, index: number): number | undefined {
  const uri = def['uri'];
  const bufferView = def['bufferView'];
  if (typeof uri !== 'string' && typeof bufferView !== 'number') return undefined;
  return Math.max(0, Math.min(7, Math.round(asNumber(def['profileId'], index))));
}
