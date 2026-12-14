import * as THREE from 'three';

const TAU = Math.PI * 2;

function randomStream(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

// Tissue stores the plant part, variation within its colour palette and distance
// along the blade. All dimensions below are in metres, with Y up.
function plantGeometry() {
  const positions = [], tissue = [], indices = [];
  return {
    point(x, y, z, part, tint, along) {
      positions.push(x, y, z);
      tissue.push(part, tint, along);
      return positions.length / 3 - 1;
    },
    tri(a, b, c) { indices.push(a, b, c); },
    finish() {
      const g = new THREE.InstancedBufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      g.setAttribute('tissue', new THREE.Float32BufferAttribute(tissue, 3));
      g.setIndex(indices);
      g.computeVertexNormals();
      return g;
    },
  };
}

// A folded blade has a shaded and a lit half, a leaning tip and a narrow base.
function blade(g, x, y, z, angle, height, reach, width, tint, part = 0, droop = 0) {
  const dx = Math.cos(angle), dz = Math.sin(angle);
  let previous;
  for (const t of [0, .39, .74, 1]) {
    const arc = reach * t * (.20 + .80 * t);
    const w = width * (t === 1 ? .025 : t === 0 ? .56 : t === .39 ? 1 : .63);
    const px = x + dx * arc, pz = z + dz * arc;
    const py = y + height * (t - droop * t * t * t);
    const row = [
      g.point(px - dz * w, py, pz + dx * w, part, tint, t),
      g.point(px + dx * w * .54, py + w * .17, pz + dz * w * .54, part, tint, t),
      g.point(px + dz * w, py, pz - dx * w, part, tint, t),
    ];
    if (previous) {
      for (let k = 0; k < 2; k++) {
        g.tri(previous[k], row[k], previous[k + 1]);
        g.tri(previous[k + 1], row[k], row[k + 1]);
      }
    }
    previous = row;
  }
}

function stem(g, start, end, radius, tint) {
  const low = [], high = [];
  for (let i = 0; i < 3; i++) {
    const a = i * TAU / 3;
    const dx = Math.cos(a) * radius, dz = Math.sin(a) * radius;
    low.push(g.point(start[0] + dx, start[1], start[2] + dz, 1, tint, .2));
    high.push(g.point(end[0] + dx * .64, end[1], end[2] + dz * .64, 1, tint, .9));
  }
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    g.tri(low[i], high[i], low[j]);
    g.tri(low[j], high[i], high[j]);
  }
}

function grassTuft(variant) {
  const rand = randomStream(12113 + variant * 12581);
  const g = plantGeometry(), target = rand() * TAU;
  const sedge = variant >= 7;
  const height = sedge ? .38 + rand() * .10 : .10 + rand() * .07;
  const count = sedge ? 7 + variant % 2 : 9 + variant % 5;
  for (let j = 0; j < count; j++) {
    const radial = rand() * TAU, r = .025 * Math.sqrt(rand());
    const a = target + (rand() - .5) * 4.8;
    const outerBlade = j % 4 === 0;
    const h = height * (.53 + rand() * .90);
    blade(g, Math.cos(radial) * r, .0005, Math.sin(radial) * r, a, h,
      ((outerBlade ? .055 : .024) + rand() * .090) * (sedge ? 1.4 : 1),
      .0020 + rand() * .0030, rand(), 0, (outerBlade ? .25 : .04) + rand() * .25);
  }
  if (sedge || variant % 3 === 0) {
    const a = target + .9, dx = Math.cos(a), dz = Math.sin(a);
    const h = height * (sedge ? 1.12 : 1.48);
    stem(g, [0, 0, 0], [dx * .044, h, dz * .044], .0012, .88);
    for (let j = 0; j < 7; j++) {
      const t = .72 + j * .042;
      blade(g, dx * .044 * t, h * t, dz * .044 * t, a + (j % 2 ? 1.9 : -1.9),
        .013, .004 + (1 - t) * .03, .0017, .90, 7);
    }
  }
  return g.finish();
}

function flowerHead(g, base, radius, azimuth, tilt, petals, part, tint) {
  const dx = Math.cos(azimuth), dz = Math.sin(azimuth);
  const cs = Math.cos(tilt), sn = Math.sin(tilt);
  const vertex = (u, v, n, material, t) => g.point(
    base[0] + dx * (u * cs + n * sn) - dz * v,
    base[1] - u * sn + n * cs,
    base[2] + dz * (u * cs + n * sn) + dx * v, material, tint, t);
  for (let i = 0; i < petals; i++) {
    const a = TAU * i / petals, c = Math.cos(a), s = Math.sin(a);
    const polar = (r, w, n, t, kind = part) =>
      vertex((r * c - w * s) * radius, (r * s + w * c) * radius, n * radius, kind, t);
    const root = polar(.11, 0, .05, 0);
    const l = polar(.70, -.25, .13, .70), r = polar(.70, .25, .15, .7);
    const tip = polar(1, .03, .21, 1);
    g.tri(root, l, r);
    g.tri(l, tip, r);
    const center = vertex(0, 0, radius * .17, 5, .9);
    const edgeA = vertex(Math.cos(a) * radius * .26, Math.sin(a) * radius * .26, radius * .10, 5, 1);
    const edgeB = vertex(Math.cos(a + TAU / petals) * radius * .26, Math.sin(a + TAU / petals) * radius * .26, radius * .10, 5, 1);
    g.tri(center, edgeA, edgeB);
  }
}

function floweringClump(variant) {
  const rand = randomStream(77671 + variant * 4253);
  const g = plantGeometry();
  const count = 2 + variant % 3;
  for (let i = 0; i < count; i++) {
    const a = rand() * TAU, r = .021 + rand() * .036;
    const x = Math.sin(a) * r, z = Math.cos(a) * r, h = .084 + rand() * .104;
    const top = [x * 1.65, h, z * 1.65];
    stem(g, [x, 0, z], top, .00135, .2);
    for (let j = 0; j < 3; j++) {
      const t = .14 + j * .145;
      blade(g, x * (1 + .65 * t), h * t, z * (1 + .65 * t),
        a + j * 2.14, h * .18, .023 + rand() * .012, .003 + rand() * .0027, rand() * .5, 2);
    }
    const part = [3, 4, 6, 3][variant % 4];
    flowerHead(g, top, .013 + rand() * .008, a, .28 + rand() * .88,
      part === 3 ? 5 : part === 4 ? 7 : 6, part, rand());
  }
  return g.finish();
}

const vertexShader = /* glsl */`
#include <common>
#include <shadowmap_pars_vertex>
attribute vec4 sitePose;
attribute vec3 root;
attribute vec3 substrate;
attribute vec3 tissue;
uniform float uTime;
uniform float uWind;
varying vec3 vColour;
varying vec3 vViewNormal;
void main() {
  mat2 turn = mat2(sitePose.x, sitePose.y, -sitePose.y, sitePose.x);
  vec3 local = position * sitePose.z;
  local.xz = turn * local.xz;
  vec3 world = local + root;
  float wave = sin(root.x * .73 + root.z * .39 - uTime * 1.57);
  float ripple = sin(root.x * 1.42 - root.z * .71 - uTime * 2.24 + sitePose.w * 1.6);
  float bend = uWind * (.38 + .44 * wave + .18 * ripple) * local.y * smoothstep(0., .18 * sitePose.z, local.y);
  world.xz += vec2(.45, .16) * bend;
  vec3 n = normalize(vec3((turn * normal.xz).x, normal.y, (turn * normal.xz).y));
  float tint = tissue.y;
  vec3 olive = mix(vec3(.053, .087, .020), vec3(.186, .192, .048), tint);
  vec3 dry = vec3(.36, .252, .090);
  vec3 bladeColour = mix(olive, dry, smoothstep(.57, 1., tint));
  vec3 base = mix(substrate, bladeColour, .39);
  vec3 tip = mix(substrate, bladeColour, .63);
  float grain = .86 + .23 * fract(sitePose.w * 12.79 + tint * 1.67);
  vColour = mix(base * .43, tip * 1.29, .08 + .92 * tissue.z) *
    grain;
  if (tissue.x > .5 && tissue.x < 2.5) {
    vec3 green = mix(vec3(.070, .096, .032), vec3(.24, .19, .071), tint);
    vColour = mix(green, substrate, .31) * (.86 + .13 * tissue.z);
  } else if (tissue.x > 2.5 && tissue.x < 6.5) {
    vec3 petal;
    if (tissue.x < 3.5) petal = mix(vec3(.19,.14,.36),vec3(.49,.40,.68),tint);
    else if (tissue.x < 4.5) petal = mix(vec3(.56,.35,.071),vec3(.76,.56,.18),tint);
    else if (tissue.x < 5.5) petal = vec3(.58,.32,.066);
    else petal = mix(vec3(.56,.54,.40),vec3(.78,.74,.61),tint);
    vColour = petal * (.82 + .16 * tissue.z);
  } else if(tissue.x > 6.5) {
    vColour = mix(substrate, vec3(.40,.31,.144), .70);
  }
  vec4 worldPosition = modelMatrix * vec4(world, 1.);
  vec4 mvPosition = viewMatrix * worldPosition;
  vec3 transformedNormal = normalMatrix * n;
  vViewNormal = transformedNormal;
  gl_Position = projectionMatrix * mvPosition;
  #include <shadowmap_vertex>
}`;

const fragmentShader = /* glsl */`
#include <common>
#include <shadowmap_pars_fragment>
#include <lights_pars_begin>
#include <shadowmask_pars_fragment>
varying vec3 vColour;
varying vec3 vViewNormal;
void main() {
  vec3 n = normalize(vViewNormal);
  vec3 irradiance = ambientLightColor;
  #if NUM_HEMI_LIGHTS > 0
    irradiance += getHemisphereLightIrradiance(hemisphereLights[0], n);
  #endif
  #if NUM_DIR_LIGHTS > 0
    // Thin, two-sided foliage transmits light through its unlit side.
    float incidence = dot(n, directionalLights[0].direction);
    irradiance += directionalLights[0].color * (max(0., incidence) + .35 * max(0., -incidence)) * getShadowMask();
  #endif
  gl_FragColor = vec4(vColour * irradiance * RECIPROCAL_PI, 1.);
  #include <colorspace_fragment>
}`;

function setSites(geometry, entries) {
  const roots = [], poses = [], colours = [];
  for (const site of entries) {
    const angle = site.seed * TAU * 6.36;
    roots.push(site.x, site.y, site.z);
    poses.push(Math.cos(angle), Math.sin(angle), site.scale, site.seed);
    colours.push(...site.color);
  }
  geometry.setAttribute('root', new THREE.InstancedBufferAttribute(new Float32Array(roots), 3));
  geometry.setAttribute('sitePose', new THREE.InstancedBufferAttribute(new Float32Array(poses), 4));
  geometry.setAttribute('substrate', new THREE.InstancedBufferAttribute(new Float32Array(colours), 3));
  geometry.instanceCount = entries.length;
}

function grassContacts(grasses) {
  // The same prefix rule as each grass batch, sorted into one contact-shadow draw.
  const ordered = grasses.flatMap(entries => entries.map((site, i) => ({
    site, threshold: (i + .5) / entries.length,
  }))).sort((a, b) => a.threshold - b.threshold);
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    -1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1,
  ], 3));
  geometry.setIndex([0, 2, 1, 0, 3, 2]);
  setSites(geometry, ordered.map(item => item.site));
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, toneMapped: false,
    vertexShader: /* glsl */`
      attribute vec3 root;
      attribute vec4 sitePose;
      varying vec2 vUV;
      void main() {
        vUV = position.xz;
        float spread = (.88 + .25 * sitePose.w) * sitePose.z;
        vec3 p = root;
        p.xz += vec2(position.x * .105 + .024, position.z * .062 - .008) * spread;
        p.y += .0015 * sitePose.z;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
      }`,
    fragmentShader: /* glsl */`
      varying vec2 vUV;
      void main() {
        vec2 towardsRoot = vUV - vec2(-.22, .12);
        float r2 = dot(vUV, vUV);
        float contact = exp(-8.0 * dot(towardsRoot, towardsRoot));
        float falloff = 1.0 - smoothstep(.05, 1.0, r2);
        gl_FragColor = vec4(.034, .028, .013, falloff * (.042 + .115 * contact));
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'Grass contact shadows';
  mesh.frustumCulled = false;
  let previousDensity = -1;
  return {
    mesh,
    update(density) {
      if (density === previousDensity) return;
      previousDensity = density;
      let lo = 0, hi = ordered.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (ordered[mid].threshold <= density) lo = mid + 1;
        else hi = mid;
      }
      geometry.instanceCount = lo;
      mesh.visible = lo > 0;
    },
    dispose() { geometry.dispose(); material.dispose(); },
  };
}

export function createFlora(sites) {
  const group = new THREE.Group();
  group.name = 'Alpine grass and wildflowers';
  const uniforms = THREE.UniformsUtils.merge([THREE.UniformsLib.lights,
    { uTime: { value: 0 }, uWind: { value: .45 } }]);
  const material = new THREE.ShaderMaterial({
    uniforms, vertexShader, fragmentShader, lights: true, side: THREE.DoubleSide, toneMapped: false,
  });
  const grasses = Array.from({ length: 9 }, () => []);
  const blossoms = Array.from({ length: 4 }, () => []);
  for (const site of sites) {
    const rand = randomStream(Math.floor(site.seed * 4294967295));
    const species = rand();
    // Taller sedges share the turf mask and form small colonies across the pass.
    const colony = site.sedgeHabitat * (.10 + .075 * Math.cos(site.x * 3.1 + site.z * 2.6) * Math.sin(site.z * 2.4 - site.x));
    const variant = species < colony ? 7 + Math.floor(2 * species / colony)
      : Math.min(6, Math.floor(7 * (species - colony) / (1 - colony)));
    grasses[variant].push(site);
    // Flower colonies follow broad terrain patches; low-frequency gaps leave breathing room.
    const patch = .52 + .23 * Math.sin(site.x * 1.63 + site.z * .83)
      + .19 * Math.sin(site.x * .91 - site.z * 1.76) + .09 * Math.cos(site.z * 2.2);
    if (rand() < .06 + .70 * patch * patch) {
      const family = Math.floor(THREE.MathUtils.clamp(patch * 2.5 + rand() * 1.65, 0, 3.99));
      blossoms[family].push(site);
    }
  }
  const batches = [];
  function addBatches(buckets, factory, type) {
    for (const [i, entries] of buckets.entries()) {
      if (!entries.length) continue;
      const geometry = factory(i);
      setSites(geometry, entries);
      const mesh = new THREE.Mesh(geometry, material);
      // The vertices use per-instance world origins instead of an instanceMatrix.
      mesh.frustumCulled = false;
      mesh.receiveShadow = true;
      mesh.name = type + ' ' + i;
      group.add(mesh);
      batches.push({ mesh, geometry, count: entries.length, type });
    }
  }
  addBatches(grasses, grassTuft, 'grass');
  addBatches(blossoms, floweringClump, 'flowers');
  const contacts = grassContacts(grasses);
  group.add(contacts.mesh);
  return {
    group,
    update({ density = 1, flowers = 1, wind = .45, time = 0 }) {
      uniforms.uTime.value = time;
      uniforms.uWind.value = THREE.MathUtils.clamp(wind, 0, 1);
      for (const { mesh, geometry, count, type } of batches) {
        const fraction = THREE.MathUtils.clamp(type === 'grass' ? density : flowers, 0, 1);
        geometry.instanceCount = Math.round(count * fraction);
        mesh.visible = geometry.instanceCount > 0;
      }
      contacts.update(THREE.MathUtils.clamp(density, 0, 1));
    },
    dispose() {
      group.clear();
      for (const { geometry } of batches) geometry.dispose();
      material.dispose();
      contacts.dispose();
    },
  };
}
