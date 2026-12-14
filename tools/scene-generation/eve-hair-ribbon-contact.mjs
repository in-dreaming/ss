// Use the same triangles as the renderer. A free cloth sheet has two valid
// sides. Closed body skin has an outside, including when a guide moves inside.
export function makeRibbonContact(mesh, THREE) {
  return makeSurfaceContact(mesh, THREE, false);
}

export function makeSkinContact(mesh, THREE) {
  return makeSurfaceContact(mesh, THREE, true);
}

// A hair bundle trapped between two folds can alternate sides under nearest-
// point projection. Try a bounded, one-sided exit along the dancer's back.
// depthAt is read-only and returns penetration into the participating surfaces.
export function projectHairBehind(point, backwardUnit, maxTravelM, depthAt) {
  const tolerance = .00005;
  let depth = depthAt(point);
  if (depth <= tolerance || maxTravelM <= 0) return 0;
  const probe = point.clone();
  const sample = t => depthAt(probe.copy(point).addScaledVector(backwardUnit, t));
  let low = 0;
  while (low < maxTravelM) {
    let high = Math.min(maxTravelM, low + Math.max(.001, depth));
    depth = sample(high);
    if (depth <= tolerance) {
      while (high - low > tolerance) {
        const mid = (low + high) / 2;
        if (sample(mid) > tolerance) low = mid;
        else high = mid;
      }
      point.addScaledVector(backwardUnit, high);
      return high;
    }
    low = high;
  }
  return 0;
}

function makeSurfaceContact(mesh, THREE, skin) {
  const geometry = mesh.geometry;
  const position = geometry.attributes.position;
  const vertices = Array.from({ length: position.count }, () => new THREE.Vector3());
  const triangles = [];
  const getIndex = i => geometry.index ? geometry.index.getX(i) : i;
  const count = geometry.index?.count ?? position.count;
  for (let i = 0; i < count; i += 3) {
    triangles.push(new THREE.Triangle(vertices[getIndex(i)], vertices[getIndex(i + 1)], vertices[getIndex(i + 2)]));
  }
  const previousMatrix = new THREE.Matrix4();
  let version = -1;
  function transformVertices() {
    for (let i = 0; i < vertices.length; i++) {
      if (skin) mesh.getVertexPosition(i, vertices[i]);
      else vertices[i].fromBufferAttribute(position, i);
      vertices[i].applyMatrix4(mesh.matrixWorld);
    }
    previousMatrix.copy(mesh.matrixWorld);
    version = position.version;
  }
  transformVertices();
  function refit(node) {
    const { bounds, faces } = node;
    if (faces) {
      bounds.makeEmpty();
      for (const { a, b, c } of faces) {
        bounds.expandByPoint(a).expandByPoint(b).expandByPoint(c);
      }
    } else {
      bounds.copy(refit(node.left)).union(refit(node.right));
    }
    return bounds;
  }
  function build(faces) {
    const node = { bounds: new THREE.Box3(), faces };
    refit(node);
    if (faces.length > 8) {
      const span = node.bounds.getSize(new THREE.Vector3());
      const axis = span.x > span.y && span.x > span.z ? 'x' : span.y > span.z ? 'y' : 'z';
      const centroid = t => t.a[axis] + t.b[axis] + t.c[axis];
      faces.sort((a, b) => centroid(a) - centroid(b));
      const mid = Math.floor(faces.length / 2);
      node.left = build(faces.slice(0, mid));
      node.right = build(faces.slice(mid));
      node.faces = null;
    }
    return node;
  }
  const root = build(triangles);
  const candidate = new THREE.Vector3(), closest = new THREE.Vector3(), normal = new THREE.Vector3();
  const stack = [];
  function contact(point, padding, apply) {
    if (position.version !== version || !previousMatrix.equals(mesh.matrixWorld)) {
      transformVertices();
      refit(root);
    }
    // The rig's capsules handle deep crossings. Search an additional 8 cm
    // on the skin so residual inward motion resolves on its outward side.
    let distanceSquared = (padding + (skin ? .08 : 0)) ** 2, hit;
    stack.length = 0;
    stack.push(root);
    while (stack.length) {
      const node = stack.pop(), { min, max } = node.bounds;
      const x = Math.max(min.x - point.x, point.x - max.x, 0);
      const y = Math.max(min.y - point.y, point.y - max.y, 0);
      const z = Math.max(min.z - point.z, point.z - max.z, 0);
      if (x*x + y*y + z*z >= distanceSquared) continue;
      if (!node.faces) {
        stack.push(node.left, node.right);
        continue;
      }
      for (const triangle of node.faces) {
        triangle.closestPointToPoint(point, candidate);
        const d = candidate.distanceToSquared(point);
        if (d < distanceSquared) {
          distanceSquared = d;
          closest.copy(candidate);
          hit = triangle;
        }
      }
    }
    if (!hit) return 0;
    const distance = Math.sqrt(distanceSquared);
    if (distance > 1e-9) normal.subVectors(point, closest).multiplyScalar(1 / distance);
    else hit.getNormal(normal);
    const inside = skin && distance > 1e-9 && hit.getNormal(candidate).dot(normal) < -1e-5;
    const depth = inside ? padding + distance : padding - distance;
    if (depth <= 0) return 0;
    if (apply) {
      point.addScaledVector(normal, inside ? -depth : depth);
    }
    return depth;
  }
  // The original body BufferAttribute stays at its bind pose while the bones
  // move. Call this once after advancing the BVH pose and before contacts.
  contact.refit = () => {
    transformVertices();
    refit(root);
  };
  return contact;
}
