"""Fit a low-cut soft dance slipper to each Aera foot in the body's bind space."""
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'assets/character/body/metahuman_hanfu/hanfu-dancer.glb'
DEST = ROOT / 'scenes/meadow_dance/dance-shoes.json'
with MODEL.open('rb') as stream:
    stream.seek(12)
    size, _ = struct.unpack('<II', stream.read(8))
    gltf = json.loads(stream.read(size))
    stream.read(8)
    binary = stream.read()


def accessor(index):
    item = gltf['accessors'][index]
    view = gltf['bufferViews'][item['bufferView']]
    width = {'VEC3': 3, 'VEC4': 4, 'SCALAR': 1}[item['type']]
    dtype = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[item['componentType']]
    offset = view.get('byteOffset', 0) + item.get('byteOffset', 0)
    return np.frombuffer(binary, dtype, item['count'] * width, offset).reshape(-1, width)


body = next(p for m in gltf['meshes'] for p in m['primitives']
            if gltf['materials'][p['material']]['name'] == 'Body skin')
position, joints, weights = [accessor(body['attributes'][key]) for key in ('POSITION', 'JOINTS_0', 'WEIGHTS_0')]
faces = accessor(body['indices']).reshape(-1, 3)


def opening(z):
    return np.interp(z, [-.055, -.025, .025, .053, .073, .089, .106],
                     [.062, .049, .035, .029, .032, .055, .112])


def fit(side):
    foot = (side * position[:, 0] > 0) & (position[:, 1] < .115)
    local = faces[foot[faces].all(axis=1)]
    start = position[local.ravel(), 2].min()
    end = position[local.ravel(), 2].max()
    edges = np.unique(np.sort(local[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    a, b = position[edges[:, 0]], position[edges[:, 1]]
    rings = []
    segments = 32
    for z in np.linspace(start + .00015, end - .00015, 44):
        crosses = (a[:, 2] < z) != (b[:, 2] < z)
        a0, b0 = a[crosses], b[crosses]
        xy = (a0 + ((z - a0[:, 2]) / (b0[:, 2] - a0[:, 2]))[:, None] * (b0 - a0))[:, :2]
        rim = xy[ConvexHull(xy).vertices]
        center = (rim.min(axis=0) + rim.max(axis=0)) * .5
        center = .4 * center + .6 * rim.mean(axis=0)
        radial = rim - center
        angles = np.mod(np.arctan2(radial[:, 1], radial[:, 0]), np.pi * 2)
        order = np.argsort(angles)
        ring = []
        for angle in np.arange(segments) * (np.pi * 2 / segments):
            n = np.searchsorted(angles[order], angle)
            p, q = radial[order[(n - 1) % len(order)]], radial[order[n % len(order)]]
            direction = np.array([np.cos(angle), np.sin(angle)])
            perp = np.array([-direction[1], direction[0]])
            along = np.dot(-p, perp) / np.dot(q - p, perp)
            # Add room for toes and the thin leather outsole. Keep the opening close to the ankle.
            surface = center + p + along * (q - p) + direction * [.0038, .0032]
            lengthened = z + .004 * ((z - start) / (end - start) * 2 - 1)
            ring.append(np.array([surface[0], surface[1], lengthened]))
        rings.append(ring)

    triangles = []
    for back, front in zip(rings, rings[1:]):
        for k in range(segments):
            n = (k + 1) % segments
            triangles.extend([[back[k], back[n], front[k]], [back[n], front[n], front[k]]])
    for ring, reverse in [(rings[0], True), (rings[-1], False)]:
        center = np.mean(ring, axis=0)
        for k in range(segments):
            tri = [center, ring[k], ring[(k+1) % segments]]
            triangles.append(tri[::-1] if reverse else tri)

    points, indices, known = [], [], {}
    for tri in triangles:
        polygon = []
        for i, p in enumerate(tri):
            q = tri[i-1]
            dp, dq = opening(p[2]) - p[1], opening(q[2]) - q[1]
            if (dp >= 0) != (dq >= 0):
                polygon.append(q + (p-q) * (dq/(dq-dp)))
            if dp >= 0:
                polygon.append(p)
        ids = []
        for p in polygon:
            key = tuple(p.round(6))
            if key not in known:
                known[key] = len(points)
                points.append(p)
            ids.append(known[key])
        for i in range(1, len(ids) - 1):
            indices.extend([ids[0], ids[i], ids[i+1]])
    points = np.array(points)
    foot_indices = np.flatnonzero(foot)
    distance, nearest = cKDTree(position[foot_indices]).query(points, k=6)
    nearest = foot_indices[nearest]
    combined_indices, combined_weights = [], []
    for dist, source_vertices in zip(distance, nearest):
        mixed = {}
        for factor, v in zip(1 / (dist ** 2 + 1e-7), source_vertices):
            for j, w in zip(joints[v], weights[v]):
                mixed[int(j)] = mixed.get(int(j), 0) + factor * w
        top = sorted(mixed, key=mixed.get, reverse=True)[:4]
        top += [0] * (4 - len(top))
        sw = np.array([mixed.get(j, 0) for j in top])
        combined_indices.extend(top)
        combined_weights.extend((sw / sw.sum()).round(7).tolist())
    return dict(positions=points.round(6).ravel().tolist(), indices=indices, joints=combined_indices,
                weights=combined_weights, trim=(opening(points[:, 2]) - points[:, 1]).round(6).tolist())


DEST.write_text(json.dumps({'left': fit(1), 'right': fit(-1)}, separators=(',', ':')), encoding='utf-8')
