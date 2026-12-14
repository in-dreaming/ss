"""Run with blender -b -P tools/scene-generation/measure-eve-ponytail.py -- <mesh-directory> <report.json>."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree


directory, destination = map(Path, sys.argv[sys.argv.index('--') + 1:])
rigid = directory / 'rigid'
dynamic = directory / os.environ.get('PONY_VARIANT','tinyNeDO')
meta = json.loads((rigid / 'mesh.json').read_text())
objects = meta['meshes']
names = [mesh['id'] for mesh in objects]
counts = [mesh['count'] for mesh in objects]
offsets = np.cumsum(counts)[:-1]
index_arrays = [np.fromfile(rigid / f'{name}.bin', '<u4').reshape(-1, 3) for name in names]
polygons = [indices.tolist() for indices in index_arrays]
stations_path = dynamic / 'stations.bin'
compare = os.environ.get('PONY_RIGID_ONLY') != '1'
if compare:
    stations = np.fromfile(stations_path, '<f4')
    assert len(stations) == counts[0]
    roots, tips = stations <= 1, stations >= 30
    assert roots.any() and tips.any()

# Distinguish a narrow-phase surface crossing from a coincident AABB. Alpha is intentionally ignored.
triangle = lambda p: BVHTree.FromPolygons(p, [(0,1,2)], all_triangles=True)
reference = triangle([(0,0,0),(1,0,0),(0,1,0)])
assert reference.overlap(triangle([(.75,.75,-.1),(.9,.75,.1),(.75,.9,0)])) == []
assert reference.overlap(triangle([(.1,.1,-.1),(.3,.1,.1),(.1,.3,0)])) == [(0,0)]


def bounds(vertices):
    return vertices.min(axis=0), vertices.max(axis=0)


def neighbors(a, b):
    return np.all(a[1] >= b[0]) and np.all(b[1] >= a[0])


def collisions(hair_variants, surfaces):
    result = {name: {} for name in hair_variants}
    hair = {mode: (bounds(v), BVHTree.FromPolygons(v.tolist(), polygons[0], all_triangles=True))
            for mode, v in hair_variants.items()}
    for j, vertices in enumerate(surfaces, 1):
        bb = bounds(vertices)
        active = [mode for mode, (hair_bounds, _) in hair.items() if neighbors(hair_bounds, bb)]
        tree = BVHTree.FromPolygons(vertices.tolist(), polygons[j], all_triangles=True) if active else None
        for mode, (_, hair_tree) in hair.items():
            pairs = hair_tree.overlap(tree) if mode in active else []
            result[mode][names[j]] = len(pairs)
    return result


def measure(frame):
    sample_file = 'f'+str(frame).replace('.','_')+'.bin'
    points = np.fromfile(rigid / sample_file, '<f4').reshape(-1,3)
    assert len(points) == sum(counts) and np.isfinite(points).all(), frame
    hair, *surfaces = np.split(points, offsets)
    variants = {'rigid': hair}
    row = {'frame': frame}
    if compare:
        moved = np.fromfile(dynamic / sample_file, '<f4').reshape(-1,3)
        assert hair.shape == moved.shape and np.isfinite(moved).all(), frame
        variants['tinyNeDO'] = moved
        delta_mm = 1000 * np.linalg.norm(moved-hair, axis=1)
        row['maxRootMm'] = float(delta_mm[roots].max())
        row['meanTipMm'] = float(delta_mm[tips].mean())
        row['maxTipMm'] = float(delta_mm[tips].max())
        root = hair[roots].mean(axis=0, dtype='f8')
        row['rigidRootToTip'] = (hair[tips].mean(axis=0,dtype='f8') - root).tolist()
        row['dynamicRootToTip'] = (moved[tips].mean(axis=0,dtype='f8') - root).tolist()
    row.update(collisions(variants, surfaces))
    return row


frame_list = os.environ.get('PONY_FRAMES')
frames = [(float(f) if '.' in f else int(f)) for f in frame_list.split(',')] if frame_list else list(range(1,meta['frameCount']+1))
report = {'frameTime':meta['frameTime'], 'requestedFrames':frames, 'meshes':objects, 'rows':[], 'summary':{}}
if compare:
    cache = json.loads((dynamic/'mesh.json').read_text())
    report.update({'rootVertices':int(roots.sum()), 'tipVertices':int(tips.sum()),
                   'cacheSha256':cache.get('cacheSha256'), 'midpointsSha256':cache.get('midpointsSha256'),
                   'rootSelection':'runtime stationAtVertex <= 1', 'tipSelection':'runtime stationAtVertex >= 30'})
report['intersectionMethod'] = ('Posed triangles of the rendered hair cards and surfaces in dancer-stage metres. '
                               'Blender BVHTree.overlap tests triangles after AABB rejection. All alpha-masked card geometry is included. '
                               'Counts are intersecting triangle pairs, not visible pixel counts or penetration depth. '
                               'Original EVE head skin is reported separately from Aera body, collar and neck seam.')
for frame in frames:
    row = measure(frame)
    report['rows'].append(row)
    if frame in [349,354,360,439,579,584] or frame % 100 == 0:
        print(frame, {name:row[name] for name in ['rigid','tinyNeDO'] if name in row}, flush=True)

for name in names[1:]:
    rows = report['rows']
    summary = {}
    for mode in ['rigid','tinyNeDO'] if compare else ['rigid']:
        signals = np.array([row[mode][name] for row in rows])
        summary[mode] = {'contactFrames':int((signals>0).sum()), 'sumPairs':int(signals.sum()),
                         'maxPairs':int(signals.max()), 'worstFrame':rows[int(signals.argmax())]['frame'] if signals.max() else None}
    if compare:
        summary['newContactFrames'] = [r['frame'] for r in rows if not r['rigid'][name] and r['tinyNeDO'][name]]
        summary['clearedFrames'] = [r['frame'] for r in rows if r['rigid'][name] and not r['tinyNeDO'][name]]
        summary['increasedPairFrames'] = sum(r['tinyNeDO'][name]>r['rigid'][name] for r in rows)
    report['summary'][name] = summary
if compare:
    rows = report['rows']
    report['motion'] = {'maxRootMm':max(r['maxRootMm'] for r in rows),
                        'tipMeanDistanceMmP50':float(np.median([r['meanTipMm'] for r in rows])),
                        'tipMeanDistanceMmP95':float(np.percentile([r['meanTipMm'] for r in rows],95)),
                        'peakMeanTipFrame':max(rows,key=lambda r:r['meanTipMm'])['frame'],
                        'peakMeanTipMm':max(r['meanTipMm'] for r in rows)}
    if frames == list(range(1,meta['frameCount']+1)):
        # World-space rigid/dynamic root-relative tip velocities. Positive lag indicates a delayed response.
        vr = np.diff(np.array([r['rigidRootToTip'] for r in rows]),axis=0)
        vd = np.diff(np.array([r['dynamicRootToTip'] for r in rows]),axis=0)
        scores = {}
        for lag in range(-8,9):
            a = vr[max(0,-lag):len(vr)-max(0,lag)]
            b = vd[max(0,lag):len(vd)-max(0,-lag)]
            a, b = a-a.mean(axis=0), b-b.mean(axis=0)
            scores[lag] = float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        report['motion']['tipVelocityCorrelationByLagFrames'] = scores
        report['motion']['bestLagFrames'] = max(scores,key=scores.get)
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(report,separators=(',',':'))+'\n',encoding='utf8')
print('Measured',len(frames),'frames:',destination,flush=True)
