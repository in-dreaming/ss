"""Measure posed WebGPU-input meshes from audit-dw8-dance.mjs, using Blender's triangle BVH.

blender -b -P tools/scene-generation/measure-dw8-dance.py -- <capture-dir> <report.json>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree


source, output = map(Path, sys.argv[sys.argv.index('--') + 1:])
meta = json.loads((source/'meta.json').read_text())
parts = meta['meshes']
indices = [np.fromfile(source/f't{i}.bin','<u4').reshape(-1,3).tolist() for i in range(len(parts))]
leg = np.fromfile(source/'legfaces.bin','u1').astype(bool)
assert len(leg) == len(indices[0]) and leg.any()
cuts = np.cumsum([part['vertices'] for part in parts])[:-1]
focus = [96, *range(349,361), 439, 579]
body_faces = indices[0]
rows = []
zero = None
max_motion = 0.
max_local = 0.
names = {}
for frame in ([float(x) if '.' in x else int(x) for x in os.environ['DW8_FRAMES'].split(',')]
              if 'DW8_FRAMES' in os.environ else range(1,meta['frames']+1)):
    xyz = np.fromfile(source/('f'+str(frame).replace('.','_')+'.bin'),'<f4').reshape(-1,3)
    assert len(xyz) == sum(p['vertices'] for p in parts) and np.isfinite(xyz).all(), frame
    posed = np.split(xyz,cuts)
    body = BVHTree.FromPolygons(posed[0].tolist(),body_faces,all_triangles=True)
    skirt_leg = skirt_body = all_body = 0
    worst_mm = None
    outer = []
    offenders = {}
    for j in range(1,len(parts)):
        part = parts[j]
        surface = BVHTree.FromPolygons(posed[j].tolist(),indices[j],all_triangles=True)
        pairs = body.overlap(surface)
        all_body += len(pairs)
        if part['kind'] != 'skirt' or part['name'].lower().endswith('in'):
            continue
        outer.append(posed[j])
        skirt_body += len(pairs)
        leg_pairs = sum(bool(leg[b]) for b,_ in pairs)
        if leg_pairs:
            offenders[part['name']] = leg_pairs
            names[part['name']] = names.get(part['name'],0) + leg_pairs
        skirt_leg += leg_pairs
        # This open body mesh has no reliable global inside/outside test.
        # Report a normal-based depth only for panels with an actual crossing.
        if not leg_pairs:
            continue
        panel_depth = 0.
        for v in posed[j]:
            q,n,face,distance = body.find_nearest(v)
            if leg[face] and np.dot(v-np.asarray(q),np.asarray(n)) < 0:
                panel_depth = max(panel_depth,1000*distance)
        worst_mm = max(worst_mm or 0.,panel_depth)
    skirt = np.concatenate(outer)
    center = posed[0].mean(axis=0)
    if zero is None:
        zero = (skirt.copy(),center)
    max_motion = max(max_motion,float(np.linalg.norm(skirt-zero[0],axis=1).max()))
    max_local = max(max_local,float(np.linalg.norm((skirt-center)-(zero[0]-zero[1]),axis=1).max()))
    rows.append(dict(frame=frame,costumeBodyPairs=all_body,outerSkirtBodyPairs=skirt_body,
                     outerSkirtLegPairs=skirt_leg,legDepthEstimateMm=round(worst_mm,2) if worst_mm is not None else None,
                     skirtPanelsIntersectingLegs=offenders))
report = dict(assetSha256=meta['assetHash'],contactSha256=meta.get('contactHash'),costume=meta['costume'],clothMode=meta['clothMode'],
              poses=len(rows),frameTime=meta['frameTime'],renderParts=len(parts)-1,
              method='Three getVertexPosition + actual matrixWorld. Blender BVHTree triangle intersections. Outer skirt excludes the matching inside meshes. A body triangle is a leg if its mean thigh/calf/foot/toe bone-weight sum exceeds 0.5. Only panels crossing a leg get a nearest-face depth estimate. This local normal test on an open mesh does not measure solid penetration volume. No alpha mask is sampled.',
              finiteAll=True,maxSkirtVertexTravelM=max_motion,maxTravelRelativeToBodyCentroidM=max_local,
              posesWithOuterSkirtLegCrossings=sum(row['outerSkirtLegPairs']>0 for row in rows),
              worstByPairs=max(rows,key=lambda r:r['outerSkirtLegPairs']),
              worstByDepth=max((r for r in rows if r['legDepthEstimateMm'] is not None),
                               key=lambda r:r['legDepthEstimateMm'],default=None),
              outerSkirtLegPairsByPanel=names,focus=[r for r in rows if r['frame'] in focus],
              byFrame=rows)
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(report,separators=(',',':'))+'\n',encoding='utf8')
print('Measured',len(rows),'poses;',report['posesWithOuterSkirtLegCrossings'],'with leg crossings; worst',report['worstByDepth'],flush=True)
