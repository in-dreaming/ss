"""Measure narrow-phase intersections of ss's actual posed outfit, skin and ponytail meshes."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

stage, output = map(Path,sys.argv[sys.argv.index('--')+1:])
run = json.loads((stage/'run.json').read_text())
run['method'] = ('Blender BVHTree.overlap on posed triangles actually present in the visible costume and body mesh. '
                 'Triangle-pair counts reflect topology and contacts, including inner-facing surfaces; they are not '
                 'millimetres of penetration or visible pixels. Alpha-cutout triangles are included in full. '
                 'Body triangles are grouped by summed skinning weight.')
run['results'] = {}
for costume in run['costumes']:
    directory=stage/costume
    meta=json.loads((directory/'meshes.json').read_text())
    meshes=meta['meshes']
    groups=meta['regions']
    counts=[m['vertices'] for m in meshes]
    faces=[np.fromfile(directory/f'index{i}.bin','<u4').reshape(-1,3).tolist() for i in range(len(meshes))]
    regions=np.fromfile(directory/'body-regions.bin','u1')
    assert len(regions)==len(faces[0])
    pony=next((i for i,m in enumerate(meshes) if m['part']=='ponytail'),None)
    by_frame={}
    skirt_summary={}
    for frame in run['frames']:
        points=np.fromfile(directory/f'f{frame}.bin','<f4').reshape(-1,3)
        assert len(points)==sum(counts) and np.isfinite(points).all(),frame
        body,*garments=np.split(points,np.cumsum(counts)[:-1])
        nodes=[body,*garments]
        trees=[BVHTree.FromPolygons(v.tolist(),fs,all_triangles=True) for v,fs in zip(nodes,faces)]
        row={'bodyByPart':{},'ponytailByPart':{},'outerSkirtSkinProximity':{}}
        skirt_counts=Counter()
        for i,mesh in enumerate(meshes):
            if i==0 or i==pony:continue
            cross=trees[0].overlap(trees[i])
            if cross:
                r=Counter(groups[regions[b]] for b,_ in cross)
                row['bodyByPart'][mesh['name']]=dict(sorted(r.items()))
                if mesh['part']=='skirt' and not mesh['name'].endswith('in'):
                    skirt_counts.update(r)
                    if frame in [96,354,355,357,439,439.5,444,445,446,447,448,449,450,578.5,579]:
                        # Local depth is sampled only on outer skirt triangles which cross the
                        # actual body. Faces near a skin surface are classified by its normal.
                        hits={}
                        crossing_triangles={g for _,g in cross}
                        for vi in {v for g in crossing_triangles for v in faces[i][g]}:
                            p=Vector(nodes[i][vi])
                            nearest,normal,tri,dist=trees[0].find_nearest(p,.05)
                            if tri is not None and dist>.0005 and (p-nearest).dot(normal)<0:
                                group=groups[regions[tri]]
                                hits.setdefault(group,[]).append(1000*dist)
                        if hits:
                            row['outerSkirtSkinProximity'][mesh['name']]={r:{'vertices':len(v),'maxMm':round(max(v),1)} for r,v in hits.items()}
            if pony is not None:
                hair=trees[pony].overlap(trees[i])
                if hair:row['ponytailByPart'][mesh['name']]=len(hair)
        skirt_summary[str(frame)]=dict(skirt_counts)
        if len(run['frames'])<=80 or not float(frame).is_integer() or frame in [1,96,*range(349,361),439,*range(444,451),555,579,584]:
            by_frame[str(frame)]=row
    run['results'][costume]={'clothMode':meta['clothMode'],'meshes':meshes,'rows':by_frame,
                            'outerSkirtIntersectingPairsByFrameAndBodyRegion':skirt_summary}
run['outerSkirtSkinProximityMethod']=('At selected poses, sample vertices on intersecting outer-skirt triangles. '
   'Within 50 mm of the nearest skin triangle, report inward signed samples deeper than 0.5 mm. '
   'A local unsigned distance with a nearest-normal sign is not an exact solid-body penetration depth. '
   'Pairs without inward-sampled vertices can still intersect.')
output.write_text(json.dumps(run,indent=2)+'\n',encoding='utf-8')
print('Saved',output,flush=True)
