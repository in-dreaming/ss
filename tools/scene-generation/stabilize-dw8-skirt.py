"""Stabilize the contact bake and preserve the source drape wherever it clears the legs.

blender -b -P tools/scene-generation/stabilize-dw8-skirt.py -- <raw-capture> <initial-bake-dir> <output-dir>
"""
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree


source, initial, destination = map(Path,sys.argv[sys.argv.index('--')+1:])
sys.argv=['bake','--',str(source),str(initial)]
shared=runpy.run_path(str(Path(__file__).with_name('bake-dw8-skirt.py')))
meta,panels,cuts,lower_faces=(shared[k] for k in ['meta','panels','cuts','lower_faces'])
n=meta['frames']
descriptor=json.loads((initial/'skirt-contact.json').read_text())
raw=np.fromfile(initial/descriptor['file'],'<f4').reshape(n,-1,3)
base=np.zeros_like(raw)
face_sets=[p['faces'].tolist() for p in panels]
count=[len(p['seam']) for p in panels]
starts=np.cumsum([0]+count)
contacts=np.zeros((n,len(panels)),dtype=bool)
stress=np.zeros_like(contacts,dtype=float)
for f in range(n):
    meshes=np.split(np.fromfile(source/f'f{f+1}.bin','<f4').reshape(-1,3),cuts)
    legs=BVHTree.FromPolygons(meshes[0].tolist(),lower_faces,all_triangles=True)
    for j,p in enumerate(panels):
        v=meshes[p['j']]
        base[f,starts[j]:starts[j+1]]=v
        w=v[p['nearest']]
        sheet=BVHTree.FromPolygons(w.tolist(),face_sets[j],all_triangles=True)
        contacts[f,j]=bool(sheet.overlap(legs))
        a,b=p['links'][:p['structural']].T
        stretch=(np.linalg.norm(w[b]-w[a],axis=1)-p['lengths'][:len(a)]).max()
        stress[f,j]=np.clip((stretch-.145)/.095,0,1)


def lowpass(x,sigma):
    radius=int(np.ceil(3*sigma))
    kernel=np.exp(-np.arange(-radius,radius+1)**2/(2*sigma*sigma))
    kernel/=kernel.sum()
    return sum(w*x[np.clip(np.arange(n)+i,0,n-1)] for i,w in zip(range(-radius,radius+1),kernel))


for j in range(len(panels)):
    # Start moving before contact and let the skirt settle after it. Retain the
    # authored skinned silhouette in poses that need neither contact nor length repair.
    flags=contacts[:,j].astype(float)
    activity=np.maximum.reduce([flags[np.clip(np.arange(n)+k,0,n-1)] for k in range(-3,4)])
    weight=np.maximum(lowpass(activity,1.4),lowpass(stress[:,j],1.2))
    raw[:,starts[j]:starts[j+1]]*=weight[:,None,None]
smoothed=lowpass(raw,2.)
trans=np.zeros((n,len(panels),3))
dirs=[]
for i in range(32):
    y=1-2*(i+.5)/32
    angle=np.pi*(3-np.sqrt(5))*i
    dirs.append([np.sqrt(1-y*y)*np.cos(angle),y,np.sqrt(1-y*y)*np.sin(angle)])
dirs=np.asarray(dirs)
for f in range(n):
    pts=np.fromfile(source/f'f{f+1}.bin','<f4').reshape(-1,3)[:cuts[0]]
    legs=BVHTree.FromPolygons(pts.tolist(),lower_faces,all_triangles=True)
    for j,p in enumerate(panels):
        s=slice(starts[j],starts[j+1])
        v=(base[f,s]+smoothed[f,s])[p['nearest']]
        def crossings(v):
            return len(BVHTree.FromPolygons(v.tolist(),face_sets[j],all_triangles=True).overlap(legs))
        hits=crossings(v)
        if not hits:continue
        mobility=(.18+.82*p['mobile'])[:,None]
        best=hits
        for distance in [.004,.009,.018,.030,.045,.060]:
            for axis in dirs:
                displacement=distance*axis
                score=crossings(v+mobility*displacement)
                if score<best:
                    best=score;trans[f,j]=displacement
                    if not score:break
            if not best:break
trans=lowpass(trans,.65)
for j,p in enumerate(panels):
    weights=(.18+.82*p['mobile'][p['seam']])[None,:,None]
    smoothed[:,starts[j]:starts[j+1]]+=trans[:,j,None,:]*weights
# Filtering near a grazing contact can lose a few millimetres of clearance.
# Use the smallest final translation that clears the actual leg triangles;
# bound any return towards the unsmoothed solution to keep the motion stable.
exact=np.fromfile(initial/descriptor['file'],'<f4').reshape(n,-1,3)
remaining={}
for f in range(n):
    pts=np.fromfile(source/f'f{f+1}.bin','<f4').reshape(-1,3)[:cuts[0]]
    legs=BVHTree.FromPolygons(pts.tolist(),lower_faces,all_triangles=True)
    hits=0
    for j,p in enumerate(panels):
        s=slice(starts[j],starts[j+1])
        def count_pairs(displacement):
            q=(base[f,s]+displacement)[p['nearest']]
            return len(BVHTree.FromPolygons(q.tolist(),face_sets[j],all_triangles=True).overlap(legs))
        start=smoothed[f,s].copy()
        best=count_pairs(start)
        if not best: continue
        weights=(.18+.82*p['mobile'][p['seam']])[:,None]
        for distance in [.0015,.003,.006,.010,.016,.024,.035,.050]:
            for axis in dirs:
                test=start+weights*(distance*axis)
                score=count_pairs(test)
                if score<best:
                    best=score;smoothed[f,s]=test
                    if not best:break
            if not best:break
        if best:
            change=exact[f,s]-start
            amplitude=np.linalg.norm(change,axis=1).max()
            for amount in np.linspace(.125,1.,8):
                if amount*amplitude>.060:break
                test=start+amount*change
                score=count_pairs(test)
                if score<best:
                    best=score;smoothed[f,s]=test
                    if not best:break
        hits+=best
    if hits: remaining[f+1]=hits
destination.mkdir(parents=True,exist_ok=True)
data=smoothed.astype('<f4').tobytes();(destination/descriptor['file']).write_bytes(data)
descriptor['sha256']=hashlib.sha256(data).hexdigest()
(destination/'skirt-contact.json').write_text(json.dumps(descriptor,separators=(',',':'))+'\n')
(destination/'residual.json').write_text(json.dumps(remaining))
print('Stabilized',n,'poses, correction step maximum',np.linalg.norm(np.diff(smoothed,axis=0),axis=2).max(),flush=True)
