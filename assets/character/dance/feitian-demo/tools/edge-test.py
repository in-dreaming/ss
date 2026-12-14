"""Run after tools/gather.cjs, measure.py, edges.cjs. Undirected tested edges may repeat at UV seams."""
import json,sys,struct,re
from pathlib import Path
import numpy as np
import open3d as o3
from measure import load
d=Path(sys.argv[1]);meta,fs,sets,tri,sizes,data=load(d);m=json.loads((d/'edges.json').read_text());result={}
# Use the closest skin triangle's three vertices and their actual rig weights to describe contact.
asset=Path(__file__).resolve().parents[3]/'body'/'metahuman_hanfu'/'hanfu-dancer.glb'
with asset.open('rb') as fp:
    fp.seek(12);size,typ=struct.unpack('<II',fp.read(8));g=json.loads(fp.read(size))
jn=[g['nodes'][i]['name'] for i in g['skins'][0]['joints']]
def segment(n):
    n=n.lower();s=' L' if n.endswith('_l') else ' R' if n.endswith('_r') else ''
    for k,tag in [('upperarm','upper arm'),('lowerarm','forearm'),('clavicle','shoulder'),('scapula','shoulder'),('neck','neck'),('head','head'),('facial','head'),('spine','trunk'),('rib','trunk'),('thigh','thigh'),('calf','calf'),('pelvis','pelvis')]:
        if k in n:return tag+s
    if any(k in n for k in ['index','pinky','middle','ring','thumb','wrist','hand']):return 'hand'+s
    return n
tags=[segment(n) for n in jn];ww=np.concatenate([x[1] for x in sets]);jj=np.concatenate([x[2] for x in sets])
for frame in m['frameIds']:
    raw=data[fs.index(frame)];blocks=np.split(raw,np.cumsum(sizes)[:-1]);bone=blocks[0].reshape(meta['joints'],4,4);world=blocks[1].reshape(-1,4,4);verts=[]
    for mi,(h,w,j,_) in enumerate(sets):
        v=sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,bone[j[:,k]]) for k in range(4));verts.append((v@world[mi])[:,:3])
    sc=o3.t.geometry.RaycastingScene(nthreads=6);sc.add_triangles(o3.core.Tensor(np.ascontiguousarray(np.concatenate(verts))),o3.core.Tensor(tri))
    edges=np.fromfile(d/f'edges-{frame}.bin',dtype='<f4').reshape(-1,6);a=edges[:,:3];v=edges[:,3:]-a;length=np.linalg.norm(v,axis=1)
    lens=length>.00025;dire=v/np.maximum(1e-8,length[:,None]);ray=np.ascontiguousarray(np.hstack([a,dire]));cast=sc.cast_rays(o3.core.Tensor(ray),nthreads=6);t=cast['t_hit'].numpy()
    hit=lens&(t>.0001)&(t<length-.0001);result[frame]={k:{'crossingEdges':int(x.sum()),'testedEdges':int(len(x))} for k,x in zip(meta['regions'],np.split(hit,np.cumsum(m['counts'])[:-1]))}
    start=0
    for key,count in zip(meta['regions'],m['counts']):
        idx=np.flatnonzero(hit[start:start+count])+start
        selected=idx[np.linspace(0,len(idx)-1,min(len(idx),20),dtype=int)] if len(idx) else []
        points=a[selected]+dire[selected]*t[selected,None] if len(selected) else np.empty((0,3))
        result[frame][key]['crossingPoints']=[float(f'{v:.5f}') for v in points.flatten()];start+=count
    for key,flat in zip(meta['regions'],blocks[2:]):
        pts=flat.reshape(-1,3).copy();dists=sc.compute_signed_distance(o3.core.Tensor(pts),nthreads=6,nsamples=3).numpy()
        cp=sc.compute_closest_points(o3.core.Tensor(pts),nthreads=6);delta=pts-cp['points'].numpy();inw=(delta*cp['primitive_normals'].numpy()).sum(1)<0;dists=np.where(inw,dists,1)
        ix=int(dists.argmin());depth=max(float(-dists[ix])*1000,0);entry=result[frame][key];entry['sampleDepthMm']=round(depth,2)
        if depth>.01:
            ids=tri[int(cp['primitive_ids'].numpy()[ix])];u,v=cp['primitive_uvs'].numpy()[ix];tot={}
            for vertex,bary in zip(ids,[1-u-v,u,v]):
                for j,w in zip(jj[vertex],ww[vertex]):tot[tags[j]]=tot.get(tags[j],0)+float(w*bary)
            entry['nearestSkinRegionByWeight']=max(tot,key=tot.get);entry['point']=np.round(pts[ix],6).tolist()
out={'method':'First hit along each selected render garment edge against the posed body/face triangles. Ignores contacts within 0.1 mm of either endpoint and edges shorter than 0.25 mm. Counts are mesh-edge records, including UV seams; they are not counts of distinct holes. These rows supplement the all-frame vertex measurement.', 'frames':result};Path(sys.argv[2]).write_text(json.dumps(out,indent=2),encoding='utf8');print(result)
