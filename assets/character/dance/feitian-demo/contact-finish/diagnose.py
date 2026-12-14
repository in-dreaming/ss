from pathlib import Path
import json,sys,struct,numpy as np
import open3d as o3
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'tools'))
from measure import load
src=Path(sys.argv[1]);meta,frames,sets,tri,sizes,data=load(src);f=(Path(__file__).resolve().parents[3]/'body/metahuman_hanfu/hanfu-dancer.glb').open('rb');f.read(12);n=struct.unpack('<I',f.read(4))[0];f.read(4);g=json.loads(f.read(n));bon=[g['nodes'][j]['name'] for j in g['skins'][0]['joints']];n=meta['joints']
tt=np.concatenate([np.array([bon[j[wi.argmax()]] for j,wi in zip(js,w)]) for h,w,js,pr in sets]);ten=o3.core.Tensor;rows=[]
for f,raw in zip(frames,data):
 blocks=np.split(raw,np.cumsum(sizes)[:-1]);joints=blocks[0].reshape(n,4,4);world=blocks[1].reshape(-1,4,4);pos=[]
 for mi,(h,w,js,probes) in enumerate(sets):
  v=np.zeros((len(h),4),np.float32)
  for k in range(4):v+=w[:,k,None]*np.einsum('ij,ijk->ik',h,joints[js[:,k]],optimize=False)
  pos.append((v@world[mi])[:,:3])
 verts=np.ascontiguousarray(np.concatenate(pos));pts=np.ascontiguousarray(np.concatenate([x.reshape(-1,3) for x in blocks[2:]]));sc=o3.t.geometry.RaycastingScene(nthreads=4);sc.add_triangles(ten(verts),ten(tri));res=sc.compute_closest_points(ten(pts));disp=pts-res['points'].numpy();dist=np.linalg.norm(disp,axis=1);inside=sc.compute_occupancy(ten(pts),nthreads=4,nsamples=3).numpy()>.5;depth=dist*1000*inside*(np.sum(disp*res['primitive_normals'].numpy(),axis=1)<0);off=0
 for r,c in zip(meta['regions'],meta['counts']):
  de=depth[off:off+c];ix=np.argmax(de)+off
  if depth[ix]>7:
   row={'f':f,'region':r,'source':tt[tri[res['primitive_ids'].numpy()[ix],0]],'mm':round(float(depth[ix]),2),'p':pts[ix].tolist()};rows.append(row)
  off+=c
print(*sorted(rows,key=lambda v:-v['mm'])[:28],sep='\n')
