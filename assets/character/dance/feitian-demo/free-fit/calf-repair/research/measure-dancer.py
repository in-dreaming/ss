"""Which surfaces at frame 579 were represented by the narrow analytic shin collider?"""
import numpy as np,open3d as o,json,sys
from pathlib import Path
j=json.loads(Path(sys.argv[1]).read_text());D={}
for name in ['render','proxy']:
 v=np.array(j[name],np.float32).reshape(-1,3);ix=np.array(j[name+'Ix'],np.uint32).reshape(-1,3);assert ix.max()<len(v)
 sc=o.t.geometry.RaycastingScene(nthreads=1);sc.add_triangles(o.core.Tensor(v),o.core.Tensor(ix));D[name]={}
 for side in 'lr':
  c=next(c for c in j['caps'] if c['name']==side+' calf');a=np.array(c['a']);b=np.array(c['b']);axis=b-a;l=np.linalg.norm(axis);n=int(np.ceil(l/.0004));p=np.ascontiguousarray(a+np.linspace(0,1,n+1)[:,None]*axis,np.float32);d=sc.compute_distance(o.core.Tensor(p),nthreads=1).numpy().min();u=np.clip((v-a)@axis/l**2,0,1);vd=np.linalg.norm(v-(a+u[:,None]*axis),axis=1).min()
  D[name][side]=dict(minSurfaceToCapsuleSignedGapMm=round(float((d-c['radius'])*1000),3),minVertexToCapsuleSignedGapMm=round(float((vd-c['radius'])*1000),3),errorBoundMm=.2)
out=dict(source=j['sha'],time=j['t'],surfaces=D,method='Rendered and proxy triangle distance to line segment sampled at <=0.4 mm, minus the exact analytic capsule radius; negative values are inside, uncertainty 0.2 mm. Vertex-to-capsule distances exact. Skin depths measured separately.');Path(sys.argv[2]).write_text(json.dumps(out,indent=2),encoding='utf8');print(D)
