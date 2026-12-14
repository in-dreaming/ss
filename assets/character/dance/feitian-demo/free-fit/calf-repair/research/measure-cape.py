"""Measure the upstream moving shin against every cape triangle without changing the simulation."""
from pathlib import Path
import argparse,base64,json
import numpy as np,open3d as o
p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
j=json.loads(args.capture.read_text());faces=np.array(j['ix'],np.uint32).reshape(-1,3);r=[]
for f in j['frames']:
 v=np.frombuffer(base64.b64decode(f['positions']),'<f4').reshape(-1,4)[:,:3].copy();sc=o.t.geometry.RaycastingScene(nthreads=1);sc.add_triangles(o.core.Tensor(v),o.core.Tensor(faces));row={}
 for k,side in [(4,'left'),(6,'right')]:
  c=f['capsules'][k];a=np.array(c['a']);b=np.array(c['b']);u=b-a;L=np.linalg.norm(u)
  n=int(np.ceil(L/.0004));line=np.ascontiguousarray(a+np.linspace(0.,1.,n+1)[:,None]*u,np.float32);m=sc.compute_distance(o.core.Tensor(line),nthreads=1).numpy().min()
  ud=np.clip((v-a)@u/(L*L),0,1)[:,None];vertex=np.linalg.norm(v-(a+ud*u),axis=1).min()
  row[side]={'visibleShinSurfaceGapEstimateMm':round(float(1000*(m-.062)),4),'colliderSurfaceGapEstimateMm':round(float(1000*(m-c['radius'])),4),'colliderVertexGapMm':round(float(1000*(vertex-c['radius'])),4),'centerlineErrorBoundMm':round(float(1000*L/(2*n)),6)}
 r.append({'step':f['step'],'sides':row})
def key(res,n):return min((r['sides'][n][res],r['step']) for r in rows)
rows=r;summary={n:{s:key(s,n) for s in rows[0]['sides'][n]} for n in ['left','right']}
out={'commit':j['commit'],'htmlSha256':j['htmlSha'],'three':j['three'],'frames':len(rows),'dt':j['dt'],'clothVertices':len(v),'triangles':len(faces),'sides':summary,'method':'Unmodified upstream simulation steps, only reading GPU output. Closest distance from each shin capsule axis to the whole triangulated cape, sampled at ≤0.4 mm along the axis. The analytical surface gap lies in estimate minus 0.20 mm through estimate. Visible shin is a faceted mesh inscribed in a 62-mm-radius capsule with the same centerline as its 75-mm collision capsule. Positive lower bound rules out penetration of its entire visible shin. Only shins and these poses were tested.','samples':rows};args.out.write_text(json.dumps(out,indent=2),encoding='utf8');print({k:out[k] for k in ['frames','sides']})
