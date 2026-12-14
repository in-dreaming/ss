from material import *
def remote():
 uvf=uv[ids];lo=uvf.min(1);hi=uvf.max(1);mesh=o.geometry.TriangleMesh();mesh.triangles=o.utility.Vector3iVector(ids.astype('i4'))
 def intersect(q):
  mesh.vertices=o.utility.Vector3dVector(q.astype('f8'));pp=np.asarray(mesh.get_self_intersecting_triangles(),dtype=int).reshape(-1,2);x,y=pp.T;g=np.maximum(lo[x],lo[y])-np.minimum(hi[x],hi[y]);far=np.any(g>1.05,axis=1);sd=32+np.minimum(lo[x,1],lo[y,1])-np.maximum(hi[x,1],hi[y,1]);wa=(np.maximum(lo[x,0],lo[y,0])<=1)&(g[:,0]<=1.05)&(g[:,1]>1.05)&(sd<=1.05);return set(map(tuple,np.sort(pp[far&~wa],1)))
 return intersect
distal=remote()
def metric(q,p):
 # Relative edge length over every non-degenerate rendered triangle edge.
 a0=np.linalg.norm(p[ed[:,0]]-p[ed[:,1]],axis=1);b=np.linalg.norm(q[ed[:,0]]-q[ed[:,1]],axis=1);ok=(a0>.005);xl=np.abs(np.log(np.maximum(1.e-4,b[ok]/a0[ok])));return np.mean(xl**2)**.5+.1*np.quantile(xl,.99)
def setup2(p,en):
 q=p.sk;orig=chart(q,uv);dest=uv.copy();dest[:,0]-=en;old=chart(q,dest)-orig;rad=q-p.waist;rad[:,1]=0;rad=unit(rad)
 # A gentle smooth lateral response lets the leg carry the cloth before the hem needs to lift.
 return orig,np.linalg.norm(old,axis=1)[:,None]*rad*.8
def state(p,en,orig,n,t):
 dest=uv.copy();dest[:,0]-=en*(1-t);return chart(p.sk,dest)-orig+t*n
