"""Contact-triggered skirt flare via smooth radial scaling of the visible fabric about the waist.
Outward support planes are computed from actual triangles, per height and lateral projection.
No gesture IDs or frame-dependent coefficients are used in the correction.
"""
import os,sys,math
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from scipy.spatial.distance import cdist
D=Path(__file__).resolve().parents[1];sys.path.insert(0,str(D/'solver'));import geometry as g
R=g.r;U=g.c;tri=g.ids;regions=[8,9,3,4];feet=np.concatenate([g.faces[k] for k in regions],axis=0)

def field(p,rounds=9,max_m=.40,angular=.08,vertical=.085,multiplicative=False):
 source=p.sk;mid=p.waist[[0,2]];rel=source[:,[0,2]]-mid;rho=np.maximum(.025,np.linalg.norm(rel,axis=1));dirs=rel/rho[:,None];th=np.arctan2(rel[:,1],rel[:,0]);ax=(th[:,None]-th[None,:]+np.pi)%(2*np.pi)-np.pi;height=source[:,1];bounds=g.smooth((R-.40)/1.15)
 # All nearby layers respect exactly the same direction and displacement law through space.
 # The per-contact envelope spreads radially, covering the three corners of any crossing facet.
 dd=(ax*.275/angular)**2+((height[:,None]-height[None,:])/vertical)**2
 kernel=np.exp(-.5*dd);xy=p.b[feet][:,:,[0,2]];h=p.b[feet][:,:,1];hlo=h.min(1);hhi=h.max(1);A=np.zeros(len(source));scores=[]
 for it in range(rounds+1):
  z=source.copy();z[:,[0,2]]+=dirs*(A*bounds)[:,None];counts=[];hs=[]
  for k in regions:
   c,ff=p.hits(z,k,True);counts.append(c);hs.extend(ff)
  scores.append((sum(counts),counts,float(A.max()),z.copy()));
  if not any(counts) or it==rounds:break
  need=np.zeros(len(z));
  for idx in set(hs):
   corners=tri[idx];q=z[corners];mean=q[:,[0,2]].mean(0);n=(mean-mid);n/=max(np.linalg.norm(n),.00001);t=np.array([-n[1],n[0]]);v=q[:,[0,2]]@t;ok=(hhi>=q[:,1].min()-.003)&(hlo<=q[:,1].max()+.003);skin=xy[ok];d=skin@t;skin=skin[(d.max(1)>=v.min()-.002)&(d.min(1)<=v.max()+.002)];
   if not len(skin):continue
   support=(skin@n).max()+.005;dirs0=np.maximum(.30,dirs[corners]@n);demand=np.maximum(0,(support-q[:,[0,2]]@n)/dirs0);np.maximum.at(need,corners,demand)
  nodes=np.flatnonzero(need>.0001)
  if not len(nodes):break
  accepted=np.minimum(A[nodes]+need[nodes]*1.04,max_m);opt=np.max(kernel[:,nodes]*(accepted/(rho[nodes] if multiplicative else 1))[None,:],axis=1)*(rho if multiplicative else 1);A=np.minimum(max_m,np.maximum(A,opt))
 z=min(scores,key=lambda q:(q[0],q[2]));return z,scores

def localself(q):
 import open3d as o;m=o.geometry.TriangleMesh(o.utility.Vector3dVector(q.astype('f8')),o.utility.Vector3iVector(tri));s=np.asarray(m.get_self_intersecting_triangles()).reshape(-1,2);
 if len(s):
  uv=g.uv[tri].mean(1);diff=np.abs(uv[s[:,0]]-uv[s[:,1]]);s=s[(diff[:,0]>1.6)|(diff[:,1]>3.5)]
 return len(s)
if __name__=='__main__':
 for f in map(float,sys.argv[1:] or (95,95.1,145,353,353.1,578)):
  p=g.Pose(np.argmin(abs(g.tm-f*g.normstep)));res,s=field(p);print(f,'start',s[0][1],'end',res[:3],'old/new folds',localself(p.sk),localself(res[-1]),'path',[(v[1],round(v[2],3))for v in s],flush=True)