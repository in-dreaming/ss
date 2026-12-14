"""One-sided cloth support over the rising thigh. Directions and material data expressed in metres."""
from scan import *
from fix_seam import repair
from scipy.ndimage import gaussian_filter
tri.flags.writeable=True;w.flags.writeable=True;repair(tri,w)
def unit(x):return x/max(np.linalg.norm(x),1e-10)
vis=qa.clothes[1]
class Support(Tester):
 def __init__(self,f):
  super().__init__(f);self.f=f;self.x=Zm[f];self.leg=self.body[qa.faces[3].ravel()];center=self.leg.mean(0);_,_,axes=np.linalg.svd(self.leg-center,full_matrices=False);along=axes[0];along*=np.sign(np.dot(along,self.x[5,27]-center));up=unit(np.array([0.,1,0])-along*along[1]);self.up=up;self.fore=unit(np.cross(along,up));self.fore*=np.sign(np.dot(self.fore,self.x[0,32]-self.x[0,16]))
 def solve(self,opening,angle,lim=.28,top=None):
  am=opening*np.array([1]*5+[.85,.65,.4,.15,0,0,0,0]);
  if top is not None:am[:3]=[top,top*.70+opening*.30,top*.30+opening*.70]
  x=refit(self.x,am);high=render(x);need=np.zeros(len(high),dtype=float);n=(self.up*np.cos(np.radians(angle))-self.fore*np.sin(np.radians(angle))).astype('f');grid=np.zeros(429);foot=len(high)
  for it in range(5):
   cx=x+grid.reshape(13,33,1)*n
   qq=render(cx);nh,ids=self.test(qq,True)
   if not nh:break
   # Collect colliding and immediate neighbor faces. Sample the full faces in the initial coordinate frame.
   faces=vis[np.any(np.isin(vis,ids),axis=1)];nodes=np.unique(faces)
   # Look up support by projected ray over each affected triangle. A face straddling the silhouette is handled by its local plane.
   N=8;b=np.array([(i/N,j/N,(N-i-j)/N)for i in range(N+1) for j in range(N+1-i)],dtype='f')
   pts=np.einsum('qi,tij->tqj',b,high[faces]);ray=pts.reshape(-1,3);dirs=np.broadcast_to(-n,ray.shape);rays=np.c_[ray+n*1.3,dirs].astype('f')
   hit=self.surf.cast_rays(o.core.Tensor(rays),nthreads=1)['t_hit'].numpy().reshape(pts.shape[:2]);support=1.3-hit+.015
   # Support for an entire triangle above the locally visible front of the thigh.
   support=np.where((support>0)&(support<lim),support,0);top=np.max(np.where(support>0,np.einsum('tqj,j->tq',pts,n)+support,-10),axis=1)
   pct=np.einsum('tij,j->ti',high[faces],n);delta=top[:,None]-pct;delta=np.maximum(0,np.minimum(lim,delta))
   # Only material coordinates physically adjacent to the collision may release.
   valid=(cu[faces]>12)&(ru[faces]<10);delta*=valid;np.maximum.at(need,faces.ravel(),delta.ravel())
   for k in range(3):
    ii=tri[:,k];mask=w[:,k]>.018;np.maximum.at(grid,ii[mask],need[mask])
   g=grid.reshape(13,33)
   smooth=gaussian_filter(g,(.8,1.15),mode='nearest');grid=np.maximum(g,smooth*1.12).ravel()
   if top is not None:grid[:33]=0
  out=x+grid.reshape(13,33,1)*n;return out,self.test(render(out)),grid.max(),n
if __name__=='__main__':
 import sys
 for f in map(int,sys.argv[1:] or [438,423,445]):
  T=Support(f);print('frame',f,flush=True)
  for opening in [3,5,7]:
   for a in [-80,-40,0,30,60,80]:
    out,errs,hi,n=T.solve(opening,a);print(opening,a,errs,round(hi,3),round(np.linalg.norm(out-T.x,axis=2).max(),2),end=' | ')
   print(flush=True)
