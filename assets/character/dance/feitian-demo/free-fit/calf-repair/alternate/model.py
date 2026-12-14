"""Estimate contact bounds and route one-sided garment support on exposed, skinned lower legs."""
from pathlib import Path
import os,sys,json
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np,open3d as o
from scipy.ndimage import gaussian_filter,maximum_filter,gaussian_filter1d,maximum_filter1d
D=Path(__file__).resolve().parents[2];T=Path(os.environ['TEMP']);sys.path.insert(0,str(D/'slit-repair/solver'));import fit as F
os.environ['SS_BASE_CAPTURE']=str(T/'ss-slit-base-half');os.environ['SS_BASE_SHAPE']=str(T/'ss-slit-baseline-shape-08d55215.bin');F.init();q=F.qa
cap=T/'ss-slit-final2-half';sys.path.insert(0,str(D/'slit-repair/verification'));from delta import dat
m,tt,rows,off=dat(cap);cuts=np.array([0,off[0],off[1],off[2]]);assert np.all(np.diff(tt)>=0)
def reg(n):
 if n.endswith('_l') or n.endswith('_r'):
  k=int(n.endswith('_r'))
  if any(t in n for t in ('calf','foot','ball','knee','toe','shin','ankle')):return k
  if 'thigh' in n:return 2+k
 return 4
lab=np.array([reg(n.lower()) for n in q.M['boneNames']])[q.J];tags=np.stack([((lab==k)*q.W).sum(1)for k in range(5)],-1)[q.bodyTri].sum(1).argmax(1);face=[q.bodyTri[tags==k] for k in range(5)];edge=[q.edges(ff)for ff in face];uv=np.stack([((F.ix//33)*F.w).sum(1),((F.ix%33)*F.w).sum(1)],-1);cl=q.clothes[1];ed=q.edgesBy[1]
class State:
 def __init__(self,f):
  self.f=f;self.p,self.body,_=F.pose(f);self.i=i=np.argmin(abs(tt-f*q.M['step']));self.ribbon=rows[i,off[0]:off[1]].reshape(-1,3);self.cloth=rows[i,off[1]:].reshape(-1,3);self.sc={}
 def scene(self,k):
  if k not in self.sc:self.sc[k]=q.make_scene(self.body,face[k]);
  return self.sc[k]
 def hit(self,k,cloth,which=1,detail=False):
  tri=q.clothes[which];e=q.edgesBy[which];surf=q.make_scene(cloth,tri);a,h,fi=q.cast_edges(surf,self.body,edge[k],True);b,h=q.cast_edges(self.scene(k),cloth,e);vid=np.unique(np.r_[tri[fi].ravel(),e[b].ravel()]);return (len(a)+len(b),vid) if detail else len(a)+len(b)
if __name__=='__main__':
 for f in range(551,606,2):
  s=State(f);xy=s.cloth;hits=[s.hit(k,xy,detail=True)for k in range(4)];print(f,'L/R calf, L/R thigh', [h for h,vi in hits],[(np.round(uv[vi].min(0),1),np.round(uv[vi].max(0),1)) if len(vi) else None for h,vi in hits[:2]],'ribbon',[s.hit(k,s.ribbon,0)for k in range(2)],flush=True)
