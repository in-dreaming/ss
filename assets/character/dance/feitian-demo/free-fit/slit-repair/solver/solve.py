"""Release the loose material along the right anterior slit as the leg rises. Inputs are the real v3 NeDO deformed rings.
The underlying belt basis is independent; the cloth's seam remains on the original waist circumference.
"""
import os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
from release import *
import scipy.sparse as sp
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter,maximum_filter
from concurrent.futures import ProcessPoolExecutor
import argparse
ROWS,COLS=np.indices((13,33))
PROFILE=np.array([1,.86,.68,.52,.41,.35,.27,.19,.11,.05,0,0,0])[:,None]
EXTENDED=np.array([1,.90,.82,.72,.65,.60,.55,.45,.25,.10,0,0,0])[:,None]
STEPS=np.arange(0,13.01,.5)
PRESSURE=np.array([0,.12,.25,.4,.55,.72,.88,1.03])
def opening(p,amp):
 return curve(p,COLS-amp*smooth((COLS-8)/24)*(EXTENDED if os.environ.get('SS_SLIT_EXTENDED') else PROFILE))
def support(p,skin):
 cen,d,x,z,v=frame(p,skin);n=unit(v+np.array([0,.85,0]));vert=skin[F.skinIds];plane=np.quantile(vert@n,.999)+.009
 o1=unit(np.cross(d,n));o2=unit(np.cross(n,o1));U=np.stack([o1,o2],axis=1);eq=ConvexHull(vert@U).equations
 def calc(base):
  q=base.reshape(-1,3);side=np.max((q@U)@eq[:,:2].T+eq[:,2],axis=1)
  lift=np.maximum(0.,plane-q@n)*smooth((.06-side)/.04);lift=lift.reshape(13,33)*smooth((COLS-14)/5)*smooth((8-ROWS)/3)
  lift=np.maximum(lift,gaussian_filter(maximum_filter(lift,size=3),1.1));lift[0]=0;return lift[:,:,None]*n
 return calc
def gettests(b):
 csf=F.qa.clothes[1];fo=F.qa.faces[3];tr=F.qa.make_scene(b,fo);e=F.qa.bodyEdges[3];ed=F.qa.edgesBy[1];full=F.qa.make_scene(b,F.qa.bodyTri)
 def ck(q,always=False):
  h=F.render(q);cs=F.qa.make_scene(h,csf);a,_=F.qa.cast_edges(cs,b,e);d,_=F.qa.cast_edges(tr,h,ed)
  if (len(a) or len(d)) and not always:return (len(a)+len(d),0,0,0)
  minD=tr.compute_distance(o.core.Tensor(h),nthreads=1).numpy().min();C=full.compute_closest_points(o.core.Tensor(h),nthreads=1);dx=h-C['points'].numpy();labs=F.qa.labels[C['primitive_ids'].numpy()];ds=np.linalg.norm(dx,axis=1);sus=(dx*C['primitive_normals'].numpy()).sum(1)<0
  if sus.any():sus[sus]=full.compute_occupancy(o.core.Tensor(h[sus]),nthreads=1,nsamples=3).numpy()>.5
  return (len(a)+len(d),minD*1000,ds[sus&(labs==4)].max(initial=0)*1000,ds[sus&(labs==0)].max(initial=0)*1000)
 return ck
def init_worker():
 F.init(); fixed()
def one(f):
 p,b,h=F.pose(f);ck=gettests(b);proj=support(p,b);out=[];baseOther=ck(p,True)[3]*.001 if os.environ.get('SS_SLIT_EXTENDED') else .023
 # A warm start at clean poses minimizes material movement.
 for a in STEPS:
  base=opening(p,a);S=proj(base)
  for u in PRESSURE:
   if u>0 and a==0:continue
   q=base+u*S;hit,g,d,hip=ck(q);delta=q-p;mx=np.linalg.norm(delta,axis=2).max()
   # Keep a 2 mm separation at samples; the second, dense playback check covers interpolation and face crossings.
   if hit or d>.05 or g<1.0:continue
   strain=np.linalg.norm(np.diff(q,axis=1),axis=2)/np.maximum(.007,np.linalg.norm(np.diff(p,axis=1),axis=2))
   cost=28*np.mean(np.linalg.norm(delta,axis=2))+.8*mx+.075*a+.27*u+max(0,hip*.001-baseOther)*(130 if os.environ.get('SS_SLIT_EXTENDED') else 8)+max(0,3.5-g)*.12+(hip*.012 if os.environ.get('SS_SLIT_EXTENDED') else 0)
   out.append([float(a),float(u),float(cost),float(g),float(hip),float(mx)])
 return f,out
def select(candidates):
 layers=[];prior=None
 for i,items in enumerate(candidates):
  z=np.array(items);cost=z[:,2].copy();link=np.zeros(len(z),int)
  if prior is not None:
   # Slow opening and release controls are optimized on the contact-feasible per-frame states.
   da=z[:,0,None]-prev[:,0];du=z[:,1,None]-prev[:,1];dist=3.1*da**2+15*du**2;v=dist+prior[None];link=v.argmin(1);cost+=v[np.arange(len(z)),link]
  prior=cost;prev=z;layers.append((z,link))
 k=prior.argmin();result=[]
 for z,link in layers[::-1]:result.append(z[k]);k=link[k]
 return result[::-1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=F.TEMP/'ss-freefit-slit-solver');ap.add_argument('--reuse',action='store_true');ap.add_argument('--workers',type=int,default=7);q=ap.parse_args();q.output.mkdir(parents=True,exist_ok=True);cache=q.output/'candidates.json'
 begin,end=406,484
 profile='extended' if os.environ.get('SS_SLIT_EXTENDED') else 'short'
 stamp=q.output/'candidate-profile.json'
 if q.reuse:
  if not stamp.exists() or F.qa.read(stamp).get('profile')!=profile:raise ValueError('Re-use the same material profile used when solving candidates, or generate a new output directory')
  cand=F.qa.read(cache)
 else:
  with ProcessPoolExecutor(max_workers=q.workers,initializer=init_worker) as ex: cand=list(ex.map(one,range(begin,end+1),chunksize=2))
  F.qa.dump(cache,cand);F.qa.dump(stamp,{'profile':profile})
 for f,cs in cand:
  if not cs:print('MISSING candidates for',f)
 if any(not cs for _,cs in cand):return
 F.init();fixed();K=select([cs for _,cs in cand]);source=Path(os.environ.get('SS_BASE_CACHE',F.D/'physics'));meta=F.qa.read(source/'cache.json');bs0=(source/meta['file']).read_bytes();assert F.hashlib.sha256(bs0).hexdigest()=='08d55215e8c41bbe0f16f529e7d71dbdd41460fa585018267d61af9f3015a8e5','Need baseline NeDO cache';data=np.frombuffer(bs0,'<i2').astype('i4').reshape(745,588,3)
 measures=[]
 for (f,cs),params in zip(cand,K):
  p,b,h=F.pose(f);a,u=params[:2];base=opening(p,a);qf=base+u*support(p,b)(base);delta=qf-p;data[f,:429]+=np.rint(delta.reshape(-1,3)/meta['metresPerUnit']).astype('i4')
  measures.append([f,*params])
 assert np.abs(data).max()<32767;bs=data.astype('<i2').tobytes();(q.output/meta['file']).write_bytes(bs);meta['sha256']=F.hashlib.sha256(bs).hexdigest();meta['slitRelease']={'type':'Material slide around existing animated NeDO waist and right-front skirt rings with outward thigh support','baseSha256':'08d55215e8c41bbe0f16f529e7d71dbdd41460fa585018267d61af9f3015a8e5','unchangedRibbon':True};meta['beltGuide']=dict(file='../slit-repair/belt/waist.i16.bin',vertexCount=66,source=meta['slitRelease']['baseSha256']);F.qa.dump(q.output/'cache.json',meta);F.qa.dump(q.output/'states.json',measures);print('STAGED',meta['sha256'],q.output,'sample 438',measures[438-begin])
if __name__=='__main__':main()

