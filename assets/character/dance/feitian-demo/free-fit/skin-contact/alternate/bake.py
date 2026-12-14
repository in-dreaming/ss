"""Bake a continuous contact-triggered radial field without pose- or time-specific branches."""
from flare import *
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
import json,sys,argparse

def solve(i):
 p=g.Pose(g.ix2[i]);hit=[p.hits(p.sk,k)for k in regions[:2]]
 if not any(hit):return i,None,None
 b,s=field(p,angular=.14,vertical=.14);z=b[-1];dst=np.linalg.norm(z-p.sk,axis=1);base=localself(p.sk);return i,dst,(s[0][1],b[1],base,localself(z),float(dst.max()))

def roundcheck(z):
 i,d=z;p=g.Pose(g.ix2[i]);old=p.sk;new=old+d;oldH=[p.hits(old,k)for k in regions];newH=[p.hits(new,k)for k in regions];fo=localself(old);fn=localself(new);return i,oldH,newH,fo,fn,round(float(np.linalg.norm(d,axis=1).max()),4)
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('out',type=Path);pa.add_argument('--workers',type=int,default=3);pa.add_argument('--reuse',action='store_true');a=pa.parse_args();a.out.mkdir(exist_ok=True,parents=True);N=len(g.ix2);record=[]
 if not a.reuse:
  raw=np.zeros((N,len(R)),'f');
  with ProcessPoolExecutor(a.workers)as ex:
   for i,amp,rec in ex.map(solve,range(N),chunksize=7):
    if rec is not None:raw[i]=amp;record.append((i,rec))
    if i%200==0:print('solve',i,flush=True)
  np.save(a.out/'raw.npy',raw);(a.out/'raw-check.json').write_text(json.dumps(record))
 else:raw=np.load(a.out/'raw.npy')
 # Spread the active constrained geometry on the material smoothly in time while retaining minimum clearance.
 A=np.maximum(raw,gaussian_filter1d(maximum_filter1d(raw,9,axis=0),2.,axis=0,mode='nearest'))
 offsets=np.zeros((N,len(R),3),'f');ids=np.flatnonzero(A.max(1)>.00002)
 for i in ids:
  sk=g.snap[g.ix2[i],g.split[1]:].reshape(-1,3);rel=sk[:,[0,2]]-sk[R<.1].mean(0)[[0,2]];dd=rel/np.maximum(.025,np.linalg.norm(rel,axis=1,keepdims=True))*A[i,:,None];offsets[i,:,0]=dd[:,0];offsets[i,:,2]=dd[:,1]
 packed=np.rint(offsets/.0001).astype('<i2');packed.tofile(a.out/'displacements.i16.bin');allr=[]
 with ProcessPoolExecutor(a.workers)as ex:
  for j,r in enumerate(ex.map(roundcheck,[(i,packed[i].astype('f')*.0001)for i in ids],chunksize=6)):
   allr.append(r)
   if j%100==0:print('check',j,'/',len(ids),flush=True)
 (a.out/'tracking.json').write_text(json.dumps(allr,default=lambda x:x.item()));print('changed',len(ids),'unresolved',sum(sum(r[2])>0 for r in allr),'worstAddedSelf',max((r[4]-r[3] for r in allr),default=0),flush=True)