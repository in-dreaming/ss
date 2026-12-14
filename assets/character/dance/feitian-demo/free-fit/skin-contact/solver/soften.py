"""Choose a smoother outward drape before allowing the hem to gather, using actual clothed poses."""
from blend import *
from scipy.ndimage import minimum_filter1d
import concurrent.futures as cf,argparse
EN=None
def init(e):
 global EN;EN=np.load(e)
def fit_one(k):
 ev=EN[k];p=Pose(ix2[k]);orig,n=setup2(p,ev);sf=distal(p.sk);best=0;ms=[]
 for t in np.arange(.1,.61,.1):
  q=p.sk+state(p,ev,orig,n,t)
  if any(p.hits(q,h) for h in [8,9,3,4]) or distal(q)-sf:break
  best=t
 return k,float(best)
def bake(src,dst,W=5):
 dst.mkdir(exist_ok=True,parents=True);e=src/'envelope.npy';env=np.load(e);active=np.flatnonzero(env.any(1));tau=np.ones(len(env))*.6
 with cf.ProcessPoolExecutor(max_workers=W,initializer=init,initargs=(e,)) as ex:
  for j,(k,t) in enumerate(ex.map(fit_one,active,chunksize=4)):
   tau[k]=t
   if j%100==0:print('shape fit',j,'/',len(active),flush=True)
 tau=np.minimum(tau,gaussian_filter1d(minimum_filter1d(tau,neighborhood(.03333)),sigma(.025)))*.94;np.save(dst/'tau.npy',tau)
 dense=np.zeros((len(env),len(r),3),'f');em=[];m0=[];m1=[]
 for k in active:
  from types import SimpleNamespace
  sk=snap[ix2[k],split[1]:].reshape(-1,3);p=SimpleNamespace(sk=sk,waist=sk[r<.1].mean(0));orig,n=setup2(p,env[k]);v=state(p,env[k],orig,n,tau[k]);q=sk+v;base=state(p,env[k],orig,n,0);dense[k]=v
  m0.append(metric(p.sk+base,p.sk));m1.append(metric(q,p.sk))
 raw=np.rint(dense/.0001).astype('<i2');raw.tofile(dst/'deltas.i16.bin');print('material strain rms percentile p95',np.quantile(m0,.95),np.quantile(m1,.95),'max disp & speed',np.linalg.norm(dense,axis=2).max(),np.linalg.norm(np.diff(dense,axis=0),axis=2).max(),hashlib.sha256(raw.tobytes()).hexdigest(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=5);q=p.parse_args();bake(q.source,q.output,q.workers)
