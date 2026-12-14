"""Full-clip material contact solve. Every trigger is a posed surface crossing.
The hem relaxes up the current rendered cloth lines wherever a leg exits through it.
All material and UVs remain present; protected waist and lining points remain attached.
"""
from material import *
from scipy.ndimage import maximum_filter1d,minimum_filter1d
import concurrent.futures as cf,time,argparse
def pass1(ti):
 p=Pose(ix2[ti]);out=np.zeros(len(r),'f');info=[]
 for k in (8,9):
  n,ff=p.hits(p.sk,k,True)
  if not n:continue
  pre=prep(p,ff);env=pre[0];limit=min(8.7,12-pre[2]-.4)
  def ok(a):return not p.hits(p.sk+slid(p,pre,a),k)
  high=.45
  while high<limit and not ok(high):high=min(limit,high*1.45+.12)
  if not ok(high):
   # A conservative widen of the same trajectory protects both endpoints of large crossings.
   vv=np.unique(ids[ff]);lo,hi=c[vv].min(),c[vv].max();width=pre[-1]*1.35;mid=pre[-2];env=smooth((r-pre[2])/(12-pre[2]))*np.exp(-.5*((c-mid)/width)**2);pre=(env,*pre[1:3],mid,width)
   high=limit
  low=0
  for _ in range(6):
   cen=(low+high)/2
   if ok(cen):high=cen
   else:low=cen
  need=min(limit,high+.28)
  out=np.maximum(out,env*need);info.append((k,int(n),round(need,3),bool(ok(need))))
 return ti,out,info
def probe(ti,env=None):
 # The additional margin from empirical crossings is in material rows, then travels with the actor.
 p=Pose(ix2[ti]);uv1=uv.copy();uv1[:,0]-=env;d=chart(p.sk,uv1)-chart(p.sk,uv);d[r<=.20]=0;s=p.sk+d
 old=[p.hits(p.sk,k)for k in [8,9,3,4]];new=[p.hits(s,k)for k in [8,9,3,4]]
 return d,new,old
def pass2(args):
 ti,env=args
 if not env.any():return ti,None,None,None
 d,new,old=probe(ti,env);return ti,d,new,old
def bake(out,W=5):
 N=len(ix2);ap=np.zeros((N,len(r)),'f');stats=[];start=time.time()
 with cf.ProcessPoolExecutor(max_workers=W) as ex:
  for ti,raw,info in ex.map(pass1,range(N),chunksize=6):
   ap[ti]=raw
   if info:stats.append((ti,info))
   if ti%220==0:print('detect',ti,int(time.time()-start),flush=True)
 # Smooth, slightly extended envelopes prevent seams from jumping when a crossing ends.
 env=np.maximum(ap,gaussian_filter1d(maximum_filter1d(ap,neighborhood(.08333),axis=0),sigma(.040),axis=0));env=gaussian_filter1d(maximum_filter1d(env,neighborhood(.01667),axis=0),sigma(.018333),axis=0)
 d=np.zeros((N,len(r),3),'f');res=[];out.mkdir(exist_ok=True,parents=True);np.save(out/'envelope.npy',env);np.save(out/'raw.npy',ap);(out/'fit.json').write_text(json.dumps(stats))
 with cf.ProcessPoolExecutor(max_workers=W) as ex:
  for ti,vec,nn,oo in ex.map(pass2,enumerate(env),chunksize=6):
   if vec is not None:d[ti]=vec;res.append([ti,nn,oo]) if any(nn) else None
   if ti%250==0:print('validation',ti,flush=True)
 print('remaining',len(res),res[:25],flush=True);data=np.rint(d/.0001).astype('<i2');data.tofile(out/'deltas.i16.bin');(out/'checks.json').write_text(json.dumps(res));print('output',out,hashlib.sha256(data.tobytes()).hexdigest(),np.linalg.norm(d,axis=2).max(),np.linalg.norm(np.diff(d,axis=0),axis=2).max(),flush=True)
if __name__=='__main__':
 ag=argparse.ArgumentParser();ag.add_argument('out',type=Path);ag.add_argument('--workers',type=int,default=5);q=ag.parse_args();bake(q.out,q.workers)
