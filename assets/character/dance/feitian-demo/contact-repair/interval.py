"""Check/condition the actual inter-sample geometry over the diagnosed turn.
Usage: interval.py WORK CANDIDATE.f32 OUTPUT_PREFIX [--correct]
Outputs the per-pose comparison and optional sub-frame residual knots in world metres.
"""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,sys,json,concurrent.futures,argparse
from solver import RepairTopology,Collider,norm
from minify import counts,seam_mean,minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from measure import load
def init(root,candidate,correct):
 global state
 d=Path(root);s=d/('subframes-full' if (d/'subframes-full/cloth.f32').exists() else 'subframes');top=np.load(d/'topology.npz');reg=top['region'];M=RepairTopology(top['rest'],top['triangles'],reg)
 m=json.loads((d/'meta.json').read_text());n=m['N'];mp=lambda f,h:np.memmap(f,'<f4','r',shape=(h,n,3));B=mp(d/'cloth.f32',m['frameCount']);Q=mp(d/candidate,m['frameCount'])
 mesh=np.repeat(np.arange(len(m['nodes'])),[len(r['vertices']) for r in m['nodes']]);keys=np.column_stack((mesh,np.round(top['rest']*1e5).astype(int)));_,gi,c=np.unique(keys,axis=0,return_inverse=True,return_counts=True);M.seam_i=np.flatnonzero(c[gi]>1);gr,M.seam_g=np.unique(gi[M.seam_i],return_inverse=True);M.seam_count=c[gr]
 meta,fs,ss,tri,sizes,snap=load(s);state=(M,meta,fs,ss,tri,np.cumsum(sizes)[:-1],snap,B,Q,mp(s/'cloth.f32',len(fs)),correct)
def run(i):
 M,meta,fs,ss,tri,cut,snap,B,Q,pos,correct=state;f=fs[i];a=int(f);b=min(a+1,len(B)-1);t=f-a
 bl=np.split(snap[i],cut);jm=bl[0].reshape(meta['joints'],4,4);wo=bl[1].reshape(-1,4,4)
 skin=np.ascontiguousarray(np.concatenate([(sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,jm[j[:,k]]) for k in range(4))@wo[z])[:,:3] for z,(h,w,j,_) in enumerate(ss)]))
 sc=Collider(skin,tri,1);p0=pos[i].copy();q=p0+np.float32(.000025)*(np.rint((Q[a]-B[a])/.000025)*(1-t)+np.rint((Q[b]-B[b])/.000025)*t)
 enabled=[bool(np.any(np.abs(Q[a][M.region==k]-B[a][M.region==k])>.0001) or np.any(np.abs(Q[b][M.region==k]-B[b][M.region==k])>.0001)) for k in (1,2,3)]
 entry={'frame':f,'previous':counts(M,sc,p0),'interpolated':counts(M,sc,q)};best=q.copy();keys=list(entry['interpolated']);r=M.region
 # Leave the existing movement alone when it passes both regression checks. Fully
 # solve only the actual target patch near its key. This preserves damped transitions
 # instead of pushing each partly corrected fold all the way out again at each knot.
 primary=[abs(f-348)<1.05,abs(f-359)<1.05,False]
 anchor=[abs(f-348)<.13,abs(f-359)<.18,False]
 def needs(k,x):
  oe,od=entry['previous'][k];return enabled[k] and ((anchor[k] and (x[0] or x[1]>.02)) or x[0]>oe or x[1]>od+.025)
 loss=[0.0]*3
 def accept(v):
  nonlocal best,keys,loss
  can=q+np.rint(seam_mean(M,v-q)/.000025).astype('f')*np.float32(.000025);ck=counts(M,sc,can)
  for k in range(3):
   if not needs(k,entry['interpolated'][k]):continue
   mask=r==k+1;old=keys[k];new=ck[k];peak=float(norm(can[mask]-q[mask]).max())
   if primary[k] and not anchor[k] and peak>.022 and old[0]<=entry["previous"][k][0] and old[1]<=entry["previous"][k][1]+.05:continue
   ok=not needs(k,new);prevok=not needs(k,old)
   if (ok and (not prevok or peak<loss[k])) or (not ok and not prevok and new[1]<=old[1]+.025 and new[0]<=old[0] and (new[0]<old[0] or new[1]<old[1]-.025)):
    best[mask]=can[mask];keys[k]=new;loss[k]=peak
 if t!=0 and correct and any(needs(k,keys[k]) for k in range(3)):
  # The chord of the two actual corrected endpoints gives a smooth motion prior. Changes
  # are applied only to regions that would otherwise get worse or miss a focus check.
  chord=(1-t)*Q[a]+t*Q[b]
  # Search small moves first. A large admissible chord must not prevent a much
  # smaller admissible surface-normal update from being considered.
  import transport
  for radius,n in [(.006,4),(.018,8),(.032,14)]:
   v=transport.project(M,sc,p0,q,n=n,radius=radius);accept(v)
   if any(primary):accept(transport.project(M,sc,p0,q,n=n,radius=radius,strict=True))
  for blend in [.12,.30,.55,.80,1.]:accept(q+(chord-q)*blend)
  for scale in [.94,.82,.58,.32,0.0]:accept(p0+(q-p0)*scale)
  if any(primary[k] and (needs(k,keys[k]) or loss[k]>.022) for k in range(3)):
   seed=M.solve(skin,tri,best,threads=1,passes=12,margin=.0025)
   v,_=minimize(M,sc,best,seed,margin=.0013);accept(v)
  best=q+np.rint(seam_mean(M,best-q)/.000025).astype('f')*np.float32(.000025)
 entry['conditioned']=counts(M,sc,best) if correct else keys;entry['peakAdditionalMm']=round(float(norm(best-q).max())*1000,2)
 return i,entry,best-q
def main():
 p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('candidate');p.add_argument('out',type=Path);p.add_argument('--correct',action='store_true');p.add_argument('--workers',type=int,default=6);args=p.parse_args()
 source=args.work/('subframes-full' if (args.work/'subframes-full/cloth.f32').exists() else 'subframes');fs=json.loads((source/'frames.json').read_text());rows=[None]*len(fs);deltas={}
 with concurrent.futures.ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.work,args.candidate,args.correct)) as ex:
  for i,row,delta in ex.map(run,range(len(fs)),chunksize=1):
   rows[i]=row
   if int(fs[i])!=fs[i]:deltas[fs[i]]=delta
 args.out.with_suffix('.json').write_text(json.dumps(rows,indent=2));kk=[f for f in sorted(deltas) if any(np.any(v) for j,v in deltas.items() if int(j)==int(f))]
 if args.correct and kk:np.savez_compressed(args.out.with_suffix('.npz'),frames=np.array(kk),offsets=np.stack([deltas[f] for f in kk]))
 print('poses',len(rows),'knots',len(kk),'focus rows',json.dumps([x for x in rows if any(abs(x['frame']-v)<.12 for v in [348,359])]))
if __name__=='__main__':main()
