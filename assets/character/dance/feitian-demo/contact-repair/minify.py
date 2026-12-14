"""Reduce the repair displacement, smooth through time, and independently certify decoded frames.

py -3.12 minify.py repair-input-directory posed-skin-directory --workers 6 --threads 1
Outputs compact.f32, separate from the first-pass result.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from pathlib import Path
import json,sys,time, argparse,concurrent.futures,multiprocessing
from solver import Collider, norm
def minimize(M,sc,p0,Q,margin=.0015):
  """Retreat each corrected vertex toward its physical trajectory only while the path is clear.
  Edges are certified again: opposite safe endpoints alone do not imply a safe segment."""
  D=Q-p0;sz=norm(D);alpha=np.zeros(len(sz),'f');mv=np.where(sz>.00007)[0]
  if not len(mv):return Q.copy(),{}
  bad,_,_,ce,_=M._classify(sc,p0)
  if not len(bad) and not len(ce):return p0.copy(),{}
  initial_inside=np.zeros(len(p0),bool);initial_inside[bad]=True
  ray=-D[mv]/sz[mv,None];th=sc.rays(Q[mv],ray);hit=(th<sz[mv]+margin)&(th>.00001)&initial_inside[mv]
  alpha[mv[hit]]=np.clip(1-(th[hit]-margin)/sz[mv[hit]],0,1)
  # Edges intersecting body despite their two endpoints being outside: constrain the end
  # scales with a simultaneous binary search along their already verified escape path.
  A=M.A;test=M.test;fin=Q.copy();evaluations=[]
  # Input Q can contain residual collisions when outer solver iteration budget is exhausted.
  b,g,_,e,_=M._classify(sc,Q);bestkey=(len(e)+len(b),float(g.max(initial=0)));lowkey=bestkey;energy=float((D*D).sum())
  last=Q.copy();best=Q.copy()
  for i in range(18):
    # Neighbouring vertices carry a narrow spatial feather - reduce strain.
    for _ in range(4):alpha=np.maximum(alpha,.94*(A@alpha));
    alpha=seam_max(M,alpha) 
    cur=p0+alpha[:,None]*D
    b,g,_,e,_=M._classify(sc,cur); key=(len(e)+len(b),float(g.max(initial=0))); en=float(np.sum((cur-p0)**2));evaluations.append((len(b),len(e)))
    if key<bestkey or (key==bestkey and en<energy):bestkey=key;best=cur.copy();energy=en
    if not len(b) and not len(e):break
    if len(b):
        # Return vertices still inside the skin directly to their verified side.
        alpha[b]=np.minimum(1,np.maximum(alpha[b]+.15,alpha[b]*1.3))
    if len(e):
        a,b=e[:,0],e[:,1];lo=np.zeros(len(e),'f');hi=np.ones(len(e),'f')
        # If the interpolated segment intersects at its midpoint, force its endpoint
        # scales up together. Returning the first clear edge from the verified side
        # handles nonconvex and touching anatomical regions.
        for k in range(5):
            t=(lo+hi)/2
            oa=p0[a]+D[a]*(alpha[a]+(1-alpha[a])*t)[:,None];ob=p0[b]+D[b]*(alpha[b]+(1-alpha[b])*t)[:,None]
            eu=ob-oa;el=norm(eu);d=eu/np.maximum(el[:,None],1e-9);th=sc.rays(oa,d);cross=(el>.00024)&(th>.00008)&(th<el-.00008)
            lo=np.where(cross,t,lo);hi=np.where(cross,hi,t)
        scale=np.minimum(1,hi+.06)
        for ix in [a,b]:np.maximum.at(alpha,ix,alpha[ix]+(1-alpha[ix])*scale)
  return best,{'evaluations':evaluations,'rmsRatio':float(np.sqrt(energy/(D*D).sum())),'newMaxM':float(norm(best-p0).max()),'keptRatio':float(np.mean(norm(best-p0)>.001)/max(np.mean(sz>.001),1e-6))}

def counts(M,sc,p):
    bad,dep,_,ee,_=M._classify(sc,p);reg=M.region
    return [(int(np.sum(reg[ee[:,0]]==k)),round(float(dep[reg[bad]==k].max(initial=0))*1000,3)) for k in (1,2,3)]

def seam_mean(M,a):
    if not len(M.seam_i):return a
    a=a.copy(); sums=np.column_stack([np.bincount(M.seam_g,weights=a[M.seam_i,k],minlength=len(M.seam_count)) for k in range(a.shape[1])])
    a[M.seam_i]=(sums/M.seam_count[:,None])[M.seam_g];return a
def seam_max(M,a):
    if not len(M.seam_i):return a
    val=np.zeros(len(M.seam_count),'f');np.maximum.at(val,M.seam_g,a[M.seam_i]);a[M.seam_i]=val[M.seam_g];return a
def cover(M,sc,start,p0,body,stepmargin=.0025):
    """Monotone unilateral fallback. Its target is a feasible set, not an animation pose.
    Relaxation below restores the unaffected drape. Fixed directions prevent alternating
    pushes between touching arms, thighs and torso, even in a thin or closed gap.
    """
    p=start.copy();r=M.region;directions=np.zeros((4,3),'f')
    ns=74;z=1-(np.arange(ns)+.5)*2/ns;ta=np.arange(ns)*2.399963
    candidates=np.asarray(np.stack([np.sqrt(1-z*z)*np.cos(ta),z,np.sqrt(1-z*z)*np.sin(ta)],axis=1),'f')
    crit=[];L=3.5
    for it in range(22):
        bad,dep,nn,es,tt=M._classify(sc,p)
        crit.append(len(bad)+len(es))
        if not len(bad) and not len(es):break
        hitpos=p[es[:,0]]+(p[es[:,1]]-p[es[:,0]])*tt[:,None]
        for k in (1,2,3):
            e=es[r[es[:,0]]==k];b=bad[r[bad]==k];h=hitpos[r[es[:,0]]==k]
            if not len(e) and not len(b):continue
            u=np.unique(np.r_[e.ravel(),b]);pts=np.concatenate([p[u],h,(p[e[:,0]]+p[e[:,1]])*.5])
            if not directions[k].any():
                chk=pts[np.linspace(0,len(pts)-1,min(160,len(pts)),dtype=int)]
                # Use a local morphology-friendly direction. Penalize both peak and average
                # displacement, measuring the exit behind all overlapping skin layers.
                starts=chk[None,:,:]+candidates[:,None,:]*L
                ray=np.broadcast_to(-candidates[:,None,:],starts.shape)
                dist=np.clip(L-sc.rays(starts.reshape(-1,3),ray.reshape(-1,3)).reshape(ns,-1)+stepmargin,0,L)
                score=.50*np.max(dist,axis=1)+.50*np.mean(dist,axis=1)
                directions[k]=candidates[int(score.argmin())]
            dr=directions[k];base=pts@dr;hit=sc.rays(pts+dr*L,np.broadcast_to(-dr,pts.shape))
            heights=base+np.clip(L-hit+stepmargin,0,L)
            # Each touched edge must have both endpoints above the outer height at its
            # first crossing and midpoint. Subsequent sweeps handle silhouette boundaries.
            desired=p@dr
            np.maximum.at(desired,u,heights[:len(u)])
            if len(e):
                hh=np.maximum(heights[len(u):len(u)+len(e)],heights[len(u)+len(e):])+.0007
                for ix in [e[:,0],e[:,1]]:np.maximum.at(desired,ix,hh)
            lift=np.zeros(len(p),'f');lift[u]=np.maximum(desired[u]-p[u]@dr,.0018)
            if it>=5:
                # Wide folds can have a travelling intersection front. Lift the whole
                # region to a conservative separating plane to obtain a provably exterior
                # seed, then withdraw each vertex/edge toward its original location.
                thick=float((body@dr).max())+stepmargin
                ids=np.flatnonzero(r==k);lift[ids]=np.maximum(lift[ids],thick-p[ids]@dr)
            lift=seam_max(M,lift);p+=lift[:,None]*dr
    return p,crit

def quantize(p,src,unit=.000025):
    return src+np.rint((p.astype(np.float64)-src)/unit).astype(np.float32)*np.float32(unit)
def init(root,skin,total,thr,stage,outname):
    global state
    from solver import RepairTopology
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    from measure import load
    d=Path(root);top=np.load(d/'topology.npz');M=RepairTopology(top['rest'],top['triangles'],top['region'])
    desc=json.loads((d/'meta.json').read_text());mesh=np.repeat(np.arange(len(desc['nodes'])),[len(row['vertices']) for row in desc['nodes']])
    keys=np.column_stack([np.round(top['rest']*1e5).astype('i'),mesh]);_,gi,c=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
    valid=c[gi]>1;M.seam_i=np.flatnonzero(valid);gr,M.seam_g=np.unique(gi[valid],return_inverse=True);M.seam_count=c[gr]
    shape=(total,M.nv,3);arr=lambda n,mode:np.memmap(d/n,'<f4',mode=mode,shape=shape)
    raw,first,target=arr('cloth.f32','r'),arr('repaired.f32' if stage==1 else 'compact-spatial.f32','r'),arr(outname,'r+')
    meta,frames,sets,tri,sizes,poses=load(Path(skin));state=(M,raw,first,target,meta,sets,tri,np.cumsum(sizes)[:-1],poses,{f:i for i,f in enumerate(frames)},thr,stage)
def frame_job(f):
    M,raw,first,out,meta,sets,tri,cut,poses,ids,thr,stage=state
    bb=np.split(poses[ids[f]],cut);jm=bb[0].reshape(meta['joints'],4,4);wo=bb[1].reshape(-1,4,4)
    body=np.ascontiguousarray(np.concatenate([(sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,jm[js[:,k]]) for k in range(4))@wo[z])[:,:3] for z,(h,w,js,_) in enumerate(sets)]))
    sc=Collider(body,tri,thr);p0=raw[f];seed=np.array(first[f]);r=M.region
    if stage==1:
        seed=p0+seam_mean(M,seed-p0)
        # If a larger displacement did not solve its region, start that region from the
        # better pose instead. Other already feasible regions keep their own seed.
        c1=counts(M,sc,seed);c0=counts(M,sc,p0)
        for k in (1,2,3):
            if c1[k-1][0]>c0[k-1][0] or c1[k-1][1]>c0[k-1][1]+.01:seed[r==k]=p0[r==k]
        seed=p0+seam_mean(M,seed-p0);safe,trace=cover(M,sc,seed,p0,body)
        q,info=minimize(M,sc,p0,safe)
    else:
        # Smooth the *residual in world metres*, not the dancer's pose. Then retract the
        # smoothed target towards the certified same-frame seed only at conflicts.
        neighbors=np.clip(np.arange(f-3,f+4),0,len(raw)-1)
        weights=np.array([.0366,.1113,.2167,.2708,.2167,.1113,.0366],'f')
        smooth=p0+np.einsum('i,ijk->jk',weights,first[neighbors]-raw[neighbors])
        q,info=minimize(M,sc,smooth,seed)
    # Certify the *same quantized positions* that the browser will get. Last-bit edge hits
    # can arise near 0.1-mm endpoint tolerances. Stabilise only those patches if necessary.
    q=quantize(p0+seam_mean(M,q-p0),p0);checks=counts(M,sc,q)
    if any(e or mm>.02 for e,mm in checks):
        qsafe,trace=cover(M,sc,q,p0,body,stepmargin=.0045)
        cand,_=minimize(M,sc,q,qsafe,margin=.002);cand=quantize(p0+seam_mean(M,cand-p0),p0);c=counts(M,sc,cand)
        for k in (1,2,3):
            if c[k-1]<=checks[k-1]:q[r==k]=cand[r==k]
        checks=counts(M,sc,q)
    out[f]=q;delta=norm(q-p0)
    return f,{'afterEdges':[v[0] for v in checks],'afterMm':[v[1] for v in checks],'peakMm':round(float(delta.max()*1e3),2),'rmsMm':round(float(np.sqrt(np.mean(delta**2))*1e3),3)}
def main():
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('skin',type=Path);a.add_argument('--workers',type=int,default=6);a.add_argument('--threads',type=int,default=1);a.add_argument('--stage',type=int,default=1);a.add_argument('--frames',default='');x=a.parse_args()
    d=x.root;meta=json.loads((d/'meta.json').read_text());T=meta['frameCount'];N=meta['N'];name='compact-spatial.f32' if x.stage==1 else 'compact.f32'
    if not (d/name).exists():np.memmap(d/name,dtype='<f4',mode='w+',shape=(T,N,3)).flush()
    stats={};sel=[int(s) for s in x.frames.split(',') if s] if x.frames else list(range(T))
    started=time.perf_counter();prog=d/('compact-stats-'+str(x.stage)+('.pilot' if x.frames else '')+'.json')
    with concurrent.futures.ProcessPoolExecutor(x.workers,initializer=init,initargs=(str(d),str(x.skin),T,x.threads,x.stage,name)) as pool:
        fut={pool.submit(frame_job,f):f for f in sel}
        for ff in concurrent.futures.as_completed(fut):
            f,r=ff.result();stats[f]=r
            if len(stats)%15==0 or len(stats)==len(sel):
                tmp=prog.with_suffix('.tmp');tmp.write_text(json.dumps(stats,separators=(',',':')),encoding='utf8');tmp.replace(prog)
                print(len(stats),'/',len(sel),round(time.perf_counter()-started,1),'remaining contacts',sum(sum(v['afterEdges']) for v in stats.values()),flush=True)
if __name__=='__main__':main()
