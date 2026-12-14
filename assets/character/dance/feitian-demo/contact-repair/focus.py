"""Make a bounded animation edit, keep nonparticipating frames byte-identical, and select a
temporally continuous path through candidate residuals checked against the same posed skin.

After run.py and minify.py --stage 1, run focus.py WORK SKIN --skin-transport. The optional
--local pass reuses those baked skin-poses and constrains only the requested regions at the
two key poses. All variants write separately named caches. Distances are world metres,
reported depths are millimetres, region order is band, left sleeve, right sleeve. In the
skin and local reports the five per-region columns are full-resolution crossing edges,
maximum inward depth, vertices deeper than 2 mm, fixed-probe maximum depth and fixed
probes deeper than 2 mm. The changed-time window is inclusive. Poses outside it retain
the original NeDO plus pre-existing contact finish exactly.
"""
from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np,json,sys,argparse,concurrent.futures
from scipy import ndimage
import minify
from minify import counts,norm,Collider,quantize
LO,HI=336,373
KEY=[348,359]
def ease(u):
    t=np.clip(u,0,1);return t*t*(3-2*t)
def ramp(f):
    return ease((f-LO)/(KEY[0]-LO))*ease((HI-f)/(HI-KEY[1]))
def pose(f):
    M,raw,sp,out,meta,sets,tri,cut,poses,ids,thr,_=minify.state
    bb=np.split(poses[ids[f]],cut);jm=bb[0].reshape(meta['joints'],4,4);wo=bb[1].reshape(-1,4,4)
    v=np.ascontiguousarray(np.concatenate([(sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,jm[js[:,k]]) for k in range(4))@wo[z])[:,:3] for z,(h,w,js,_) in enumerate(sets)]))
    return Collider(v,tri,thr)
def basis(M,src,sp,f):
    # Transport each garment region with its own best-fit rigid motion. Identical UV
    # duplicates have the same region and receive the same residual transformation.
    t=ease((f-KEY[0])/(KEY[1]-KEY[0]));anchors=getattr(M,"anchors",None);at=lambda i:sp[i] if anchors is None else anchors[i];k0=at(KEY[0])-src[KEY[0]];k1=at(KEY[1])-src[KEY[1]]
    cur=src[f];fixed=(1-t)*k0+t*k1;trans=np.zeros_like(cur)
    for k in (0,1,2,3):
        ix=np.where(M.region==k)[0];tar=cur[ix];tar=tar-tar.mean(0)
        for key,kw in zip(KEY,[1-t,t]):
            if not kw:continue
            ref=src[key,ix];ref=ref-ref.mean(0);u,s,v=np.linalg.svd(ref.T@tar)
            sign=np.linalg.det(u@v);u[:,-1]*=sign
            trans[ix]+=kw*((at(key)[ix]-src[key,ix])@(u@v))
    nearby=np.arange(f-3,f+4);weights=np.asarray([.055,.125,.20,.24,.20,.125,.055],'f')
    sub=sp[nearby]-src[nearby];mag=np.linalg.norm(sub,axis=2);sub*=np.minimum(1,.15/np.maximum(mag,.00001))[:,:,None]
    smooth=np.einsum('i,ijk->jk',weights,sub)
    # Four possible shape paths share the verified target at each key. Far from each
    # target, an averaged per-pose correction can improve nearby collisions.
    near=min(abs(f-KEY[0]),abs(f-KEY[1]));mix=ease(near/4)
    return [np.zeros_like(cur),trans,trans*(1-.8*mix)+smooth*(.8*mix),fixed,trans*(1-.42*mix)+smooth*(.42*mix)]
SCALES=[.18,.36,.54,.72,.88,1.]
def generate(M,src,sp,f):
    b=basis(M,src,sp,f);gain=ramp(f)
    return [np.zeros_like(src[f])]+[(d*gain*s).astype('f')for d in b[1:] for s in SCALES]
def guard_regions(M,sc,src,delta,base):
    # Preserve beneficial parts of a correction if only a small, different patch hits
    # the skin. Fade to the previously rendered trajectory at the regressing vertices
    # instead of turning a whole sleeve off for one frame.
    reg=M.region;bp,bd,_,be,_=base;oldDepth=np.zeros(len(src),"f");oldDepth[bp]=bd
    priorEdges=set((int(a)<<32)|int(b) for a,b in be)
    alpha=np.ones(len(src),"f")
    for it in range(4):
        cur=quantize(src+delta*alpha[:,None],src);vi,vd,_,ed,_=M._classify(sc,cur)
        grew=vi[vd>np.maximum(oldDepth[vi]+.00003,.00003)]
        new=np.asarray([ii for ii,(a,b) in enumerate(ed)if ((int(a)<<32)|int(b)) not in priorEdges],dtype=int)
        if not len(grew) and not len(new):break
        touched=np.unique(np.r_[grew,ed[new].ravel()]);cut=np.zeros(len(src),"f");cut[touched]=1
        for k in range(4):cut=np.maximum(cut,.92*(M.A@cut))
        from minify import seam_max
        alpha=np.minimum(alpha,1-seam_max(M,cut))
    return delta*alpha[:,None]

def fixed_counts(M,sc,p):
    bad,dep,_,ee,_=M._classify(sc,p);d=np.zeros(len(p),"f");d[bad]=dep;ans=[]
    for k in (1,2,3):
        v=d[M.region==k]*1000;sub=d[M.sample_ids[k-1]]*1000
        ans.append([int((M.region[ee[:,0]]==k).sum()),round(float(v.max(initial=0)),4),int((v>2).sum()),round(float(sub.max(initial=0)),4),int((sub>2).sum())])
    return ans
def probe(f):
    M,raw,sp,*_=minify.state;sc=pose(f);candidates=generate(M,raw,sp,f)
    report= fixed_counts if hasattr(M,'bodyroot') else counts
    stats=[report(M,sc,quantize(raw[f]+delta,raw[f]))for delta in candidates]
    if getattr(M,'guard',None):
        base=M._classify(sc,raw[f]);seed=sp[f]
        field=candidates[6];safe,_=minify.minimize(M,sc,raw[f]+field,seed)
        # The checked outer seed provides alternative sides of contacting skin. Relaxed
        # anchors override the seed at the literal keyframes.
        if f in KEY:safe=raw[f]+field
        safe=quantize(raw[f]+minify.seam_mean(M,safe-raw[f]),raw[f]);d=safe-raw[f]
        extra=[d]
        for v in [.20,.42,.62,.82,1.]:
            mix=field*(1-v)+d*v;extra.append(guard_regions(M,sc,raw[f],mix,base))
        for v in [.20,.45,.72,.90]:
            extra.append(guard_regions(M,sc,raw[f],d*v,base))
        extra.append(guard_regions(M,sc,raw[f],field,base))
        np.save(M.guard/f'candidates-{f}.npy',np.asarray(extra))
        stats.extend(counts(M,sc,quantize(raw[f]+delta,raw[f])) for delta in extra)
    if hasattr(M,'bodyroot') and not hasattr(M,'localroot'):
        import transport
        base=M._classify(sc,raw[f]);a,b=KEY
        v=[transport.warp(M,k,raw[k],M.anchors[k],f,raw[f])for k in KEY]
        t=ease((f-a)/(b-a));g=ramp(f)
        near=v[0] if f<(a+b)*.5 else v[1]
        paths=[near*g,(v[0]*(1-t)+v[1]*t)*g]
        if f in KEY:paths=[M.anchors[f]-raw[f]]*2
        extra=[]
        for ds in paths:
            for scale in [.2,.4,.6,.8,1.]:
                new=ds*scale;extra.append(new)
            extra.append(guard_regions(M,sc,raw[f],ds,base))
            for scale in [.5,1.]:
                new=ds*scale
                if f not in KEY:new=transport.project(M,sc,raw[f],raw[f]+new,n=6,radius=.018)-raw[f]
                extra.append(new)
        np.save(M.bodyroot/f'candidates-{f}.npy',np.asarray(extra))
        stats.extend(report(M,sc,quantize(raw[f]+delta,raw[f]))for delta in extra)
    if hasattr(M,'localroot'):
        import transport
        # The fitted skin can move rapidly past the band during a spin. Transporting
        # every vertex with a single nearby triangle can cause a large tangential slip;
        # prefer a pose with the target fold, then make small normal-only adjustments.
        key=KEY[0] if f<(KEY[0]+KEY[1])/2 else KEY[1]
        fixed=M.anchors[key]-raw[key];g=ramp(f);b=M._classify(sc,raw[f]);extra=[]
        for gain in [g*.25,g*.55,g*.78,g,1.]:
            target=raw[f]+fixed*gain
            new=transport.project(M,sc,raw[f],target,n=18,radius=.035)-raw[f] if f!=key else fixed*gain
            extra.append(new)
        # Each region may use its own key even if the other region is already rolling
        # into the following pose. It avoids an unnecessary discontinuity at the midpoint.
        aa=M.anchors[KEY[0]]-raw[KEY[0]];bb=M.anchors[KEY[1]]-raw[KEY[1]];ds=bb.copy()
        ds[M.region==1]=aa[M.region==1];ds[M.region==3]=0
        for gain in [g*.4,g*.7,g,1.]:
            new=transport.project(M,sc,raw[f],raw[f]+ds*gain,n=14,radius=.035)-raw[f]
            extra.append(new)
        # Include separately saved, reproducible warped contact states for this clip.
        bank=np.load(M.bodyroot/f'candidates-{f}.npy')
        extra=list(bank)+extra
        np.save(M.localroot/f'candidates-{f}.npy',np.asarray(extra))
        stats.extend(report(M,sc,quantize(raw[f]+delta,raw[f]))for delta in extra)
    return f,stats
def focus_init(root,skin,total,name,relax,guard,bodymode=False,local=False):
    minify.init(str(root),str(skin),total,1,2,name)
    if relax:minify.state[0].anchors={i:np.load(Path(root)/f"anchor-{i}.npy")for i in KEY}

    if guard:minify.state[0].guard=Path(root)/'guarded-poses'
    if bodymode:
        from scipy.spatial import cKDTree
        M,raw,sp,out,meta,sets,tri,cut,poses,ids,thr,_=minify.state
        M.bodyroot=Path(root)/'skin-poses';M.sample_ids=[]
        captures=[0,348,359];sample=[np.split(poses[ids[f]],cut)[2:]for f in captures]
        for k in (1,2,3):
            ii=np.where(M.region==k)[0];cl=np.concatenate([raw[f,ii] for f in captures],axis=1);q=np.concatenate([p[k-1].reshape(-1,3)for p in sample],axis=1)
            dist,jj=cKDTree(cl).query(q);M.sample_ids.append(ii[jj])
            if dist.max()>.001:raise ValueError('Fixed audit samples do not match this garment input: '+str(dist.max()))
    if local:minify.state[0].localroot=Path(root)/'local-poses'
def solve(root,skin,workers,relax,guard,bodymode,local):
    if local and any(not (root/'skin-poses'/f'candidates-{f}.npy').is_file() for f in range(LO,HI+1)):raise ValueError('Bake --skin-transport in this working directory before --local.')
    meta=json.loads((root/'meta.json').read_text());shape=(meta['frameCount'],meta['N'],3)
    raw=np.memmap(root/'cloth.f32','f','r',shape=shape);sp=np.memmap(root/'compact-spatial.f32','f','r',shape=shape)
    # Input and output are deliberately separate even outside the modified time range.
    name='focus-guard.f32' if guard else ('focus-shape.f32' if relax else 'focus.f32')
    if bodymode:name='focus-skin.f32'
    if local:name='focus-local.f32'
    out=np.memmap(root/name,'f','w+',shape=shape);out[:]=raw;out.flush()
    from solver import RepairTopology
    top=np.load(root/'topology.npz');M=RepairTopology(top['rest'],top['triangles'],top['region']);di={};n=len(SCALES)*4+1
    if relax:
        missing=[i for i in KEY if not (root/f"anchor-{i}.npy").is_file()]
        if missing:
            from shape import regularize
            minify.init(str(root),str(skin),len(raw),1,2,name);regM=minify.state[0];regM.allTri=top["triangles"]
            for i in missing:np.save(root/f"anchor-{i}.npy",regularize(regM,pose(i),raw[i],sp[i]))
        M.anchors={i:np.load(root/f"anchor-{i}.npy")for i in KEY}
    if guard:(root/'guarded-poses').mkdir(exist_ok=True)
    if bodymode:(root/'skin-poses').mkdir(exist_ok=True)
    if local:(root/'local-poses').mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(workers,initializer=focus_init,initargs=(str(root),str(skin),len(raw),name,relax,guard,bodymode,local))as pool:
        for f,v in pool.map(probe,range(LO,HI+1)):di[f]=np.asarray(v)
    # Minimize worst and high-percentile adjacent residual changes, under strict
    # same-frame/same-region constraints for both intersection count and depth.
    st=np.asarray([di[f]for f in range(LO,HI+1)]);D=HI-LO+1
    cache=[np.asarray(generate(M,raw,sp,f))for f in range(LO,HI+1)]
    if guard:
        cache=[np.concatenate([c,np.load(root/'guarded-poses'/f'candidates-{LO+j}.npy')])for j,c in enumerate(cache)];n=cache[0].shape[0]
    if bodymode:
        cache=[np.concatenate([c,np.load(root/('local-poses' if local else 'skin-poses')/f'candidates-{LO+j}.npy')])for j,c in enumerate(cache)];n=cache[0].shape[0]
    # Dynamic programming uses vertices with the highest motion throughout the edit;
    # retain low-amplitude supports via a deterministic uniform sub-sample.
    paths=[];rows=[]
    for k in (1,2,3):
        ids=np.where(M.region==k)[0];am=np.zeros(len(ids),'f')
        for c in cache:am=np.maximum(am,np.linalg.norm(c[-1,ids],axis=-1))
        take=np.unique(np.r_[np.where(am>.0002)[0][::3],np.argsort(am)[-120:],np.arange(0,len(ids),14)]);ids=ids[take]
        dp=np.zeros((D,n))+1e20;par=np.zeros((D,n),'i');dp[0,0]=0
        for j in range(1,D):
            base=st[j,0,k-1];cur=st[j,:,k-1];admiss=(cur[:,0]<=base[0])&(cur[:,1]<=base[1]+.02)
            if bodymode:admiss&=(cur[:,2]<=base[2])&(cur[:,3]<=base[3]+.02)&(cur[:,4]<=base[4])
            if (j+LO in KEY and not local) or (local and (j+LO,k) in [(348,1),(359,2)]):admiss&=(cur[:,0]==0)&(cur[:,1]<.02)
            if j==D-1:admiss[1:]=False
            for v in np.flatnonzero(admiss):
                prev=cache[j-1][:,ids];x=cache[j][v,ids][None]-prev;l=np.linalg.norm(x,axis=2)*1000
                # Motion is measured on the extra correction, not the dancer's underlying pose.
                vel=l.max(axis=1);vr=np.sqrt((l*l).mean(axis=1))
                trans=.035*vel**2+.15*vr**2+.65*np.maximum(vel-23,0)**2
                state_cost=2*(cur[v,0]/max(1,base[0]))+1.5*(cur[v,1]/max(.2,base[1]))
                cost=dp[j-1]+trans+state_cost
                par[j,v]=int(cost.argmin());dp[j,v]=cost[par[j,v]]
        path=np.zeros(D,'i');path[-1]=int(dp[-1].argmin())
        if dp[-1,path[-1]]>=1e19:raise RuntimeError(f'No feasible temporal route for region {k}')
        for j in range(D-1,0,-1):path[j-1]=par[j,path[j]]
        paths.append(path)
    # Assign the feather ring to its closest selected rest vertex in the same mesh.
    from scipy.spatial import cKDTree
    rest=top['rest'];r=M.region.copy();meta=json.loads((root/'meta.json').read_text());off=0
    for node in meta['nodes']:
        ids=np.arange(off,off+len(node['vertices']));off+=len(ids);active=ids[r[ids]!=0];ring=ids[r[ids]==0]
        if len(active) and len(ring):dist,ix=cKDTree(rest[active]).query(rest[ring]);r[ring]=r[active[ix]]
    for j,f in enumerate(range(LO,HI+1)):
        v=np.zeros_like(raw[f]);row=[]
        for k in (1,2,3):
            ix=r==k;chosen=paths[k-1][j];v[ix]=cache[j][chosen,ix]
            row.append({'choice':int(chosen),'before':st[j,0,k-1].tolist(),'after':st[j,chosen,k-1].tolist()})
        out[f]=quantize(raw[f]+v,raw[f]);rows.append(row)
    out.flush();report={'range':[LO,HI],'keyFrames':KEY,'beforeAfterPerRegion':rows}
    (root/(Path(name).stem+'-stats.json')).write_text(json.dumps(report,separators=(',',':')))
    print('FOCUS DONE',LO,HI,[(f,rows[f-LO])for f in KEY],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('skin',type=Path);p.add_argument('--workers',type=int,default=6);p.add_argument('--relax',action='store_true');p.add_argument('--guard',action='store_true');p.add_argument('--skin-transport',action='store_true');p.add_argument('--local',action='store_true');a=p.parse_args();solve(a.root,a.skin,a.workers,a.relax or a.guard or a.skin_transport or a.local,a.guard and not(a.skin_transport or a.local),a.skin_transport or a.local,a.local)





