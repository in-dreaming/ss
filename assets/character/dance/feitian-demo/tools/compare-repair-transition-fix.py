"""Keep all three tagged regions immutable. Eliminate NEW contacts on the unlabelled feather ring."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import argparse,collections,json,shutil
from pathlib import Path
import numpy as np,open3d as o3
from measure import load
def run(w,cap,skin,candidate,out,bounded=False):
    m=json.loads((cap/'meta.json').read_text());asset=json.loads((w/'meta.json').read_text());top=np.load(w/'topology.npz');E=np.asarray(m['pairs']).reshape(-1,2)
    F=m['frames'];C=m['count'];T=np.asarray(m['transition']);region=top['region'];rest=top['rest'];ft,frames,sets,tri,sizes,sk=load(skin);N=asset['N']
    poses=np.fromfile(cap/'finished.bin','<f4').reshape(len(F),C,3);old=np.memmap(w/'cloth.f32','<f4','r',shape=(745,N,3));new=np.memmap(candidate,'<f4','r',shape=old.shape)
    shutil.copyfile(candidate,out);dst=np.memmap(out,'<f4','r+',shape=old.shape);unit=np.float32(.000025);rows=[]
    ix={};seam={};off=0;groups=collections.defaultdict(list)
    for n in asset['nodes']:
        for vi in n['vertices']:
            ix[n['name'],vi]=off
            g=(n['name'],*np.rint(rest[off]*1e5).astype(int));groups[g].append(off);seam[off]=g;off+=1
    K=np.array([ix.get((n['name'],i),-1) for n in m['parts'] for i in n['ids']]);assert len(K)==C
    inside=K>=0
    nodeOf={g:i for i,g in enumerate(groups)}
    localgroup=np.array([nodeOf[seam[k]] if k>=0 else -1 for k in K]);cg=np.array([nodeOf[seam[k]] for k in range(N)]);fixedgroups=set(cg[region!=0]);inring=set(cg[region==0])-fixedgroups
    # Group adjacency is also used to feather a candidate change over one surrounding ring.
    nb=collections.defaultdict(set)
    for a,b in E:
        u,v=localgroup[a],localgroup[b]
        if u!=v:nb[u].add(v);nb[v].add(u)
    ten=o3.core.Tensor;u32=np.asarray(tri,np.uint32)
    for j,f in enumerate(F):
        if np.array_equal(new[f],old[f]):continue
        base=poses[j];delta=np.rint((new[f]-old[f])/unit).astype(np.int32);q0=delta.copy()
        # Playback's garment source and the captured baseline must agree.
        if np.max(np.abs(base[inside]-old[f,K[inside]]))>1e-5:raise RuntimeError('Wrong render vertex order at '+str(f))
        blocks=np.split(sk[f],np.cumsum(sizes)[:-1]);J=blocks[0].reshape(ft['joints'],4,4);W=blocks[1].reshape(-1,4,4);V=[]
        for mi,(h,wgt,inds,_) in enumerate(sets):
            v=np.zeros((len(h),4),np.float32)
            for k in range(4):v+=wgt[:,k,None]*np.einsum('ij,ijk->ik',h,J[inds[:,k]])
            V.append((v@W[mi])[:,:3])
        s=o3.t.geometry.RaycastingScene(nthreads=1);s.add_triangles(ten(np.ascontiguousarray(np.concatenate(V))),ten(u32))
        def sample(q):
            p=base.copy();p[inside]+=q[K[inside]].astype('f')*unit
            a=p[E[:,0]];d=p[E[:,1]]-a;le=np.linalg.norm(d,axis=1);r=s.cast_rays(ten(np.ascontiguousarray(np.c_[a,d/np.maximum(le[:,None],1e-8)])),nthreads=1);hits=r['t_hit'].numpy();hits=(le>.00025)&(hits>.0001)&(hits<le-.0001)
            h=s.compute_closest_points(ten(p[T]),nthreads=1);d=p[T]-h['points'].numpy();nr=np.linalg.norm(d,axis=1);insidePts=(np.einsum('ij,ij->i',d,h['primitive_normals'].numpy())<0)&(nr>.00001);dd=np.zeros(len(T))
            if insidePts.any():dd[insidePts]=1000*nr[insidePts]*(s.compute_occupancy(ten(p[T][insidePts]),nthreads=1,nsamples=3).numpy()>.5)
            return hits,dd
        oldhit,olddepth=sample(np.zeros_like(delta));h0,d0=sample(q0)
        def score(h,d):
            return int((h&~oldhit).sum())+max(0,int((d>2).sum()-(olddepth>2).sum()))+int((d-olddepth>1.).sum())
        best=score(h0,d0);before=best;step='original'
        # Search local attenuation on implicated UV groups only, then optional deformations of
        # the full ring. Persistent faults can be resolved one local group per pass.
        for iteration in range(0 if bounded else 3):
            if not best:break
            h,dp=sample(delta);newEdges=np.flatnonzero(h&~oldhit);bad=set(localgroup[E[newEdges].ravel()]);bad.update(localgroup[T[(dp>2)&(dp>olddepth+.02)]]);bad&=inring
            if not bad:break
            rings=[bad,bad|set().union(*(nb[k] for k in bad)),inring];setsToTest=rings+[{g} for g in bad]
            cur=delta;bestQ=None;chosen=step;lowestCost=1e99;previousBest=best
            for gi,gg in enumerate(setsToTest):
                ids=np.flatnonzero(np.isin(cg,list(gg&inring))&(region==0))
                if not len(ids):continue
                for fac in [.75,.50,.25,0.,1.25,-.25]:
                    q=cur.copy();q[ids]=np.rint(q[ids]*fac).astype('i');rr,rd=sample(q);sc=score(rr,rd);cost=np.sum(((q-q0)*unit)**2)
                    if sc<best or (bestQ is not None and sc==best and cost<lowestCost):best,bestQ,lowestCost,chosen=sc,q,cost,f'scale {fac} set {gi}'
                if best==0 and gi==0:break
            if bestQ is None or best>=previousBest:break
            delta=bestQ;step=chosen
        # For the few remaining groups test small 3D offsets. Only incident edges and
        # affected vertices are queried, in vectorised batches. No motion of labelled
        # vertices, no one-frame "fix" larger than 4mm compared with the initial patch.
        directions=np.array([(x,y,z) for x in [-1,0,1] for y in [-1,0,1] for z in [-1,0,1] if x or y or z],dtype='f')
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        shifts=np.unique(np.rint((directions[None,:,:]*np.array([.00015,.0003,.0006,.0012,.002,.003,.004])[:,None,None]).reshape(-1,3)/unit).astype('i'),axis=0)
        for _ in range(7):
            if not best:break
            h,dp=sample(delta);extra=np.flatnonzero(h&~oldhit)
            bad=set(localgroup[E[extra].ravel()]);bad.update(localgroup[T[(dp>2)&(dp>olddepth+.001)]]);bad&=inring
            if not bad:break
            P=base.copy();P[inside]+=delta[K[inside]].astype('f')*unit
            win=None;nowScore=best;winCost=1e99
            for gr in [{g} for g in sorted(bad)]+([bad] if len(bad)>1 else []):
                gm=np.isin(localgroup,list(gr));ids=np.flatnonzero(np.isin(cg,list(gr))&(region==0));ei=np.flatnonzero(gm[E].any(axis=1));ti=np.flatnonzero(gm[T]);U=E[ei];Q=T[ti]
                if not len(ei) or not len(ti):continue
                # Reject excursions beyond 4 mm from the starting shape in this search.
                shift=shifts[(np.linalg.norm(((delta-q0)[ids][None,:,:]+shifts[:,None,:])*unit,axis=2).max(axis=1)<=.00405)]
                if not len(shift):continue
                A=P[U[:,0]][None,:,:]+shift[:,None,:]*unit*gm[U[:,0]][None,:,None];B=P[U[:,1]][None,:,:]+shift[:,None,:]*unit*gm[U[:,1]][None,:,None]
                v=B-A;le=np.linalg.norm(v,axis=2);r=s.cast_rays(ten(np.ascontiguousarray(np.concatenate([A,v/np.maximum(le[:,:,None],1e-8)],axis=2),dtype='f')),nthreads=1)['t_hit'].numpy()
                nh=(le>.00025)&(r>.0001)&(r<le-.0001);pp=np.ascontiguousarray(P[Q][None,:,:]+shift[:,None,:]*unit,dtype='f');cp=s.compute_closest_points(ten(pp),nthreads=1);diff=pp-cp['points'].numpy();nr=np.linalg.norm(diff,axis=2);ins=(np.einsum('ijk,ijk->ij',diff,cp['primitive_normals'].numpy())<0)&(nr>.00001);nd=np.zeros_like(nr)
                if ins.any():nd[ins]=nr[ins]*(s.compute_occupancy(ten(pp[ins]),nthreads=1,nsamples=3).numpy()>.5)*1000
                newedges=(h&~oldhit).sum()-(h[ei]&~oldhit[ei]).sum()+(nh&~oldhit[ei][None,:]).sum(axis=1)
                over=(dp>2).sum()-(olddepth>2).sum()-(dp[ti]>2).sum()+(nd>2).sum(axis=1)
                worse=(dp-olddepth>1).sum()-(dp[ti]-olddepth[ti]>1).sum()+(nd-olddepth[ti][None,:]>1).sum(axis=1)
                scores=newedges+np.maximum(0,over)+worse;pos=np.flatnonzero(scores==scores.min())
                dist=np.sum((((delta-q0)[ids][None,:,:]+shift[pos,None,:])*unit)**2,axis=(1,2));pick=pos[dist.argmin()];cost=dist.min()-np.sum(((delta-q0)[ids]*unit)**2);val=int(scores[pick])
                if val<nowScore or (win is not None and val==nowScore and cost<winCost):win=(ids,shift[pick]);nowScore=val;winCost=cost
            if win is None or nowScore>=best:break
            trial=delta.copy();trial[win[0]]+=win[1];hh,dd=sample(trial);score2=score(hh,dd)
            if score2>=best:break
            delta=trial;best=score2;step='bounded local offset'
        changed=np.where((delta!=q0).any(axis=1))[0]
        if len(changed):
            assert (region[changed]==0).all();dst[f,changed]=old[f,changed]+delta[changed].astype('f')*unit
            # Equal quantized translations for all coincident vertices within each source mesh.
            for k in set(cg[changed]):
                group=delta[cg==k];assert (group==group[0]).all(),('UV seam',f,k)
        hh,dd=sample(delta);rows.append({'f':f,'beforeFaults':before,'afterFaults':score(hh,dd),'changed':len(changed),'maxExtraMm':round(float(np.linalg.norm((delta-q0)*unit,axis=1).max()*1000),3),'mode':step,'newEdges':int((hh&~oldhit).sum()),'moreOver2':max(0,int((dd>2).sum()-(olddepth>2).sum())),'vertexRegressionsOver1mm':int((dd-olddepth>1.).sum())})
    for f in range(len(new)):
        if f not in F and not np.array_equal(old[f],new[f]):raise RuntimeError('Changed frame outside boundary capture '+str(f))
        if not np.array_equal(dst[f,region!=0].view('u4'),new[f,region!=0].view('u4')):raise RuntimeError('Changed a labelled point')
    dst.flush();out.with_suffix('.seam-stats.json').write_text(json.dumps({'input':candidate.name,'output':out.name,'regionsByteIdentical':True,'frames':rows},separators=(',',':')))
    print([(r['f'],r['beforeFaults'],r['afterFaults'],r['changed'],r['maxExtraMm']) for r in rows if r['beforeFaults']],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ('workspace','capture','skin','candidate','output'):a.add_argument(k,type=Path)
    a.add_argument('--bounded-only',action='store_true');z=a.parse_args();run(z.workspace,z.capture,z.skin,z.candidate,z.output,z.bounded_only)
