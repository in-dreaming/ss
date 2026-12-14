"""Reduce only fractional correction keys whose live browser comparison regressed.
Usage: guard-halves.py WORK SOLVED.f32 ORIGINAL.npz HALF_CAPTURE CHECK.json OUTPUT.npz
The correction of the affected region is scaled back toward its previous pose. The other
regions and every preexisting knot retain their values, except the affected key itself.
"""
from pathlib import Path
import argparse,json,numpy as np,open3d as o3
T=o3.core.Tensor

def run(w,solved,knots,cap,report,out,unit):
    m=json.loads((w/'meta.json').read_text());n=m['N'];shape=(m['frameCount'],n,3);old=np.memmap(w/'cloth.f32','<f4','r',shape=shape);q=np.memmap(solved,'<f4','r',shape=shape)
    meta=json.loads((cap/'frames.json').read_text());j=json.loads(report.read_text());assert j['sha']==meta['sha']
    inp=np.load(knots);samples={float(t):v.copy() for t,v in zip(inp['frames'],inp['offsets'])}
    topo=np.load(w/'topology.npz');r=topo['region'];tr=topo['triangles'];idx=np.unique(np.sort(np.concatenate((tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]])),axis=1),axis=0);idx=idx[idx[:,0]!=idx[:,1]]
    bodyTri=np.fromfile(cap/'skin-tri.bin','<u4').reshape(-1,3);changes=[];fmt=lambda f:format(f,'.12g')
    def current(t):
        if t in samples:return samples[t].copy()
        l=int(np.floor(t));rr=l+1;ts=[l]+[tt for tt in sorted(samples) if l<tt<rr]+[rr];h=np.searchsorted(ts,t,side='right')-1
        x,y=ts[h],ts[h+1];f=(t-x)/(y-x)
        a=samples.get(x,np.zeros((n,3),'f'));b=samples.get(y,np.zeros((n,3),'f'))
        return ((1-f)*a+f*b).astype('f')
    for fail in j['regressedFrameRegions']:
        f=float(fail['frame']);ii=int(np.floor(f));frac=f-ii
        if not 0<frac<1:raise ValueError('An integer frame cannot be changed by residual knots')
        region=m['regions'].index(fail['region']);sel=np.where(r==region)[0];edges=idx[(r[idx[:,0]]==region)&(r[idx[:,1]]==region)];ea,eb=np.searchsorted(sel,edges).T
        fetch=lambda k:np.fromfile(cap/(k+'-'+fmt(f)+'.bin'),'<f4').reshape(-1,3)
        b=fetch('previous')[sel];v=fetch('candidate')[sel];sk=fetch('skin');sc=o3.t.geometry.RaycastingScene(nthreads=3);sc.add_triangles(T(sk),T(bodyTri))
        qo=np.rint((q[ii,sel]-old[ii,sel])/unit);qn=np.rint((q[ii+1,sel]-old[ii+1,sel])/unit)
        # JavaScript accumulates a Float32Array once per key with double-precision products.
        base=((qo.astype('d')*((1-frac)*unit)).astype('f').astype('d')+qn.astype('d')*(frac*unit)).astype('f')
        ex=current(f);extra=np.rint(ex[sel]/unit).astype('i');full=(base.astype('d')+extra.astype('d')*unit).astype('f')
        if np.max(np.abs((b+full)-v))>.000002:raise ValueError('Reference/captured pose mismatch at '+str(f))
        def count(p):
            cp=sc.compute_closest_points(T(p),nthreads=3);dif=p-cp['points'].numpy();d=np.linalg.norm(dif,axis=1);inside=(np.einsum('ij,ij->i',dif,cp['primitive_normals'].numpy())<0)&(d>.00001)
            if np.any(inside):inside[inside]=sc.compute_occupancy(T(np.ascontiguousarray(p[inside])),nthreads=3,nsamples=3).numpy()>.5
            dep=d*1000*inside;dv=p[eb]-p[ea];L=np.linalg.norm(dv,axis=1);ray=np.ascontiguousarray(np.c_[p[ea],dv/np.maximum(1.e-9,L[:,None])]);th=sc.cast_rays(T(ray),nthreads=3)['t_hit'].numpy()
            return dict(edges=int(np.sum((L>.00025)&(th>.0001)&(th<L-.0001))),maxMm=round(float(dep.max()),3),verticesOver2mm=int(np.sum(dep>2)))
        ref=count(b);prior=count(v)
        def attempt(a):
            integers=np.rint((a*full.astype('d')-base.astype('d'))/unit).astype('i');delta=(base.astype('d')+integers.astype('d')*unit).astype('f')
            c=count(np.ascontiguousarray(b+delta));good=c['edges']<=ref['edges'] and c['maxMm']<=ref['maxMm']+.05 and c['verticesOver2mm']<=ref['verticesOver2mm']
            return good,c,integers
        last=1.;picked=None
        for a in [.999,.997,.995,.99,.98,.96,.92,.85,.7,.5,.25,0.]:
            ok,ans,bits=attempt(a)
            if ok:
                low=a;high=last
                for _ in range(10):
                    mid=(low+high)*.5;ok2,ans2,bits2=attempt(mid)
                    if ok2:low=mid;ans=ans2;bits=bits2
                    else:high=mid
                picked=low,ans,bits;break
            last=a
        if picked is None:raise ValueError(f'No feasible attenuation for {f} {region} at {unit}m quantization')
        alpha,ans,bits=picked
        # Keep other quarterly test samples intact, including when this interval had no prior key.
        for t in [ii+.25,ii+.75]:
            if t!=f and t not in samples:samples[t]=current(t)
        ex[sel]=(bits.astype('d')*unit).astype('f');samples[f]=ex
        changes.append(dict(frame=f,region=m['regions'][region],scale=alpha,previous=ref,originalCorrection=prior,guarded=ans,maxChangeMm=float(np.max(np.linalg.norm((bits-extra)*unit,axis=1))*1000)))
    keys=sorted(samples);np.savez_compressed(out,frames=np.array(keys),offsets=np.stack([samples[t] for t in keys]))
    info={'sourceCacheSha256':meta['sha'],'changes':changes,'method':'The per-region attenuation starts near one, stops at the first tested feasible interval, then refines that interval. Other knot values stay fixed. Only within adjacent interpolation segments can movement change.'}
    out.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf8');print(json.dumps(info))
if __name__=='__main__':
    a=argparse.ArgumentParser();[a.add_argument(n,type=Path) for n in ('work','solved','knots','capture','report','out')];a.add_argument('--unit',type=float,default=.000025);x=a.parse_args()
    run(x.work,x.solved,x.knots,x.capture,x.report,x.out,x.unit)
