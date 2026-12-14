"""Measure deformed render cloth against deformed render skin using Open3D on CPU.
Usage: py -3.12 measure.py <gather directory> <output.json>. Distances are metres internally.
All frame IDs are zero-based. Every position comes from the local replay of the same cache.
"""
import argparse,base64,json,sys,time
from pathlib import Path
import numpy as np
import open3d as o3

def read(s,typ,n):return np.frombuffer(base64.b64decode(s),dtype=typ).reshape(-1,n)
def load(d):
    meta=json.loads((d/'surface.json').read_text());frames=json.loads((d/'frames.json').read_text());sets=[];tri=[];off=0
    for m in meta['meshes']:
        p=read(m['base'],'<f4',3);w=read(m['w'],'<f4',4);j=read(m['j'],'<u2',4);t=read(m['i'],'<u4',3)
        hom=np.pad(p,((0,0),(0,1)),constant_values=1)@np.array(m['bind'],dtype=np.float32).reshape(4,4)
        sets.append((hom,w,j,m['probes']));tri.append(t+off);off+=len(p)
    n=meta['joints'];sizes=[n*16,len(sets)*16]+[c*3 for c in meta['counts']]
    if (d/"snapshots.bin").stat().st_size!=len(frames)*sum(sizes)*4:raise ValueError("Unexpected snapshot byte count")
    data=np.memmap(d/'snapshots.bin',dtype='<f4',mode='r',shape=(len(frames),sum(sizes)))
    return meta,frames,sets,np.ascontiguousarray(np.concatenate(tri),dtype=np.uint32),sizes,data

def run(d,out):
    meta,frames,sets,tri,sizes,data=load(d);regions=meta['regions'];n=meta['joints'];records=[];worst={k:{'maxMm':0,'frame':0,'framesOver2mm':0,'samples':v,'framesOver10mm':0} for k,v in zip(regions,meta['counts'])}
    start=time.perf_counter();maxcheck=0;ten=o3.core.Tensor
    for ii,(frame,raw) in enumerate(zip(frames,data)):
        blocks=np.split(raw,np.cumsum(sizes)[:-1]);joints=blocks[0].reshape(n,4,4);world=blocks[1].reshape(-1,4,4);pos=[]
        for mi,(h,w,js,probes) in enumerate(sets):
            v=np.zeros((len(h),4),np.float32)
            for k in range(4):
                v+=w[:,k,None]*np.einsum('ij,ijk->ik',h,joints[js[:,k]],optimize=False)
            x=(v@world[mi])[:,:3];pos.append(x)
            if frame==0:
                maxcheck=max(maxcheck,max(float(np.linalg.norm(x[i]-q)) for i,*q in probes))
        if maxcheck>.0002:raise RuntimeError('CPU skin does not match Three.js probes: '+str(maxcheck))
        verts=np.ascontiguousarray(np.concatenate(pos));pts=np.ascontiguousarray(np.concatenate([x.reshape(-1,3) for x in blocks[2:]]))
        if not np.isfinite(pts).all() or not np.isfinite(verts).all():raise ValueError('non-finite geometry')
        sc=o3.t.geometry.RaycastingScene(nthreads=6);sc.add_triangles(ten(verts),ten(tri));res=sc.compute_closest_points(ten(pts),nthreads=6)
        disp=pts-res['points'].numpy();nor=res['primitive_normals'].numpy();dist=np.linalg.norm(disp,axis=1)
        # Exclude sign ambiguity at open eye/mouth boundaries or close opposing surfaces.
        inward=(np.einsum('ij,ij->i',disp,nor)<0)&(dist>.00001);depth=np.zeros(len(pts),np.float32)
        if inward.any():
            occ=sc.compute_occupancy(ten(pts[inward]),nthreads=6,nsamples=3).numpy()>.5
            depth[inward]=dist[inward]*occ*1000
        pts_out=[];stats={};off=0
        for k,c in zip(regions,meta['counts']):
            local=depth[off:off+c];im=int(local.argmax());mx=float(local[im]);over=local>2
            stats[k]={'maxMm':round(mx,2),'over2mm':int(over.sum()),'p95Mm':round(float(np.percentile(local,95)),2)}
            if mx>worst[k]['maxMm']:worst[k].update(maxMm=mx,frame=frame)
            worst[k]['framesOver2mm']+=int(mx>2);worst[k]['framesOver10mm']+=int(mx>10)
            hits=np.flatnonzero(over);pick=hits[np.argsort(local[hits])[-16:]] if len(hits) else []
            for pp in pick:pts_out.extend(float(f'{x:.5f}') for x in pts[off+pp])
            off+=c
        records.append(dict(f=frame,regions=stats,points=pts_out))
        if ii%100==0:print(f'{ii}/{len(frames)} {time.perf_counter()-start:.1f}s',flush=True)
    for k in worst:worst[k]['maxMm']=round(worst[k]['maxMm'],2)
    summary=dict(units='mm',captureMode=meta.get('mode','sim'),inputs=meta.get('inputs',{}),method='Closest distance from sampled visible garment vertices to either unmasked posed skin surface (body + face). Count only where the closest oriented triangle puts the point inward and 3-ray occupancy votes inside. Near-open surfaces remain approximate. Threshold 2 mm. Excludes scalp hair, cloth self-intersections and between-sample crossings.',threeProbeMaxErrorM=maxcheck,triangles=len(tri),regions=worst,frames=records)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(summary,separators=(',',':')),encoding='utf8');print(worst)
if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('directory',type=Path);args.add_argument('output',type=Path);a=args.parse_args();run(a.directory,a.output)

