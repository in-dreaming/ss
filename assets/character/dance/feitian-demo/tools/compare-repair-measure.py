"""Independent same-frame test of visible clothing vs the skinned body and face.
Run compare-repair-gather.cjs first. Results use zero-based BVH frames and millimetres.
The original 682/1000/1000 audit points AND every participating render vertex/edge
are checked. This does not test skin hidden by masking: the character is unmasked.
"""
import argparse, hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np
import open3d as o3
from measure import load

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def segment(n):
    lower=n.lower();s=' L' if lower.endswith('_l') else ' R' if lower.endswith('_r') else ''
    for k,tag in [('upperarm','upper arm'),('lowerarm','forearm'),('clavicle','shoulder'),('scapula','shoulder'),('neck','neck'),('head','head'),('facial','head'),('spine','trunk'),('rib','trunk'),('thigh','thigh'),('calf','calf'),('pelvis','pelvis')]:
        if k in lower:return tag+s
    return 'hand'+s if any(k in lower for k in ('index','pinky','middle','ring','thumb','wrist','hand')) else lower

def run(d,out,focus,threads,only=None,ui=None,reuse=None):
    meta,frames,sets,tri,sizes,data=load(d);extra=json.loads((d/'dense.json').read_text(encoding='utf8'));regs=meta['regions']
    top=np.fromfile(d/'topology.bin','<u4').reshape(-1,2);counts=extra['edgeOffsets'];edcuts=np.cumsum(counts)[:-1];vid=[np.asarray(ids,dtype='i4') for ids in extra['vertexIds']]
    records=[];start=time.perf_counter()
    if len(frames)!=len(set(frames)):raise ValueError('duplicate frames')
    if (d/'dense.bin').stat().st_size!=len(frames)*extra['denseVertices']*12:raise ValueError('Incomplete dense capture')
    coords=np.memmap(d/'dense.bin',dtype='<f4',mode='r',shape=(len(frames),extra['denseVertices'],3))
    matched=[];prior=None
    if reuse:
        old,stats,old_ui=reuse
        orig,oldframes,_,oldtri,oldsizes,olddata=load(old);ref=json.loads(stats.read_text(encoding='utf8'));refui=json.loads(old_ui.read_text(encoding='utf8'))
        oldextra=json.loads((old/'dense.json').read_text(encoding='utf8'));oldcoords=np.memmap(old/'dense.bin',dtype='<f4',mode='r',shape=coords.shape)
        if (orig['meshes']!=meta['meshes'] or orig['regions']!=regs or orig['counts']!=meta['counts'] or oldframes!=frames or oldsizes!=sizes or
            not np.array_equal(oldtri,tri) or oldextra['vertexIds']!=extra['vertexIds'] or oldextra['inputs']!=ref['inputs'] or
            digest(old/'topology.bin')!=digest(d/'topology.bin') or ref['topologySha256']!=digest(d/'topology.bin')):
            raise ValueError('Unverified baseline capture or changed topology')
        prior={r['f']:r['regions'] for r in ref['frames']};priorvis={r['f']:r for r in refui['frames']}
        if set(prior)!=set(frames) or set(priorvis)!=set(frames):raise ValueError('Incomplete reference')
    asset=Path(__file__).resolve().parents[3]/'body'/'metahuman_hanfu'/'hanfu-dancer.glb'
    with asset.open('rb') as fp:
        fp.seek(12);l,_=struct.unpack('<II',fp.read(8));mdl=json.loads(fp.read(l))
    names=[segment(mdl['nodes'][i]['name']) for i in mdl['skins'][0]['joints']];taglist=sorted(set(names));lookup=np.asarray([taglist.index(k) for k in names])
    tags=lookup[np.concatenate([s[2] for s in sets])];weights=np.concatenate([s[1] for s in sets])
    def classify(primitive,uv):
        if not len(primitive):return []
        ids=tri[primitive];blend=np.c_[1-uv.sum(axis=1),uv]
        ww=weights[ids]*blend[:,:,None];tag=tags[ids];bins=np.zeros((len(ids),len(taglist)),np.float32)
        np.add.at(bins,(np.arange(len(ids))[:,None,None],tag),ww)
        return np.asarray(taglist)[bins.argmax(axis=1)]
    probeErr=0.;ten=o3.core.Tensor;ui_rows=[];ui_edges={}
    for ii,(f,raw) in enumerate(zip(frames,data)):
        if only is not None and f not in only:continue
        same=prior is not None and np.array_equal(coords[ii].view('u4'),oldcoords[ii].view('u4')) and np.array_equal(raw.view('u4'),olddata[ii].view('u4'))
        if same:matched.append(f)
        blocks=np.split(raw,np.cumsum(sizes)[:-1]);J=blocks[0].reshape(meta['joints'],4,4);W=blocks[1].reshape(-1,4,4);V=[]
        for mi,(h,w,j,probes) in enumerate(sets):
            v=np.zeros((len(h),4),np.float32)
            for k in range(4):v+=w[:,k,None]*np.einsum('ij,ijk->ik',h,J[j[:,k]],optimize=False)
            x=(v@W[mi])[:,:3];V.append(x)
            if f==0:probeErr=max(probeErr,max(float(np.linalg.norm(x[i]-q)) for i,*q in probes))
        if probeErr>.0002:raise RuntimeError(f'Skin mismatch {probeErr}m')
        pos=np.asarray(coords[ii]);skin=np.ascontiguousarray(np.concatenate(V));pts=np.ascontiguousarray(np.concatenate([p.reshape(-1,3) for p in blocks[2:]]+[pos]))
        if not np.isfinite(pts).all() or not np.isfinite(skin).all():raise ValueError(f'Non-finite geometry at {f}')
        scene=o3.t.geometry.RaycastingScene(nthreads=threads);scene.add_triangles(ten(skin),ten(tri))
        if not same:
            cp=scene.compute_closest_points(ten(pts),nthreads=threads);diff=pts-cp['points'].numpy()
            norm=np.linalg.norm(diff,axis=1);inward=(np.einsum('ij,ij->i',diff,cp['primitive_normals'].numpy())<0)&(norm>.00001);mm=np.zeros(len(pts),np.float32)
            if inward.any():mm[inward]=(scene.compute_occupancy(ten(pts[inward]),nthreads=threads,nsamples=3).numpy()>.5)*norm[inward]*1000
        a=pos[top[:,0]];b=pos[top[:,1]];delta=b-a;length=np.linalg.norm(delta,axis=1);direction=delta/np.maximum(1e-8,length[:,None]);ray=np.ascontiguousarray(np.c_[a,direction])
        cast=scene.cast_rays(ten(ray),nthreads=threads);t=cast['t_hit'].numpy();hit=(length>.00025)&(t>.0001)&(t<length-.0001)
        if f in focus and not same:
            prim=cp['primitive_ids'].numpy();uv=cp['primitive_uvs'].numpy();eid=cast['primitive_ids'].numpy();euv=cast['primitive_uvs'].numpy()
        stats={};si=ei=0;offset=sum(meta['counts']);sample_point_vis=priorvis[f]['points'] if same else [];edge_row={};ui_reg={}
        for r,c,ec,ids in zip(regs,meta['counts'],counts,vid):
            H=np.flatnonzero(hit[ei:ei+ec])+ei
            if same:
                row=prior[f][r]
                if row['edges']!=len(H):raise RuntimeError(f'Edge results differ for identical geometry at {f}/{r}')
                if any(priorvis[f]['regions'][r][k]!=row[k] for k in ('maxMm','over2mm','p95Mm')):raise RuntimeError('Unmatched legacy sample')
            else:
                ds=np.arange(si,si+c);ii2=ids+offset;sd,dd=mm[ds],mm[ii2]
                row={'maxMm':round(float(sd.max()),2),'over2mm':int((sd>2).sum()),'p95Mm':round(float(np.percentile(sd,95)),2),'denseMaxMm':round(float(dd.max()),2),'denseOver2mm':int((dd>2).sum()),'edges':len(H)}
            if f in focus and not same:
                if len(H):
                    nt,cnt=np.unique(classify(eid[H],euv[H]),return_counts=True);row['edgeRegion']={str(z):int(k) for z,k in zip(nt,cnt)}
                else:row['edgeRegion']={}
                for tag,idx in [('sample',ds),('dense',ii2)]:
                    inn=idx[mm[idx]>.01];pnames=classify(prim[inn],uv[inn]);row[tag+'DepthBySkinMm']={str(z):round(float(mm[inn[pnames==z]].max()),2) for z in np.unique(pnames)} if len(inn) else {}
            if ui:
                ui_reg[r]={k:row[k] for k in ('maxMm','over2mm','p95Mm')}
                if not same:
                    topi=np.flatnonzero(sd>2);topi=topi[np.argsort(sd[topi])[-16:]]
                    for pt in pts[ds[topi]].ravel():sample_point_vis.append(round(float(pt),5))
                sel=H[np.linspace(0,len(H)-1,min(20,len(H)),dtype=int)] if len(H) else np.empty(0,np.intp)
                coord=a[sel]+t[sel,None]*direction[sel]
                edge_row[r]={'crossingEdges':len(H),'testedEdges':ec,'crossingPoints':[round(float(q),5) for q in coord.ravel()],'sampleDepthMm':row['maxMm']}
                if f in focus:edge_row[r]['edgeRegion']=row['edgeRegion']
            stats[r]=row;si+=c;ei+=ec
        if ui:ui_rows.append({'f':f,'regions':ui_reg,'points':sample_point_vis});ui_edges[str(f)]=edge_row
        records.append({'f':f,'regions':stats})
        if ii%100==0:print(f'{ii}/{len(frames)} {time.perf_counter()-start:.1f}s',flush=True)
    doc={'mode':extra['mode'],'appMode':extra.get('appMode'),'joints':meta['joints'],'frames':records,'regionOrder':regs,'sampleCounts':meta['counts'],'denseVertexCounts':list(map(len,vid)),'edgeCounts':counts,'faceCounts':extra['faceCounts'],'skinTriangles':len(tri),'topologySha256':digest(d/'topology.bin'),'inputs':extra['inputs'],'probeMaxErrorM':probeErr,'frameTime':extra['step'],'notes':'Signed depth of vertices requires inward nearest-triangle normal and 3-ray majority body occupancy. Edge crossing uses first segment/skin hit excluding 0.1 mm endpoints and edges below 0.25 mm. Edges at UV seams can repeat. This does not test cloth self-contact or times between BVH frames.'}
    if reuse:doc['bitIdenticalToFinishedFrames']=matched
    if ui:
        if len(records)!=745 and only is None:raise ValueError('Incomplete UI report')
        ui.mkdir(exist_ok=True,parents=True);summ={}
        for k,nv in zip(regs,meta['counts']):
            hi=max(ui_rows,key=lambda x:x['regions'][k]['maxMm'])
            summ[k]={'maxMm':hi['regions'][k]['maxMm'],'frame':hi['f'],'samples':nv,'framesOver2mm':sum(x['regions'][k]['maxMm']>2 for x in ui_rows),'framesOver10mm':sum(x['regions'][k]['maxMm']>10 for x in ui_rows)}
        deb={'units':'mm','captureMode':extra['mode'],'inputs':meta['inputs'],'method':doc['notes'],'threeProbeMaxErrorM':probeErr,'triangles':len(tri),'regions':summ,'frames':ui_rows}
        (ui/'contact.json').write_text(json.dumps(deb,separators=(',',':')),encoding='utf8')
        (ui/'edges.json').write_text(json.dumps({'method':'First-hit all real garment render edges split by region vs skin triangles; excludes hits within 0.1 mm of endpoints','frames':ui_edges},separators=(',',':')),encoding='utf8')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);p.add_argument('--ui',type=Path,help='Write compatible contact.json and edges.json to this folder');p.add_argument('--only',help='Optional comma-separated subset for a smoke test');p.add_argument('--threads',type=int,default=4);p.add_argument('--focus',default='195,297,342,348,359,400');p.add_argument('--reuse-identical',nargs=3,type=Path,metavar=('CAPTURE','DENSE','UI'),help='Reuse depths only after byte-identical geometry, raycast all edges again');a=p.parse_args();run(a.directory,a.output,set(map(int,a.focus.split(','))),a.threads,set(map(int,a.only.split(','))) if a.only else None,a.ui,a.reuse_identical)
