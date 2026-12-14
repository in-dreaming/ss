"""Independent render-mesh contact and wrap audit. Distances are in metres internally."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,base64,concurrent.futures,hashlib,json,math,sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import open3d as o3
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,v):p.write_text(json.dumps(v,separators=(',',':'),ensure_ascii=False),encoding='utf-8')
def unpack(x,dtype,width):return np.frombuffer(base64.b64decode(x),dtype=dtype).reshape(-1,width)
def edges(t):return np.unique(np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),axis=1),axis=0)
def seg(x):
    # Categorize actual skin triangles by the strongest total influence among the six regions.
    s=0 if x.endswith('_l') else 1 if x.endswith('_r') else -1
    if s<0:return 0
    if any(k in x for k in ('upperarm','lowerarm','hand','wrist','pinky','middle','index','ring','thumb')):return 1+s
    if 'thigh' in x:return 3+s
    return 0
def make_scene(v,t):
    q=o3.t.geometry.RaycastingScene(nthreads=1); q.add_triangles(o3.core.Tensor(np.ascontiguousarray(v,np.float32)),o3.core.Tensor(np.ascontiguousarray(t,np.uint32)));return q
@lru_cache(128)
def bary_grid(n):
    a,b=np.meshgrid(np.arange(n+1,dtype='f4'),np.arange(n+1,dtype='f4'));m=a+b<=n;return a[m,None]/n,b[m,None]/n
def cast_edges(sc,pts,ids,primitives=False):
    """First intersection inside a line segment, discarding ≤0.05 mm of each endpoint."""
    if not len(ids):return (np.empty(0,int),np.empty((0,3),np.float32),np.empty(0,int)) if primitives else (np.empty(0,int),np.empty((0,3),np.float32))
    p=pts[ids[:,0]];e=pts[ids[:,1]]-p;r=np.ascontiguousarray(np.c_[p,e.astype(np.float32)]);length=np.linalg.norm(e,axis=1)
    res=sc.cast_rays(o3.core.Tensor(r),nthreads=1);ans=res['t_hit'].numpy()
    margin=.00005/np.maximum(.0001,length)
    idx=np.where((length>.0001)&(ans>margin)&(ans<1-margin))[0]
    ans=(idx,p[idx]+ans[idx,None]*e[idx]);return ans+(res['primitive_ids'].numpy()[idx],) if primitives else ans
def close_sweep(line,a,b,r,pad=.02):
    """Maximum continuous angular sweep of a ribbon centerline inside one finite limb neighborhood."""
    d=b-a;length=np.linalg.norm(d)
    if length<1.e-6:return 0.
    u=d/length;z=line-a;ax=z@u;rad=z-ax[:,None]*u;ds=np.linalg.norm(rad,axis=1)
    keep=(ax>=-pad)&(ax<=length+pad)&(ds<=r)&(ds>.001);valid=keep[1:]&keep[:-1]
    if not np.any(valid):return 0.
    # Dense interpolation limits skips between centerline vertices. A run ends on exiting the cylinder.
    phi=np.arctan2(np.cross(rad[:-1],rad[1:])@u,np.einsum('ij,ij->i',rad[:-1],rad[1:]))
    starts=np.where(valid&np.r_[True,~valid[:-1]])[0];ends=np.where(valid&np.r_[~valid[1:],True])[0]
    return float(max(np.ptp(np.r_[0.,np.cumsum(phi[i:j+1])]) for i,j in zip(starts,ends))*180/np.pi)
def assert_winding_test():
    z=np.linspace(.05,.15,240);axis=np.array([0.,0,1.]);origin=np.zeros(3)
    for angle in (0,90,270,350,540):
        t=np.linspace(0,np.radians(angle),240);p=np.c_[.07*np.cos(t),.07*np.sin(t),z]
        assert abs(close_sweep(p,origin,axis,.1)-angle)<.01
        assert close_sweep(p+np.array([2.,0,0]),origin,axis,.1)==0
    # Disjoint half-circles separated by a visit outside the cylinder cannot add up to a wrap.
    q=np.r_[p[:81],p[81:160]*np.array([2,2,1]),p[160:]]
    assert close_sweep(q,origin,axis,.1)<190
def subdivide(p):
    delta=np.diff(p,axis=0);n=np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)/.005).astype(np.int32))
    start=np.cumsum(n)-n;idx=np.repeat(np.arange(len(n)),n);u=(np.arange(len(idx))-start[idx])/n[idx];return np.vstack([p[idx]+u[:,None]*delta[idx],p[-1]])
def init(d,complete=False):
    # Optional affinity for offline processing on Windows hybrid CPUs. Only the current process changes.
    cpus=os.environ.get('SS_AUDIT_CPUS')
    if cpus and os.name=='nt':
        import ctypes
        mask=sum(1<<int(i) for i in cpus.split(','))
        if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(mask)):raise OSError('Could not set audit CPU affinity')
    global M,C,J,W,hom,bodyTri,faces,edgesBy,bodyEdges,clothes,rows,ribbonPath,labels,branchFaces,probeERR,cuts,refFace,faceStart
    M=read(d/'meta.json');n=len(M['boneNames']);J=unpack(M['j'],'<u2',4);W=unpack(M['w'],'<f4',4);bodyTri=unpack(M['i'],'<u4',3);q=unpack(M['base'],'<f4',3)
    faceStart=len(q);refFace={}
    if complete:
        from face_skin import load
        fp,fj,fw,ft,refFace=load(HERE)
        q=np.concatenate([q,fp]);J=np.concatenate([J,fj]);W=np.concatenate([W,fw]);bodyTri=np.concatenate([bodyTri,ft+faceStart])
    hom=np.pad(q,((0,0),(0,1)),constant_values=1)@np.array(M['bind'],np.float32).reshape(4,4)
    wi=np.zeros((len(J),5),np.float32);tags=np.array([seg(k.lower()) for k in M['boneNames']])[J]
    for i in range(5):wi[:,i]=((tags==i)*W).sum(1)
    labels=wi[bodyTri].sum(1).argmax(1);faces=[bodyTri[labels==i] for i in range(1,5)];bodyEdges=[edges(f) for f in faces]
    clothes=[unpack(m['idx'],'<u4',3) for m in M['parts']];edgesBy=[edges(x) for x in clothes]
    ribbonPath=read(HERE.parent/'garment/ribbon-path.json')
    if isinstance(ribbonPath,dict):ribbonPath=ribbonPath['rows']
    if len(ribbonPath)<20 or min(map(min,ribbonPath))<0 or max(map(max,ribbonPath))>=M['parts'][0]['n']:raise ValueError('Invalid high-resolution ribbon centerline')
    cuts=np.cumsum([16*n,16,3*len(M['jointNames']),3*M['parts'][0]['n']]);stride=cuts[-1]+3*M['parts'][1]['n'];rows=np.memmap(d/'capture.bin','<f4','r',shape=(len(M['times']),stride))
    if (d/'capture.bin').stat().st_size!=len(rows)*stride*4:raise ValueError('Capture size mismatch')
def run_one(ii):
    f=float(M['times'][ii]);bmat,world,js,r,s=np.split(rows[ii],cuts);bone=bmat.reshape(-1,4,4);world=world.reshape(4,4);v=np.zeros((len(J),4),np.float32)
    for k in range(4):v+=W[:,k,None]*np.einsum('ij,ijk->ik',hom,bone[J[:,k]],optimize=False)
    body=np.ascontiguousarray((v@world)[:,:3]);pp=[r.reshape(-1,3),s.reshape(-1,3)];land=js.reshape(2,4,3)
    if not all(np.isfinite(x).all() for x in (body,*pp,land)):raise ValueError('Nonfinite geometry')
    if f==0:
        err=max(np.linalg.norm(body[i]-q) for i,*q in M['probes'])
        if err>.0002:raise ValueError(f'Skinned surface failed parity test ({err}m)')
    frame=f/M['step'];near=round(frame)
    if abs(near-frame)<1e-5 and near in refFace:
        err=max(np.linalg.norm(body[faceStart+i]-xyz) for i,*xyz in refFace[near])
        if err>.0002:raise ValueError(f'Face skin differs from Three.js by {err}m')
    sc=make_scene(body,bodyTri);pts=np.vstack(pp);cp=sc.compute_closest_points(o3.core.Tensor(pts),nthreads=1)
    dif=pts-cp['points'].numpy();norm=np.linalg.norm(dif,axis=1);inward=((dif*cp['primitive_normals'].numpy()).sum(1)<0)&(norm>.00001)
    reg=labels[cp['primitive_ids'].numpy()];ds=np.zeros(len(pts));idx=np.flatnonzero(inward&(reg>0))
    if len(idx):ds[idx]=1000*norm[idx]*(sc.compute_occupancy(o3.core.Tensor(pts[idx]),nthreads=1,nsamples=3).numpy()>.5)
    line=subdivide(np.asarray([pp[0][rr].mean(0) for rr in ribbonPath]));out={'frame':round(f/M['step'],7),'t':f,'ribbonArm':{},'skirtThigh':{}};nr=len(pp[0])
    for k,(name,near) in enumerate((('ribbonArm',pp[0]),('skirtThigh',pp[1]))):
        cs=make_scene(near,clothes[k]);lo=near.min(0)-.00011;hi=near.max(0)+.00011;localds=ds[:nr] if k==0 else ds[nr:];localreg=reg[:nr] if k==0 else reg[nr:]
        for side,sideName in enumerate(('left','right')):
            idx=k*2+side;tid=faces[idx];bids=bodyEdges[idx];bu,bv=body[bids[:,0]],body[bids[:,1]];box=((np.maximum(bu,bv)>=lo)&(np.minimum(bu,bv)<=hi)).all(1);u,h,clothFace=cast_edges(cs,body,bids[box],True);surf=make_scene(body,tid);cc,ch=cast_edges(surf,near,edgesBy[k])
            dep=np.where(localreg==idx+1,localds,0);mx=int(np.argmax(dep));st={'maxDepthMm':round(float(dep[mx]),3),'verticesOver2mm':int((dep>2).sum()),'garmentEdges':len(cc),'skinEdges':len(u)}
            # An intersection has zero surface clearance. Otherwise report the one-way
            # nearest garment-vertex to limb-triangle distance (may overestimate edge-edge gaps).
            st['minVertexClearanceMm']=0. if len(cc) or len(u) or dep[mx]>.01 else round(float(surf.compute_distance(o3.core.Tensor(np.ascontiguousarray(near)),nthreads=1).numpy().min())*1000,3)
            if len(cc) or len(u):
                st['hitPointM']=np.vstack([ch,h]).mean(0).round(5).tolist()
                tids=set(map(int,clothFace)); ct=clothes[k]
                for edge in edgesBy[k][cc]:
                    tids.update(np.flatnonzero(np.isin(ct,edge).sum(1)==2).tolist())
                tids=sorted(tids); st['clothFaceIds']=tids
                # Local patch samples supplement vertex-only depth where large cloth faces cut skin.
                # Use concentrated rings around the observed crossings inside each affected face.
                coords=near[ct[tids]];cloud=[];srcids=[];hits=np.vstack([ch,h])
                for cid,triangle in zip(tids,coords):
                    a0,a1,a2=triangle;u0=a1-a0;v0=a2-a0;vmax=max(np.linalg.norm(u0),np.linalg.norm(v0),np.linalg.norm(a2-a1));N=min(70 if 11.6<=f<=11.97 else 14,max(3,int(np.ceil(vmax/.003))))
                    wa,wb=bary_grid(N);base=wa*u0+wb*v0+a0;cloud.append(base);srcids.extend([cid]*len(base))
                cloud=np.vstack(cloud);resp=sc.compute_closest_points(o3.core.Tensor(cloud),nthreads=1);d=cloud-resp['points'].numpy();ns=resp['primitive_normals'].numpy();signed=(d*ns).sum(1);inw=(signed<-.00001)&(labels[resp['primitive_ids'].numpy()]==idx+1);sel=np.flatnonzero(inw)
                if len(sel):
                    ok=sc.compute_occupancy(o3.core.Tensor(cloud[sel]),nthreads=1,nsamples=3).numpy()>.5;sel=sel[ok]
                if len(sel):
                    hidx=sel[np.linalg.norm(d[sel],axis=1).argmax()];st.update(patchDepthMm=round(float(np.linalg.norm(d[hidx]))*1000,3),patchPointM=cloud[hidx].round(5).tolist(),escapeNormal=ns[hidx].round(5).tolist(),worstFaceId=srcids[hidx])
                else:st['patchDepthMm']=0.
            if st['maxDepthMm']>0:st['deepestVertex']=mx
            if name=='ribbonArm':
                angles=[close_sweep(line,a,b,r) for a,b,r in zip(land[side,:-1],land[side,1:],[.150,.110,.085])]
                st.update(windingDeg=round(max(angles),2),windingSegment=['upper arm','forearm','hand'][int(np.argmax(angles))])
            out[name][sideName]=st
    return out
def batch(work):
    return [run_one(i) for i in work]
def longest_run(frames,key,condition):
    best=(0.,None,None,None)
    for side in ('left','right'):
        first,last=None,None
        for r in frames:
            t=r['t']
            if condition(r[key][side]):
                if first is None or t-last>.035:first=t
                if t-first>=best[0]:best=(t-first,first,t,side)
            else:first=None
            last=t
    return {'secondsBetweenSamples':round(best[0],6),'fromS':best[1],'toS':best[2],'side':best[3]}
def summarize(frames):
    if not frames:raise ValueError('Empty scope')
    o={'sampleCount':len(frames)}
    for name in ['ribbonArm','skirtThigh']:
        pairs=[(r['t'],s,q) for r in frames for s,q in r[name].items()];p=max(pairs,key=lambda z:z[2]['maxDepthMm']);s={'maxDepthMm':p[2]['maxDepthMm'],'maxDepthTimeS':p[0],'maxDepthSide':p[1],'intersectionSamples':sum(any(q['skinEdges']+q['garmentEdges']>0 for q in r[name].values()) for r in frames),'samplesOver2mm':sum(any(q['maxDepthMm']>2 for q in r[name].values()) for r in frames)}
        patch=max(pairs,key=lambda z:z[2].get('patchDepthMm',0));s.update(maxPatchDepthMm=patch[2].get('patchDepthMm',0),maxPatchDepthTimeS=patch[0],maxPatchDepthSide=patch[1])
        near=min(pairs,key=lambda z:z[2]['minVertexClearanceMm']);s.update(minVertexClearanceMm=near[2]['minVertexClearanceMm'],minClearanceTimeS=near[0],minClearanceSide=near[1])
        s['longestIntersectionRun']=longest_run(frames,name,lambda q:q['skinEdges']+q['garmentEdges']>0)
        s['anyContactSamples']=sum(any(q['skinEdges']+q['garmentEdges']>0 or q['maxDepthMm']>.01 for q in r[name].values()) for r in frames)
        if name=='ribbonArm':
            s['longestNearWrap180Run']=longest_run(frames,name,lambda q:q['windingDeg']>=180)
            p=max(pairs,key=lambda z:z[2]['windingDeg']);s.update(maxWindingDeg=p[2]['windingDeg'],maxWindingTimeS=p[0],maxWindingSide=p[1],samplesNearWrap180=sum(any(q['windingDeg']>=180 for q in r[name].values()) for r in frames),samplesWrap270=sum(any(q['windingDeg']>=270 for q in r[name].values()) for r in frames))
        o[name]=s
    return o
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path,nargs='?');p.add_argument('output',type=Path,nargs='?');p.add_argument('--workers',type=int,default=4);p.add_argument('--self-test',action='store_true');p.add_argument('--chunk',type=int,nargs=2);p.add_argument('--merge',type=Path);a=p.parse_args()
    assert_winding_test()
    if a.self_test:
        box=o3.geometry.TriangleMesh.create_box();vs=np.asarray(box.vertices);ix=np.asarray(box.triangles);sc=make_scene(vs,ix);pts=np.array([[-1,.38,.32],[2,.38,.32],[-1,3,4],[2,3,4]],np.float32);assert len(cast_edges(sc,pts,np.array([[0,1],[2,3]]))[0])==1;print('PASS 0/90/270/350/540 degree helix, disjoint runs, edge crossings.');return
    d=a.directory;init(d,complete=True);n=len(M['times']);chunks=[range(i,min(i+12,n)) for i in range(0,n,12)];start=time.monotonic()
    if a.chunk:
        lo,hi=a.chunk
        if not 0<=lo<hi<=n:raise ValueError('Invalid chunk range')
        result={'sourceSha256':M['manifest'],'skinTriangles':len(bodyTri),'frameIds':[lo,hi],'rows':batch(range(lo,hi))}
        dump(a.output,result);print(f'{lo}:{hi} {time.monotonic()-start:.1f}s');return
    if a.merge:
        pieces=[read(x) for x in a.merge.glob('*.json')];pieces.sort(key=lambda x:x['frameIds'][0]);fr=[];nextidx=0
        for part in pieces:
            lo,hi=part['frameIds']
            if part.get('skinTriangles')!=len(bodyTri) or nextidx!=lo or part['sourceSha256']!=M['manifest'] or len(part['rows'])!=hi-lo:raise RuntimeError('Gap or changed source in chunk outputs')
            fr.extend(part['rows']);nextidx=hi
        if len(fr)!=n or any(abs(r['t']-t)>1e-10 for r,t in zip(fr,M['times'])):raise ValueError('Incomplete merged timestamps')
    elif a.workers==1:
        fr=[]
        for i,x in enumerate(chunks):
            fr.extend(batch(x))
            if i%12==0:print(f'{len(fr)}/{n} {time.monotonic()-start:.1f}s',flush=True)
    else:
        fr=[]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(d,True)) as ex:
            for i,xx in enumerate(ex.map(batch,chunks)):
                fr.extend(xx)
                if i%12==0:print(f'{len(fr)}/{n} {time.monotonic()-start:.1f}s',flush=True)
    whole=[r for r in fr if abs(r['frame']-round(r['frame']))<1.e-5];turn=[r for r in fr if 11.60-1e-9<=r['t']<=11.97+1e-9]
    if M['scope'] in ('full','half') and {round(k['frame']) for k in whole}!=set(range(M['frames'])):raise ValueError('Lost timeline samples')
    result={'mode':M['mode'],'clipFrames':M['frames'],'frameTimeS':M['step'],'sourceSha256':M['manifest'],'method':'Rendered garment triangles vs posed, unmasked Body and Face skin together (the body material alone has an open neckline). Region labels use dominant aggregate skinning influence of each body triangle. All edges in both directions raycast, ignoring contacts within 0.05 mm of endpoints, and ignoring coplanar overlapping surfaces. Depth uses all garment vertices, inward closest body face plus 3-ray body occupancy. On crossing clothing faces patchDepthMm supplements this with surface probes on a barycentric grid (up to 14 steps per edge, up to 70 in the focus turn). Contact and winding are independent. Maximum angular sweep of the ordered render ribbon centerline while continuously within finite upper-arm, forearm or hand neighborhoods of radii 150,110,85 mm, with 20 mm axial padding; segments resampled at ≤5 mm, sweep resets on leaving neighborhood. 180° means a close half-turn, 270° is a wrap warning. Open strip; this is not a knot or temporal self-contact proof. Exact endpoints and quarter-frame times in the turn alongside native frames.','skinTriangles':len(bodyTri),'regionTriangles':dict(zip(['leftArm','rightArm','leftThigh','rightThigh'],map(len,faces))),'garmentTriangles':{m['name']:len(cs) for m,cs in zip(M['parts'],clothes)},'summary':{'full':summarize(whole),'turn':summarize(turn)},'frames':fr}
    result['auditSha256']={x:hashlib.sha256((HERE/x).read_bytes()).hexdigest() for x in ('gather.cjs','audit.py','face_skin.py','../evidence/face-reference.json')}
    mid=[r for r in fr if abs(r['frame']%1-.5)<1.e-5]
    if M['scope']=='half':
        if len(mid)!=M['frames']-1:raise ValueError('Missing midpoints')
        result['summary']['midpoints']=summarize(mid)
    dump(a.output,result);print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()
