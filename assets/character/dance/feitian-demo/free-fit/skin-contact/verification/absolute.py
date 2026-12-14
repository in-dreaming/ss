"""Absolute visible skirt and ribbon vs all calibrated knee, shank, ankle, foot and toe skin on the real browser mesh."""
import os,sys,concurrent.futures as F,json,argparse,hashlib,math
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,open3d as o
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'slit-repair/verification'))
from delta import a,dat,sha,read
CALIB=ROOT/'skin-contact/calibration/topology.json'
def init(cap,detail=False):
    global labels,surfaces,bodyedges,rows,times,off,ge,vf,detailOut,zoneOf,zonesNames,faceZones,edgeZones,coverage
    a.init(cap,True);m,times,rows,off=dat(cap);cal=read(CALIB);assert m['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==cal['actorSha256']
    fidx=np.array(cal['sourceFaceIds'],'i4');zones=np.array(cal['regions'],'i4');zonesNames=cal['regionNames'];assert len(fidx)==len(set(fidx))==len(zones)
    tc=a.bodyTri[:cal['bodyTriangleCount']];assert hashlib.sha256(np.ascontiguousarray(tc,'<u4').tobytes()).hexdigest()==cal['bodyIndexSha256']
    assert np.array_equal(np.array(cal['sourceVertexIds'])[np.array(cal['indices']).reshape(-1,3)],tc[fidx])
    zoneOf=np.full(len(a.bodyTri),-1,'i4');zoneOf[fidx]=zones;labels=np.where(zoneOf>=0,5+np.maximum(0,zoneOf)//5,0)
    surfaces=[a.bodyTri[labels==g] for g in (5,6)];faceZones=[zoneOf[labels==g] for g in (5,6)];bodyedges=list(map(a.edges,surfaces));ge=a.edgesBy;vf=[];edgeZones=[]
    for j in (0,1):
        lookup={}
        for tri,z in zip(surfaces[j],faceZones[j]):
            for aa,bb in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):lookup.setdefault(tuple(sorted((aa,bb))),set()).add(int(z))
        edgeZones.append([lookup[tuple(ed)] for ed in bodyedges[j]])
    coverage={'sourceFaces':len(fidx),'leftFaces':len(surfaces[0]),'rightFaces':len(surfaces[1]),'trianglesByRegion':{name:int(np.count_nonzero(zones==i)) for i,name in enumerate(zonesNames)},'calibrationSha256':sha(CALIB)}
    for file,tri in enumerate(a.clothes):
        look={}
        for f,(x,y,z) in enumerate(tri):
            for ed in [(x,y),(x,z),(y,z)]:look.setdefault(tuple(sorted(ed)),[]).append(f)
        vf.append([look[tuple(ed)] for ed in ge[file]])
    detailOut=detail
def all_edges(scene,v,edges):
    p=v[edges[:,0]];d=v[edges[:,1]]-p;le=np.linalg.norm(d,axis=1);rays=np.ascontiguousarray(np.c_[p,d].astype('f4'))
    h=scene.list_intersections(o.core.Tensor(rays),nthreads=1);rr=h['ray_ids'].numpy().astype('i4');tt=h['t_hit'].numpy();tr=h['primitive_ids'].numpy();ep=.00005/np.maximum(.0001,le[rr])
    take=(le[rr]>.0001)&(tt>ep)&(tt<1-ep)
    return np.unique(rr[take]),np.unique(tr[take])
def inside(scene,cloud,side):
    points=o.core.Tensor(np.ascontiguousarray(cloud,'f4'));cp=scene.compute_closest_points(points,nthreads=1);disp=cloud-cp['points'].numpy();reg=labels[cp['primitive_ids'].numpy()];mask=(reg==side+5)&((disp*cp['primitive_normals'].numpy()).sum(-1)<-.0000001);inds=np.flatnonzero(mask);norm=np.zeros(len(cloud),'f4')
    if len(inds):
        inside=scene.compute_occupancy(o.core.Tensor(np.ascontiguousarray(cloud[inds],'f4')),nthreads=1,nsamples=3).numpy()>.5
        inds=inds[inside];norm[inds]=np.linalg.norm(disp[inds],axis=1)*1000
    return norm,zoneOf[cp['primitive_ids'].numpy()]
def run(i):
    bm,wm,_,r,sk=np.split(rows[i],a.cuts);body=np.zeros((len(a.J),4),'f4')
    for k in range(4):body+=a.W[:,k,None]*np.einsum('ij,ijk->ik',a.hom,bm.reshape(-1,4,4)[a.J[:,k]],optimize=False)
    b=np.ascontiguousarray((body@wm.reshape(4,4))[:,:3]);wh=a.make_scene(b,a.bodyTri);out={'t':float(times[i]),'frame':round(float(times[i]/a.M['step']),7)}
    fsc=[a.make_scene(b,tc) for tc in surfaces]
    for fi,cloth in enumerate((r.reshape(-1,3),sk.reshape(-1,3))):
        cs=a.make_scene(cloth,a.clothes[fi]);mn=cloth.min(0)-.0001;mx=cloth.max(0)+.0001; rr={}
        for ss in range(2):
            ids=bodyedges[ss];va,vb=b[ids[:,0]],b[ids[:,1]];mask=((np.maximum(va,vb)>=mn)&(np.minimum(va,vb)<=mx)).all(1)
            se,faces=all_edges(cs,b,ids[mask]) if mask.any() else ([],[])
            ce,bodyhits=all_edges(fsc[ss],cloth,ge[fi]);hitzones=set(map(int,faceZones[ss][bodyhits])) if len(bodyhits) else set();seindex=np.flatnonzero(mask);hitzones.update(zz for k in se for zz in edgeZones[ss][seindex[k]]);ff=sorted(set(map(int,faces)).union(*(vf[fi][j] for j in ce)))
            dep,zonev=inside(wh,cloth,ss)
            X=[];faceIds=[]
            for face in ff:
                tr=cloth[a.clothes[fi][face]];u=tr[1]-tr[0];v=tr[2]-tr[0];n=min(40,max(5,math.ceil(max(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(u-v))/.0025)));x,y=a.bary_grid(n);X.append(tr[0]+x*u+y*v);faceIds.extend([face]*len(x))
            pd,zonep=inside(wh,np.vstack(X),ss) if X else (np.array([0.]),np.array([-1]));dv=float(dep.max());dp=float(pd.max());hit=len(se)+len(ce)>0 or max(dv,dp)>.01
            d=dict(garmentEdges=len(ce),skinEdges=len(se),vertexDepthMm=round(dv,3),patchDepthMm=round(dp,3),minVertexClearanceMm=0 if hit else round(float(fsc[ss].compute_distance(o.core.Tensor(np.ascontiguousarray(cloth)),nthreads=1).numpy().min())*1000,3))
            if hit:
                hitzones.update(map(int,zonev[dep>.01]));hitzones.update(map(int,zonep[pd>.01]))
                d['regions']={zonesNames[j]:round(max(float(dep[zonev==j].max(initial=0)),float(pd[zonep==j].max(initial=0))),3) for j in sorted(hitzones)}
                d['clothFaceIds']=ff;d['vertexMaxId']=int(np.argmax(dep));d['patchMaxFace']=int(faceIds[np.argmax(pd)]) if X else None
                if detailOut:d['hitVertices']=np.flatnonzero(dep>.01).tolist()
            rr[['left','right'][ss]]=d
        out[['ribbon','skirt'][fi]]=rr
    return out
def summarize(rows):
    ans={}
    for part in ('skirt','ribbon'):
        ans[part]={}
        for side in ('left','right'):
            h=lambda x:x['skinEdges']+x['garmentEdges'] or max(x['vertexDepthMm'],x['patchDepthMm'])>.01
            active=[r for r in rows if h(r[part][side])];worst=max(rows,key=lambda r:max(r[part][side]['vertexDepthMm'],r[part][side]['patchDepthMm']))
            seq=[];g=[]
            for r in rows:
                if h(r[part][side]):g.append(r)
                elif g:seq.append(g);g=[]
            if g:seq.append(g)
            ans[part][side]=dict(contactSamples=len(active),maxDepthMm=max(worst[part][side]['vertexDepthMm'],worst[part][side]['patchDepthMm']),worstTime=worst['t'],worstFrame=worst['frame'],intervals=[[g[0]['t'],g[-1]['t'],len(g)] for g in seq])
    return ans
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('capture',type=Path);ap.add_argument('report',type=Path);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--from-frame',type=float,default=0);ap.add_argument('--to-frame',type=float,default=1000);ap.add_argument('--detail',action='store_true');q=ap.parse_args()
    m,ts,z,ix=dat(q.capture);ii=np.flatnonzero((ts/m['step']>=q.from_frame-1e-6)&(ts/m['step']<=q.to_frame+1e-6));assert len(ii)
    if q.workers==1:
        init(q.capture,q.detail);rows=list(map(run,ii))
    else:
        with F.ProcessPoolExecutor(max_workers=q.workers,initializer=init,initargs=(q.capture,q.detail)) as ex:rows=list(ex.map(run,ii,chunksize=4))
    cal=read(CALIB);zones=cal['regions'];names=cal['regionNames']
    coverage={'sourceFaces':len(zones),'leftFaces':sum(z<5 for z in zones),'rightFaces':sum(z>=5 for z in zones),'trianglesByRegion':{n:zones.count(i) for i,n in enumerate(names)},'calibrationSha256':sha(CALIB),'referenceMaskComparison':cal['restCalibration']}
    out={'coverage':coverage,'sourceSha256':m['manifest'],'captureSha256':sha(q.capture/'capture.bin'),'auditSha256':sha(Path(__file__)),'method':'Absolute check, every posed triangle/vertex of both skirt and ribbon vs all calibrated real knee, shank, ankle, foot and toe triangles. Calibration indices checked byte-for-byte against the rendered body. All ray intersections along garment and skin edges with 0.05mm endpoint rejection. Whole 108820-triangle Body+Face occupancy and nearest outward normal, 3 subsamples. Additional barycentric grid on intersecting faces with nominal 2.5mm spacing, capped at 40 subdivisions. Units mm.','samples':len(rows),'summary':summarize(rows),'rows':rows};q.report.write_text(json.dumps(out,separators=(',',':')),encoding='utf8');print(json.dumps(out['summary']))
if __name__=='__main__':main()