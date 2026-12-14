"""Extra test for all render edges touching the feathered repair support which the main audit excludes."""
import argparse,collections,json,os,struct,importlib.util
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np,open3d as o3
from measure import load
def run(d,skin,out):
    m=json.loads((d/'meta.json').read_text());F=m['frames'];E=np.asarray(m['pairs']).reshape(-1,2);T=np.asarray(m['transition']);C=m['count'];M,frames,sets,tri,sizes,data=load(skin)
    if frames!=list(range(m['frameCount'])):raise RuntimeError('Incomplete skeleton clip')
    coords={q:np.fromfile(d/(q+'.bin'),'<f4').reshape(len(F),C,3) for q in ['finished','repaired']};rows=[];ten=o3.core.Tensor
    spec=importlib.util.spec_from_file_location('main_audit',Path(__file__).with_name('compare-repair-measure.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    body=Path(__file__).resolve().parents[3]/'body/metahuman_hanfu/hanfu-dancer.glb'
    with body.open('rb') as fp:
        fp.seek(12);n,_=struct.unpack('<II',fp.read(8));gltf=json.loads(fp.read(n))
    taglist=[audit.segment(gltf['nodes'][j]['name']) for j in gltf['skins'][0]['joints']];joint=np.concatenate([m[2] for m in sets]);weight=np.concatenate([m[1] for m in sets])
    def classify(primitive,uv):
        bins=collections.defaultdict(float)
        for vi,bary in zip(tri[primitive],[1-uv.sum(),*uv]):
            for k,wt in zip(joint[vi],weight[vi]):bins[taglist[k]]+=float(wt*bary)
        return max(bins,key=bins.get)
    vertexLabels=[(p['name'],i) for p in m.get('parts',[]) for i in p['ids']]
    for i,f in enumerate(F):
        raw=data[f];blocks=np.split(raw,np.cumsum(sizes)[:-1]);J=blocks[0].reshape(M['joints'],4,4);W=blocks[1].reshape(-1,4,4);V=[]
        for mi,(h,w,j,_) in enumerate(sets):
            v=np.zeros((len(h),4),np.float32)
            for k in range(4):v+=w[:,k,None]*np.einsum('ij,ijk->ik',h,J[j[:,k]])
            V.append((v@W[mi])[:,:3])
        sc=o3.t.geometry.RaycastingScene(nthreads=1);sc.add_triangles(ten(np.ascontiguousarray(np.concatenate(V))),ten(tri));row={'frame0':f}
        for q in coords:
            v=coords[q][i];P=v[T];cp=sc.compute_closest_points(ten(P),nthreads=1);ds=P-cp['points'].numpy();norm=np.linalg.norm(ds,axis=1);ins=(np.einsum('ij,ij->i',ds,cp['primitive_normals'].numpy())<0)&(norm>.00001);depth=np.zeros(len(T))
            if ins.any():depth[ins]=norm[ins]*(sc.compute_occupancy(ten(P[ins]),nthreads=1,nsamples=3).numpy()>.5)*1000
            a,b=v[E[:,0]],v[E[:,1]];z=b-a;length=np.linalg.norm(z,axis=1);ray=sc.cast_rays(ten(np.ascontiguousarray(np.c_[a,z/np.maximum(1e-8,length[:,None])])),nthreads=1);cast=ray['t_hit'].numpy()
            hit=(length>.00025)&(cast>.0001)&(cast<length-.0001)
            row[q]={'maxMm':round(float(depth.max()),2),'over2mm':int((depth>2).sum()),'edges':int(hit.sum())}
            if q=='finished':oldhit,olddepth=hit,depth
            else:
                row['newlyCrossingEdgeIds']=np.flatnonzero(hit&~oldhit).tolist();row['resolvedCrossingEdgeIds']=np.flatnonzero(oldhit&~hit).tolist()
                row['newCrossingDetails']=[{'edgeId':eid,'partAndOriginalVertexIds':[vertexLabels[z] for z in E[eid]] if vertexLabels else [],'skin':classify(ray['primitive_ids'].numpy()[eid],ray['primitive_uvs'].numpy()[eid])} for eid in row['newlyCrossingEdgeIds']]
                row['verticesDeepenedOver1mm']=int((depth-olddepth>1.).sum());row['largestSameVertexIncreaseMm']=round(float(np.maximum(0,depth-olddepth).max()),2)
        row['differentEndpointCount']=int((coords['finished'][i].view('u4')!=coords['repaired'][i].view('u4')).any(axis=1).sum());rows.append(row)
    summary={k:{'increasedFrames':[r['frame0'] for r in rows if round(r['repaired'][k]-r['finished'][k],2)>(1 if k=='maxMm' else 0)],'oldPeak':max(r['finished'][k] for r in rows),'newPeak':max(r['repaired'][k] for r in rows)} for k in ['edges','maxMm','over2mm']}
    summary.update(newlyCrossingEdgesAcrossFrames=sum(len(r['newlyCrossingEdgeIds']) for r in rows),resolvedCrossingEdgesAcrossFrames=sum(len(r['resolvedCrossingEdgeIds']) for r in rows),deepenedVertexFramesOver1mm=sum(r['verticesDeepenedOver1mm'] for r in rows))
    res={'transitionVertices':len(T),'edgesWithUnlabelledOrDifferentRegionEndpoint':len(E),'sparseCacheFramesWithoutAnyResidual':m['frameCount']-len(F),'manifestHash':m['manifestHash'],'note':'Re-captured at all integer frames with a non-empty sparse residual. Edges cover the outer support boundary too. Other integer frames have no offsets by manifest. No claims about unmeasured subframes.','summary':summary,'frames':rows}
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(res,separators=(',',':')),encoding='utf8');print(summary)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('capture',type=Path);a.add_argument('posed_skin',type=Path);a.add_argument('output',type=Path);p=a.parse_args();run(p.capture,p.posed_skin,p.output)
