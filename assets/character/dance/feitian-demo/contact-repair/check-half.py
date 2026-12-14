"""Fold between-key probes into regular all-frame QA. No interpolation of the body surfaces."""
from pathlib import Path
import json,sys
import open3d as o3,numpy as np
ten=o3.core.Tensor
d=Path(sys.argv[1]);top=np.load(Path(sys.argv[2])/'topology.npz');out=Path(sys.argv[3]);m=json.loads((d/'frames.json').read_text());region=top['region'];tr=top['triangles'];st=np.fromfile(d/'skin-tri.bin',dtype='<u4').reshape(-1,3)
edges=np.unique(np.sort(np.concatenate((tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]])),axis=1),axis=0);edges=edges[(region[edges[:,0]]!=0)&(region[edges[:,1]]==region[edges[:,0]])];edges=edges[edges[:,0]!=edges[:,1]]
def get(key,f):
    name=str(f).removesuffix('.0')
    return np.fromfile(d/f'{key}-{name}.bin','<f4').reshape(-1,3)
res={}
for f in m['frames']:
    skin=get('skin',f);sc=o3.t.geometry.RaycastingScene(nthreads=3);sc.add_triangles(ten(skin),ten(st));a={}
    for key in ['previous','candidate']:
        v=get(key,f);sample=sc.compute_closest_points(ten(v),nthreads=3);dif=v-sample['points'].numpy();s=np.einsum('ij,ij->i',dif,sample['primitive_normals'].numpy())<0.;s&=np.linalg.norm(dif,axis=1)>.00001
        oc=np.zeros(len(v),bool)
        if np.any(s):oc[s]=sc.compute_occupancy(ten(np.ascontiguousarray(v[s])),nthreads=3,nsamples=3).numpy()>.5
        depth=np.linalg.norm(dif,axis=1)*1000*oc
        e0,e1=edges.T;vec=v[e1]-v[e0];le=np.linalg.norm(vec,axis=1);ray=np.ascontiguousarray(np.column_stack((v[e0],vec/np.maximum(le[:,None],1e-9))))
        hit=sc.cast_rays(ten(ray),nthreads=3)['t_hit'].numpy();bad=(hit>.0001)&(hit<le-.0001)&(le>.00025);reg=region[e0]
        a[key]={name:dict(maxMm=round(float(np.max(depth[region==r])),3),verticesOver2mm=int(np.sum(depth[region==r]>2)),edges=int(np.sum(bad[reg==r]))) for r,name in enumerate(['','band','leftSleeve','rightSleeve']) if r}
    res[str(f)]=a
summary={};regress=[]
for r in ['band','leftSleeve','rightSleeve']:
    summary[r]={name:{k:0 for k in ['edges','maxMm','verticesOver2mm']} for name in ['previous','candidate']}
    for f,row in res.items():
        for name in ['previous','candidate']:
            a=summary[r][name];v=row[name][r];a['maxMm']=max(a['maxMm'],v['maxMm']);a['edges']+=v['edges'];a['verticesOver2mm']+=v['verticesOver2mm']
        a,b=row['previous'][r],row['candidate'][r]
        if b['edges']>a['edges'] or b['verticesOver2mm']>a['verticesOver2mm'] or b['maxMm']>a['maxMm']+.05:regress.append({'frame':f,'region':r,'previous':a,'candidate':b})
tested=m.get('tested',m['frames']);same=m.get('identical',[]);assert set(tested)==set(same)|set(m['frames']) and set(same).isdisjoint(m['frames'])
obj=dict(testedTimes=len(tested),changedTimes=len(res),unchangedTimes=len(same),unchangedFrameIndices=same,allChangesSummary=summary,regressedFrameRegions=regress,frames=res,frameTime=m['frameTime'],sha=m['sha'],method='Compared all selected render positions byte for byte at every tested time. For changed poses, measured all labelled render vertices and all selected same-label edges against the actual continuous animation and skin. A depth requires three-ray occupancy and an inward nearest normal. Edge hits exclude 0.1 mm endpoint margins. Summary totals cover changed times only. A regression increases an edge/vertex count or adds more than 0.05 mm to worst depth.')
out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(obj,indent=2),encoding='utf8')
print(json.dumps(dict(tested=len(tested),unchanged=len(same),changed=len(res),regress=len(regress),summary=summary)))
