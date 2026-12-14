"""Guard temporal stability and seam/edge strain of the added garment correction.

py -3.12 visual-quality.py WORK_DIR REPORT.json [--candidate file.f32] [--partial]
The body moves in the reference; first/second differences here are taken on the *extra*
corrective displacement in world metres. Their units are mm per captured frame and
mm per frame squared, not physical velocity or acceleration of the fabric.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def magn(x):return np.sqrt(np.einsum('ij,ij->i',x,x))
def rnd(x):return round(float(x),3)
def measure(d,out,candidate,partial):
    meta=json.loads((d/'meta.json').read_text());F=meta['frameCount'];N=meta['N']
    original=np.memmap(d/'cloth.f32','<f4','r',shape=(F,N,3));corrected=np.memmap(candidate,'<f4','r',shape=original.shape)
    z=np.load(d/'topology.npz');r=z['rest'];region=z['region'];t=z['triangles'].astype('i4')
    # Keep actual indexed render edges (including possible duplicates across authored UV seams).
    edges=np.unique(np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
    e0,e1=edges.T
    # These coordinates only identify UV dupes within the same mesh/material part.
    anchor=np.empty(N,np.int32);labels=[];o=0
    for node in meta['nodes']:
        count=len(node['vertices']);_,first,inverse=np.unique(np.rint(r[o:o+count]*100000).astype(np.int32),axis=0,return_index=True,return_inverse=True)
        anchor[o:o+count]=o+first[inverse];labels.extend([(node['name'],j) for j in node['vertices']]);o+=count
    seams=np.flatnonzero(anchor!=np.arange(N));frames=list(range(F))
    if partial:frames=sorted(map(int,json.loads((d/'solve-progress.json').read_text())['frames']))
    frameSet=set(frames)
    byName={int(i):n for i,n in enumerate(meta['regions'])}
    aggregate={};report=[];temporals={};largest={};baseArea=edges.shape[0]
    for k in ['firstMm','secondMm','addedEdgeMm','stretch','compression','seamMm']:largest[k]=[]
    def peak(kind,f,worst):
        largest[kind].append(dict(frame=f,**worst));largest[kind].sort(key=lambda q:-q['value'])
        largest[kind][:]=largest[kind][:12]
    def ranges(mask,values):
        valid=values[mask]
        if not len(valid):return dict(n=0,max=0,p95=0,over20mm=0,over50mm=0),None
        im=np.flatnonzero(mask)[int(valid.argmax())]
        return dict(n=len(valid),max=rnd(valid.max()),p95=rnd(np.quantile(valid,.95)),over20mm=int((valid>20).sum()),over50mm=int((valid>50).sum())),im
    def identify(i):
        name,local=labels[i];return dict(index=int(i),mesh=name,sourceVertex=local,region=byName[int(region[i])])
    for f in frames:
        base=original[f];new=corrected[f];delta=new-base;D=magn(delta);on=D>.001;row={'f':f,'over1mm':int(on.sum()),'peakOffsetMm':rnd(D.max()*1000)}
        if not np.isfinite(delta).all():raise ValueError('Non-finite candidate at frame '+str(f))
        def timeStat(key,val,sel):
            stats,i=ranges(sel,val);row[key]=stats
            if i is not None:
                peak(key,f,dict(value=rnd(val[i]),**identify(i)))
                accum=aggregate.setdefault(key,{'n':0,'over20mm':0,'over50mm':0,'framesOver20mm':0})
                for k in ['n','over20mm','over50mm']:accum[k]+=stats[k]
                accum['framesOver20mm']+=int(stats['over20mm']>0)
                for cat,label in byName.items():
                    c=(region==cat)&sel
                    if not c.any():continue
                    a=temporals.setdefault(key+':'+label,{'max':0,'frame':0,'verticesOver20mm':0});mx=rnd(np.max(val[c]))
                    if mx>a['max']:a.update(max=mx,frame=f)
                    a['verticesOver20mm']+=int(np.sum((val>20)&c))
        if f-1 in frameSet:
            prev=corrected[f-1]-original[f-1];v1=delta-prev;s1=on|(magn(prev)>.001)
            timeStat('firstMm',magn(v1)*1000,s1)
            if f-2 in frameSet:
                prev2=corrected[f-2]-original[f-2];s2=s1|(magn(prev2)>.001);timeStat('secondMm',magn(v1-(prev-prev2))*1000,s2)
        bl=magn(base[e0]-base[e1]);nl=magn(new[e0]-new[e1]);sub=((D[e0]>.001)|(D[e1]>.001))&(bl>=.001)
        if sub.any():
            ind=np.flatnonzero(sub);L=nl[ind]/bl[ind];A=(nl[ind]-bl[ind])*1000
            row['edges']={'measured':len(ind),'over150pctAnd2mm':int(((L>1.5)&(A>2)).sum()),'under67pctAnd2mm':int(((L<2/3)&(A< -2)).sum()),'stretchP95':rnd(np.quantile(L,.95)),'stretchP99':rnd(np.quantile(L,.99)), 'lowestRatio':rnd(L.min()),'highestRatio':rnd(L.max()),'largestAddedLengthMm':rnd(A.max()),'largestLostLengthMm':rnd(-A.min())}
            for key,ix,v in [('stretch',L.argmax(),L.max()),('compression',L.argmin(),1-L.min()),('addedEdgeMm',A.argmax(),A.max())]:
                i=ind[ix];peak(key,f,dict(value=rnd(v),baseEdgeMm=rnd(bl[i]*1000),newEdgeMm=rnd(nl[i]*1000),first=identify(e0[i]),second=identify(e1[i])))
            ae=aggregate.setdefault('edge',{'tested':0,'over150pctAnd2mm':0,'under67pctAnd2mm':0})
            ae['tested']+=len(ind)
            for k in ['over150pctAnd2mm','under67pctAnd2mm']:ae[k]+=row['edges'][k]
        if len(seams):
            # Subtract the source separation vector. Existing opening and layering are untouched.
            sep=magn(delta[seams]-delta[anchor[seams]])*1000;i=sep.argmax();row['seamDeltaPeakMm']=rnd(sep[i])
            peak('seamMm',f,dict(value=rnd(sep[i]),**identify(seams[i])))
        report.append(row)
    with candidate.open('rb') as ff:sha=hashlib.file_digest(ff,'sha256').hexdigest()
    obj=dict(candidateSha256=sha,frames=len(report),frameTime=meta['frameTime'],timestep='source frames, first difference backward and second difference centered on the previous frame; reported ID is end frame',activeThresholdMm=1,minBaselineEdgeMm=1,edgeCountIncludingUvDuplicates=int(baseArea),sameMeshDuplicatePairs=int(len(seams)),criteria='Strain counts use both ratio and an absolute 2 mm length change. Time metrics include only vertices displaced over 1 mm in one of the contributing frames. All values are descriptive, not contact tests.',total=aggregate,regions=temporals,largest=largest,perFrame=report)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(obj,separators=(',',':')),encoding='utf8')
    print(json.dumps(dict(frames=len(report),largest={k:v[0] if v else {} for k,v in largest.items()},total=aggregate)))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('work',type=Path);a.add_argument('out',type=Path);a.add_argument('--candidate',type=Path);a.add_argument('--partial',action='store_true');args=a.parse_args()
    measure(args.work,args.out,args.candidate or args.work/'repaired.f32',args.partial)
