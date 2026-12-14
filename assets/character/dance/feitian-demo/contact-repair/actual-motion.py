"""Compare garment motion on exactly the same time/vertex pairs, in fitted world metres."""
from pathlib import Path
import argparse,json,hashlib,numpy as np

def run(work,candidate,output,window,threshold_mm=.1,subframes=None,knots=None):
    meta=json.loads((work/'meta.json').read_text());F,N=meta['frameCount'],meta['N'];shape=(F,N,3)
    old=np.memmap(work/'cloth.f32','<f4','r',shape=shape);new=np.memmap(candidate,'<f4','r',shape=shape)
    sampleTimes=np.arange(F);sampleStep=1.;extraRanges=[]
    if subframes:
        # A uniform quarter-frame series is required for these finite differences.
        # The exact UI times in this capture can be nonuniform; those retain separate contact checks.
        allTimes=np.asarray(json.loads((subframes/'frames.json').read_text()));ix=np.where(np.abs(4*allTimes-np.rint(4*allTimes))<1e-6)[0]
        sampleTimes=allTimes[ix];sampleStep=.25
        if len(ix)<3 or not np.allclose(np.diff(sampleTimes),sampleStep):raise ValueError('Expected a contiguous quarter-frame segment')
        F=len(ix);p0=np.memmap(subframes/'cloth.f32','<f4','r',shape=(len(allTimes),N,3));q=p0.copy()
        if knots:
            with np.load(knots) as k:kt=k['frames'];kd=np.rint(k['offsets']/.000025)*.000025
        else:kt=np.empty(0);kd=[]
        for i,f in enumerate(allTimes):
            l=int(np.floor(f));r=min(len(old)-1,l+1);u=f-l;delta=lambda k:np.rint((new[k]-old[k])/.000025)*.000025
            q[i]+=(1-u)*delta(l)+u*delta(r)
            keys=np.flatnonzero((kt>l)&(kt<r));ts=np.r_[l,kt[keys],r]
            if u and len(keys):
                j=np.searchsorted(ts,f,side='right')-1;z=(f-ts[j])/(ts[j+1]-ts[j])
                if j>0:q[i]+=(1-z)*kd[keys[j-1]]
                if j<len(keys):q[i]+=z*kd[keys[j]]
        for j in np.setdiff1d(np.arange(len(allTimes)),ix):
            slot=np.searchsorted(sampleTimes,allTimes[j])
            for k in [ix[slot-1],ix[slot]]:
                a,b=sorted([int(j),int(k)]);extraRanges.append((float(allTimes[a]),float(allTimes[b]),p0[b]-p0[a],q[b]-q[a]))
        old,new=p0[ix],q[ix]
    region=np.load(work/'topology.npz')['region'];labels=meta['regions']
    def length(q):return np.linalg.norm(q,axis=1)*1000
    touched=[i for i in range(F) if np.any(new[i]!=old[i])]
    if window:
        s=np.where((sampleTimes>=window[0])&(sampleTimes<=window[1]))[0];lo,hi=s[0],s[-1]
    elif touched:lo=max(0,min(touched)-2);hi=min(F-1,max(touched)+2)
    else:lo,hi=0,F-1
    if not 0<=lo<=hi<F:raise ValueError('Expected an inclusive source-frame interval')
    blocks={};rows=[];peaks={}
    def stat(x):
        if not len(x):return None
        return {k:round(float(v),3) for k,v in zip(['p50','p95','p99','p999','max'],np.percentile(x,[50,95,99,99.9,100]))}
    def pair(pair):
        a,b=pair[:,0],pair[:,1];v=b-a
        return {'pairs':len(a),'old':stat(a),'repaired':stat(b),'repairedMinusOld':stat(v),
                'increaseOver5mm':int(np.sum(v>5)),'decreaseOver5mm':int(np.sum(v< -5)),'increaseOver20mm':int(np.sum(v>20)),'decreaseOver20mm':int(np.sum(v< -20))}
    for f in range(lo+1,hi+1):
        frame=float(sampleTimes[f]);row={'endFrame':frame};cur=length(new[f]-old[f])>threshold_mm;prev=length(new[f-1]-old[f-1])>threshold_mm
        checks=[('stepMm',old[f]-old[f-1],new[f]-new[f-1],cur|prev)]
        if f>=lo+2:
            older=length(new[f-2]-old[f-2])>threshold_mm
            checks.append(('secondMm',old[f]-2*old[f-1]+old[f-2],new[f]-2*new[f-1]+new[f-2],cur|prev|older))
        for name,o,n,u in checks:
            obs=np.column_stack((length(o),length(n)));row[name]={}
            for reg in [-1,0,1,2,3]:
                group='all' if reg==-1 else labels[reg];whole=np.ones(N,bool) if reg==-1 else region==reg
                for scope,mask in [('allVertices',whole),('changedVertices',whole&u)]:
                    part=obs[mask]
                    if not len(part):continue
                    key=name+'/'+scope+'/'+group;blocks.setdefault(key,[]).append(part)
                    if scope=='changedVertices' and reg!=-1:
                        row[name][group]=pair(part);id=np.flatnonzero(mask);v=part[:,1]-part[:,0];j=v.argmax()
                        if key not in peaks or peaks[key]['increaseMm']<v[j]:
                            peaks[key]=dict(increaseMm=float(v[j]),frame=frame,index=int(id[j]),previousMm=float(part[j,0]),repairedMm=float(part[j,1]))
        rows.append(row)
    with candidate.open('rb') as fp:digest=hashlib.file_digest(fp,'sha256').hexdigest()
    summary={k:pair(np.concatenate(v)) for k,v in blocks.items()}
    extra=[{'from':a,'to':b,'durationSeconds':float((b-a)*meta['frameTime']),'actualStepMm':pair(np.column_stack((length(va),length(vb))))} for a,b,va,vb in extraRanges]
    output.write_text(json.dumps({'candidateSha256':digest,'windowInclusive':[float(sampleTimes[lo]),float(sampleTimes[hi])],'sourceFrameSeconds':meta['frameTime'],'sampleIntervalSeconds':meta['frameTime']*sampleStep,'regularSampleCount':int(hi-lo+1),'additionalNonuniformProbeSegments':extra,'touchedSampleFrames':sampleTimes[touched].tolist(),
        'method':'World-space motion of actual garment positions on identical frame/vertex pairs. stepMm uses a backward first difference, secondMm is a backward second difference. changedVertices selects any endpoint corrected by over the specified threshold. Percentiles pool pairs. Paired positive differences mean the repaired fabric moved farther at that sample. Body motion remains included.','changeThresholdMm':threshold_mm,'summary':summary,'largestPointwiseIncreases':peaks,'frames':rows},separators=(',',':')),encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k.endswith('/changedVertices/all')}))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('work',type=Path);a.add_argument('candidate',type=Path);a.add_argument('output',type=Path);a.add_argument('--window',nargs=2,type=int);a.add_argument('--threshold-mm',type=float,default=.1);a.add_argument('--subframes',type=Path);a.add_argument('--knots',type=Path);x=a.parse_args()
    run(x.work,x.candidate,x.output,x.window,x.threshold_mm,x.subframes,x.knots)
