"""Compare every time-matched region with BOTH prior modes, including the 11.60/11.97 s
frames and all remaining frames. JSON stores summary and CSV stores each of 2,235 rows.
Usage: py compare-repair.py baseline/raw-dense.json baseline/finished-dense.json after.json outdir
"""
import csv,json,collections,argparse
from pathlib import Path
from statistics import mean
METRICS=['maxMm','over2mm','p95Mm','denseMaxMm','denseOver2mm','edges']
MM={'maxMm','p95Mm','denseMaxMm'}
FOCUS=[195,297,348,359]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def parse(rows):
    ids=[r['f'] for r in rows]
    if sorted(ids)!=list(range(745)) or len(set(ids))!=len(ids):raise ValueError('Expected all 745 unique source frames')
    return {r['f']:r['regions'] for r in rows}
def make(baselines,after,out):
    a=read(after);ax=parse(a['frames']);regs=a['regionOrder'];step=a['frameTime'];out.mkdir(exist_ok=True,parents=True)
    summary={'after':a['mode'],'measuredFrameCount':len(ax),'zeroBasedFrameTime':step,'sampleCounts':a['sampleCounts'],'denseVertexCounts':a['denseVertexCounts'],'edgeCounts':a['edgeCounts'],
             'frameTimeSeconds':step,'maximumDepthToleranceMm':1,'notes':'Each region in every frame compared at identical animation time. Report both any positive difference at 0.01 mm output resolution and depth increases above 1 mm. Edge counts use strict increase (1 edge or more). Distinct intersecting edges are not necessarily distinct holes; deeper/wider can change independently. No cloth self-contact or sub-frame tests.', 'against':{}}
    same=set(a.get('bitIdenticalToFinishedFrames',[]))
    if 'bitIdenticalToFinishedFrames' in a:
        summary['byteComparisonToOldFinish']={'identicalFrames':len(same),'differentFrames':sorted(set(ax)-same),'checked':'Full captured audit and render positions, joint and world matrices. The same topology, rest skin and weights are required before comparison.'}
    csvrows={(f,r):{'frame0':f,'seconds':round(f*step,6),'region':r,**({'geometryIdenticalToOldFinish':int(f in same)} if 'bitIdenticalToFinishedFrames' in a else {}),**{'after_'+m:ax[f][r][m] for m in METRICS}} for f in sorted(ax) for r in regs}
    for label,path in baselines.items():
        b=read(path);bx=parse(b['frames'])
        for k in ['regionOrder','sampleCounts','denseVertexCounts','edgeCounts','faceCounts','skinTriangles','topologySha256','frameTime']:
            if a[k]!=b[k]:raise ValueError('Incompatible audit topology/time in '+k)
        for k in ['motion/feitian.bin','garment/transfer.bin','physics/positions.i16.bin']:
            if a['inputs'][k]!=b['inputs'][k]:raise ValueError('Incompatible animation/garment/cache '+k)
        stat={};others=set();any_mm=set();any_edge=set();any_density=set()
        for r in regs:
            rr={}; stat[r]=rr
            for m in METRICS:
                deltas=[]
                for f in sorted(ax):
                    base=bx[f][r][m];val=ax[f][r][m];delta=round(val-base,2) if m in MM else int(val-base)
                    csvrows[f,r][label+'_'+m]=base;csvrows[f,r]['delta_'+label+'_'+m]=delta;deltas.append((f,delta))
                worse=[f for f,v in deltas if v>0];better=[f for f,v in deltas if v<0];peak=max(deltas,key=lambda e:e[1]);old=[bx[f][r][m] for f in ax];new=[ax[f][r][m] for f in ax]
                info={'worseFrames':len(worse),'equalFrames':len(ax)-len(worse)-len(better),'improvedFrames':len(better),'meanChange':round(mean(v for _,v in deltas),3),'maxBefore':max(old),'maxAfter':max(new)}
                if worse:info['largestIncrease']={'frame0':peak[0],'seconds':round(step*peak[0],6),'delta':peak[1],'before':bx[peak[0]][r][m],'after':ax[peak[0]][r][m]}
                if m in MM:
                    tolerance=[f for f,v in deltas if v>1]
                    info.update(worseOver1mmFrames=len(tolerance),worseOver1mmFrameIds=tolerance)
                    if m in {'maxMm','denseMaxMm'}:any_mm.update(tolerance)
                elif m=='edges':
                    info['worseFrameIds']=worse;any_edge.update(worse)
                elif m in {'over2mm','denseOver2mm'}:
                    info['totalBefore']=sum(old);info['totalAfter']=sum(new);any_density.update(worse)
                rr[m]=info
            rr['over2mmFramesBefore']=sum(bx[f][r]['maxMm']>2 for f in bx);rr['over2mmFramesAfter']=sum(ax[f][r]['maxMm']>2 for f in ax)
            rr['anyEdgeFramesBefore']=sum(bx[f][r]['edges']>0 for f in bx);rr['anyEdgeFramesAfter']=sum(ax[f][r]['edges']>0 for f in ax)
        unique=any_mm|any_edge|any_density
        summary['against'][label]={'regions':stat,'distinctFramesWithIncreasedSampleOrDensePeakAbove1mm':len(any_mm),'distinctFramesWithMoreCrossingEdges':len(any_edge),'distinctFramesWithMoreVerticesOver2mm':len(any_density),'framesWithAnyOfTheseRegressions':sorted(unique),'regressionsOutsideTwoTargetFrames':sorted(unique-{348,359}),
        'focus':{str(f):{'time':round(f*step,6),'before':bx[f],'after':ax[f]} for f in FOCUS}}
    # Distinguish deterioration introduced by this patch from a defect already in the previous finish.
    tracked={'maxMm':1.,'denseMaxMm':1.,'over2mm':0,'denseOver2mm':0,'edges':0}
    provenance={}
    for m,lim in tracked.items():
        inherited=set();introduced=set();remains=set()
        for (f,r),row in csvrows.items():
            if row['delta_raw_'+m]<=lim:continue
            remains.add(f)
            if row['finished_'+m]-row['raw_'+m]>lim:inherited.add(f)
            else:introduced.add(f)
        provenance[m]={'aboveRawFrames':sorted(remains),'alsoAboveRawInOldFinish':sorted(inherited),'aboveRawOnlyAfterRepair':sorted(introduced)}
    summary['rawRegressionProvenance']=provenance
    (out/'frame-regression-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'frames-before-after.csv').open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(next(iter(csvrows.values()))));w.writeheader();w.writerows(csvrows.values())
    print(json.dumps({m:{k:s[k] for k in ['distinctFramesWithIncreasedSampleOrDensePeakAbove1mm','distinctFramesWithMoreCrossingEdges','distinctFramesWithMoreVerticesOver2mm']} for m,s in summary['against'].items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['raw','finished','after','output']:p.add_argument(arg,type=Path)
    a=p.parse_args();make({'raw':a.raw,'finished':a.finished},a.after,a.output)
