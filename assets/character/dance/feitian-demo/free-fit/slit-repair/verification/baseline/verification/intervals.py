"""Split the measured playback, in chronological order, into intervals of observed contact."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
r=json.loads((base/'contact.json').read_text(encoding='utf8'));result={}
def active(q):return q['garmentEdges']+q['skinEdges']>0 or q['maxDepthMm']>.01
for scope,points in [('native',[q for q in r['frames'] if abs(q['frame']-round(q['frame']))<1e-5]),('allMeasured',r['frames'])]:
    result[scope]={}
    for mat in ('skirtThigh','ribbonArm'):
        result[scope][mat]={}
        for side in ('left','right'):
            ranges=[];start=None
            for row in points:
                hit=row[mat][side]
                if active(hit):
                    if start is None:start=dict(fromS=row['t'],toS=row['t'],sampleCount=0,maxMm=0.)
                    start['toS']=row['t'];start['sampleCount']+=1
                    z=max(hit['maxDepthMm'],hit.get('patchDepthMm',0.))
                    if z>=start['maxMm']:start.update(maxMm=z,maxTimeS=row['t'])
                elif start is not None:ranges.append(start);start=None
            if start is not None:ranges.append(start)
            result[scope][mat][side]=ranges
out={'cacheSha256':r['sourceSha256']['physics/positions.i16.bin'],'method':'Intervals join consecutive measured samples with crossed garment/skin edges or an inward garment vertex (>0.01 mm). Instantaneous sampled boundaries do not describe continuous-time contact start/end. maxMm is maximum of vertex and interior-patch depth.','intervals':result};(base/'contact-intervals.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result['allMeasured'],separators=(',',':')))
