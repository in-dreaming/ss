"""Verify the published full dance, high-kick, waist and changed-skin comparisons."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hits(x):return x['garmentEdges']+x['skinEdges']>0 or max(x['maxDepthMm'],x.get('patchDepthMm',0))>.01
def peak(x):return max(x['maxDepthMm'],x.get('patchDepthMm',0))
def near(rows,t):return min(rows,key=lambda r:abs(r['t']-t))
def run(write):
    snapshot=ROOT/'calf-repair/baseline';contact=snapshot/'verification/contact.json' if snapshot.is_dir() else ROOT/'verification/contact.json'
    subprocess.run([sys.executable,str(ROOT/'verification/check.py'),str(contact),'--expect-clear-turn',*(['--source-overlay',str(snapshot)] if snapshot.is_dir() else [])],check=True)
    all_=read(contact);src=all_['sourceSha256'];before=read(HERE/'baseline/verification/contact.json');frames=all_['frames'];base=before['frames']
    assert [r['t'] for r in frames]==[r['t'] for r in base] and len(frames)==1513
    counts={}
    for scope,size in [('full',1513),('kick',255),('exact',3)]:
        d=read(HERE/(scope+'-comparison.json'))
        q=all_ if scope=='full' else read(HERE/(scope+'-contact.json'))
        assert q['sourceSha256']==src
        r=q.get('frames',q.get('rows'));assert len(r)==d['sampleCount']==size
        assert d['skinningAndArmsChange']['max']==d['ribbonChangeMm']['max']==d['belt']['maxDisplacementMm']['max']==0
        assert d['belt']['baselineSha256']==d['belt']['candidateSha256'] and d['belt']['vertices']==1154
        c=d['contactChanges'];counts[scope]={}
        for part,sides in c.items():
            counts[scope][part]={}
            for side,row in sides.items():
                assert row['newlyContactingSamples']==row['depthWorseSamplesTolerance01mm']==0
                if part=='skirtThigh':assert row['candidateContactSamples']==0 and not any(hits(t[part][side]) for t in r)
                if part=='ribbonArm':assert row['maxWindingChangeDeg']==0
                counts[scope][part][side]=[row['previousContactSamples'],row['candidateContactSamples']]
    oldexact=read(HERE/'baseline/exact.json')['rows'];ex=read(HERE/'exact-contact.json')['rows']
    f=[dict(t=r['t'],beforeDepthMm=peak(o['skirtThigh']['right']),afterDepthMm=peak(r['skirtThigh']['right']),afterVertexClearanceMm=r['skirtThigh']['right']['minVertexClearanceMm']) for o,r in zip(oldexact,ex) if r['t']>14.5]
    assert [r['t'] for r in f]==[14.599854,14.6] and all(r['beforeDepthMm']>70 and r['afterDepthMm']==0 for r in f)
    s=read(HERE/'self-contact.json');b=read(HERE/'belt-gap.json');skin=read(HERE/'other-body.json');assert [x['t'] for x in s]==[x['t'] for x in frames] and b['poses']==1513
    assert b['sourceSha256']==skin['sourceSha256']==src
    worse=[r for r in s if r['newPairs']>r['oldPairs']];introduced=[r for r in s if r['newPairs'] and not r['oldPairs']]
    cut=lambda rows:[dict(t=v['t'],beforePairs=v['oldPairs'],afterPairs=v['newPairs']) for v in rows]
    inputs=[contact,contact.with_name('contact-intervals.json'),*[HERE/f for f in ('full-comparison.json','kick-comparison.json','exact-comparison.json','kick-contact.json','exact-contact.json','belt-gap.json','other-body.json','other-body-exact.json','self-contact.json','self-segments.json','self-details.py','check-delta.py','delta.py','gather.cjs','belt-gap.py','other-skin.py','self-skin.py')]]
    data=dict(sourceSha256=src,resultFilesSha256={str(p.relative_to(ROOT)).replace(chr(92),'/'):sha(p) for p in inputs},countsBeforeAfter=counts,rightThighFocus=f,skirtToSelf=dict(samples=len(s),beforeContactPoses=sum(x['oldPairs']>0 for x in s),afterContactPoses=sum(x['newPairs']>0 for x in s),maxBefore=max(x['oldPairs'] for x in s),maxAfter=max(x['newPairs'] for x in s),worseCount=len(worse),worse=cut(worse),newWhereClean=cut(introduced),focus=cut([near(s,14.599854)])[0]),renderedBelt=read(HERE/'full-comparison.json')['belt'],skirtTopToBelt={k:v for k,v in b.items() if k not in ('rows','method','sourceSha256','baselineSourceSha256')},otherBody=skin['summary'])
    remote=[dict(x['excludingAdjacentSewnWaist'],t=x['t']) for x in s]
    data['skirtToSelf']['excludingAdjacentSewnWaist']={'beforeContactPoses':sum(x['oldPairs']>0 for x in remote),'afterContactPoses':sum(x['newPairs']>0 for x in remote),'maxBefore':max(x['oldPairs'] for x in remote),'maxAfter':max(x['newPairs'] for x in remote),'worse':cut([x for x in remote if x['newPairs']>x['oldPairs']]),'newWhereClean':cut([x for x in remote if x['newPairs'] and not x['oldPairs']]),'focus':cut([near(remote,14.599854)])[0]}
    segments=read(HERE/'self-segments.json');assert segments['sourceSha256']==src
    data['skirtToSelf']['newCrossingsOutsideReleaseWindow']=segments['outsideKick']
    target=HERE/'summary.json'
    if write:target.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    else:assert read(target)==data,'Summary or inputs differ; reconcile the evidence before updating.'
    print('Verified 1,513 full dance poses, 255 high-kick/reference poses, both samples near 14.60 s and the exact before/after waist meshes.')
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write-summary',action='store_true');run(p.parse_args().write_summary)