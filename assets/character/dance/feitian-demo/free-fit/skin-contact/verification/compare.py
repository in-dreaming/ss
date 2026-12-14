"""Compare the entire rendered skirt and ribbon vs calves/feet at matching absolute times."""
import argparse,json
from pathlib import Path
def read(p):return json.loads(p.read_text(encoding='utf8'))
def active(x):return x['garmentEdges']+x['skinEdges']>0 or max(x['patchDepthMm'],x['vertexDepthMm'])>.01
def depth(x):return max(x['patchDepthMm'],x['vertexDepthMm'])
def seq(rows):
    groups=[];g=[]
    for r,flag in rows:
        if flag:g.append(r)
        elif g:groups.append(g);g=[]
    if g:groups.append(g)
    return [[v[0]['t'],v[-1]['t'],len(v)] for v in groups]
def compare(before,after):
    assert before['auditSha256']==after['auditSha256'] and before['method']==after['method'] and before['coverage']==after['coverage']
    assert before['samples']==after['samples'] and [x['t'] for x in before['rows']]==[x['t'] for x in after['rows']]
    out=dict(baselineSourceSha256=before['sourceSha256'],sourceSha256=after['sourceSha256'],baselineCaptureSha256=before['captureSha256'],captureSha256=after['captureSha256'],samples=after['samples'],summary={},focus={})
    for part in ('skirt','ribbon'):
        out['summary'][part]={};out['focus'][part]={}
        for side in ('left','right'):
            combos=[];focus=[]
            for bo,an in zip(before['rows'],after['rows']):
                o=bo[part][side];n=an[part][side];od=depth(o);nd=depth(n)
                combos.append((an,active(o),active(n),od,nd))
                if an['frame'] in [95,353,438,578,579] or an['t'] in [3.17,11.6,11.77,11.97,14.6]:focus.append(dict(frame=an['frame'],displayFrame=round(an['frame'])+1,t=an['t'],before=o,after=n))
            worst=max(combos,key=lambda c:c[4]-c[3]);wc=max(combos,key=lambda c:c[4])
            def flags(pred):return seq([(a,pred(o,n,od,nd)) for a,o,n,od,nd in combos])
            out['summary'][part][side]=dict(previousContactPoses=sum(o for _,o,_,_,_ in combos),contactPoses=sum(n for _,_,n,_,_ in combos),newContactPoses=sum(not o and n for _,o,n,_,_ in combos),resolvedPoses=sum(o and not n for _,o,n,_,_ in combos),newContactIntervals=flags(lambda o,n,od,nd:not o and n),remainingContactIntervals=flags(lambda o,n,od,nd:n),worseDepthOver01mm=flags(lambda o,n,od,nd:nd-od>.01),worseDepthOverHalfMm=flags(lambda o,n,od,nd:nd-od>.5),worstIncreaseMm=round(max(0,worst[4]-worst[3]),3),worstIncreaseSample=dict(t=worst[0]['t'],frame=worst[0]['frame'],before=worst[3],after=worst[4]),worstRemaining=dict(t=wc[0]['t'],frame=wc[0]['frame'],depthMm=wc[4]),nativePreviousContactPoses=sum(o and abs(a['frame']-round(a['frame']))<1e-5 for a,o,_,_,_ in combos),nativeContactPoses=sum(n and abs(a['frame']-round(a['frame']))<1e-5 for a,_,n,_,_ in combos))
            out['focus'][part][side]=focus
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('output',type=Path);q=p.parse_args();out=compare(read(q.before),read(q.after));q.output.write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out['summary']))