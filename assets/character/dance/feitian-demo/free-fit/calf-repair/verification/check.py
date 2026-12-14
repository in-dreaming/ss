"""Validate published geometry, full/quarter contact reports, evidence hashes and key samples."""
import argparse,hashlib,json
from pathlib import Path
from compare import read,compare,depth,active
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(write,overlay=None):
    files=[HERE/'absolute.py',HERE/'gather.cjs',HERE/'compare.py',HERE/'verify-same.py',HERE/'check-changed.py',HERE/'fold.py',HERE/'self-contact.json',HERE/'self-quarter.json',HERE/'self-segments.json',HERE/'other-body.json',Path(__file__)]
    snapshot={};sources=None
    for scope,n in [('full',1513),('quarter',362)]:
        paths=[HERE/(s+'.json') for s in ('baseline-'+scope,'current-'+scope,scope+'-comparison')];files.extend(paths)
        before,now,delta=map(read,paths)
        assert before['samples']==now['samples']==n
        assert before['auditSha256']==now['auditSha256']==sha(HERE/'absolute.py')
        assert before['sourceSha256']['physics/positions.i16.bin'].startswith('f827e35a')
        assert compare(before,now)==delta
        if sources is None:sources=now['sourceSha256']
        else:assert sources==now['sourceSha256']
        def source(p):
            return overlay/p if overlay and not p.startswith('..') and (overlay/p).is_file() else ROOT/p
        assert all(sha(source(p))==h for p,h in sources.items()),'Capture sources differ. To check the archived c9bc release, pass --source-overlay skin-contact/baseline.'
        r=now['rows'];b=before['rows']
        if scope=='full':assert sum(abs(v['frame']-round(v['frame']))<1e-5 for v in r)==745
        for sample in [578,579]:
            x=next(v for v in r if v['frame']==sample);o=next(v for v in b if v['frame']==sample)
            assert active(o['skirt']['left']) and depth(o['skirt']['left'])>40
            assert all(not active(x['skirt'][side]) for side in ['left','right']),f'Unresolved calf contact at frame {sample}'
        snapshot[scope]={'samples':n,'summary':delta['summary'],'focus':delta['focus']}
    newF=read(HERE/'current-full.json')['rows'];newQ=read(HERE/'current-quarter.json')['rows'];ff={v['t']:v for v in newF};matches=[(ff[v['t']],v) for v in newQ if v['t'] in ff]
    assert len(matches)==182 and all(a==b for a,b in matches),'Shared quarter/full samples must be identical'
    d={'sourceSha256':sources,'filesSha256':{p.name:sha(p) for p in files},'matchingSharedSamples':len(matches),'checks':snapshot}
    skin=read(HERE/'other-body.json');fold=read(HERE/'self-segments.json');assert skin['sourceSha256']==fold['sourceSha256']==sources
    self=read(HERE/'self-contact.json');dense=read(HERE/'self-quarter.json');assert len(self)==1513 and len(dense)==362 and [r['t'] for r in self]==[r['t'] for r in newF]
    d['changedSkin']=skin['summary'];d['changedSkinPoseCount']=skin['testedChangedPoses'];d['skirtSelfContact']={'newDistantPairPosesFull':sum(x['excludingAdjacentSewnWaist']['introduced']>0 for x in self),'higherDistantPairCountPosesFull':sum(x['excludingAdjacentSewnWaist']['newPairs']>x['excludingAdjacentSewnWaist']['oldPairs'] for x in self),'maxPairsBeforeFull':max(x['excludingAdjacentSewnWaist']['oldPairs'] for x in self),'maxPairsAfterFull':max(x['excludingAdjacentSewnWaist']['newPairs'] for x in self),'newDistantPairPosesQuarter':sum(x['excludingAdjacentSewnWaist']['introduced']>0 for x in dense),'newMeasuredSegments':len(fold['rows'])}
    dest=HERE/'summary.json'
    if write:dest.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
    else:assert read(dest)==d,'Stale summary.'
    print('Verified the published assets, 1,513 full-dance poses, 361 local quarter-frame poses plus the reference pose, both calves at display frames 579/580, and 182 shared samples.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write-summary',action='store_true');p.add_argument('--source-overlay',type=Path,help='Explicit frozen files for the c9bc historical publication.');args=p.parse_args();main(args.write_summary,args.source_overlay)