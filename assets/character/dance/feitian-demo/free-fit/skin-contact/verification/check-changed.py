"""Check every full timeline slot; reuse an absolute measurement only if its browser mesh and the
entire posed body inputs are bit-identical, recasting all changed slots on the full skirt."""
import argparse,json,concurrent.futures as F
from pathlib import Path
import absolute as audit
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('baseline_capture',type=Path);p.add_argument('current_capture',type=Path);p.add_argument('baseline_report',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--quarter-report',type=Path);p.add_argument('--quarter-capture',type=Path);q=p.parse_args()
    o,t,z,s=audit.dat(q.baseline_capture);n,tt,zz,ss=audit.dat(q.current_capture);r=audit.read(q.baseline_report)
    assert o['manifest']==r['sourceSha256'] and r['auditSha256']==audit.sha(Path(audit.__file__)) and r['captureSha256']==audit.sha(q.baseline_capture/'capture.bin')
    assert o['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==n['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']
    assert {k for k in o if k!='qaQuery'}=={k for k in n if k!='qaQuery'} and all(o[k]==n[k] for k in o if k not in ('manifest','probes','qaQuery'))
    assert o['probes']==n['probes'] and ss==s and np.array_equal(t,tt)
    rows=r['rows'][:];assert len(rows)==len(t)
    changed=np.flatnonzero(np.any(z!=zz,axis=1));total=len(changed);denseCount=0
    if q.quarter_report:
        qr=audit.read(q.quarter_report);qm,qt,qz,qs=audit.dat(q.quarter_capture)
        assert qr['auditSha256']==r['auditSha256'] and qr['captureSha256']==audit.sha(q.quarter_capture/'capture.bin')
        assert qs==s and all(n[k]==qm[k] for k in ('parts','base','j','w','i','bind','boneNames','jointNames','probes','step')) and n['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==qm['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']
        tm={float(x):j for j,x in enumerate(qt)};unknown=[]
        for i in changed:
            j=tm.get(float(t[i]))
            if j is not None and np.array_equal(qz[j],zz[i]):rows[i]=qr['rows'][j];denseCount+=1
            else:unknown.append(i)
        changed=unknown
    print('Identical',len(rows)-len(changed),'remeasuring',len(changed),'full absolute poses',flush=True)
    with F.ProcessPoolExecutor(max_workers=q.workers,initializer=audit.init,initargs=(q.current_capture,False)) as ex:
        for i,v in zip(changed,ex.map(audit.run,changed,chunksize=4)):rows[i]=v
    assert r['coverage']['calibrationSha256']==audit.sha(audit.CALIB);out=dict(coverage=r['coverage'],sourceSha256=n['manifest'],captureSha256=audit.sha(q.current_capture/'capture.bin'),auditSha256=r['auditSha256'],method=r['method'],samples=len(rows),summary=audit.summarize(rows),rows=rows,validation={'method':'Compare all posed body, skinning, skirt and ribbon browser vertex bytes and full shared time grid. Reuse only bit-identical poses of recorded absolute baseline, rerun full cloth-vs-skin on every other pose.','baselineReportSha256':audit.sha(q.baseline_report),'baselineCaptureSha256':r['captureSha256'],'identicalPoses':len(t)-total,'matchedMeasuredQuarterPoses':denseCount,'remeasuredPoses':len(changed)})
    q.out.write_text(json.dumps(out,separators=(',',':')),encoding='utf8')
if __name__=='__main__':main()