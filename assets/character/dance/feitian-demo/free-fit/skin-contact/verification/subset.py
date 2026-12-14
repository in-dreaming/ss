"""Use an independently gathered subset only after checking every pose's actual geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from absolute import dat,sha,read,summarize,CALIB
def main():
    p=argparse.ArgumentParser();p.add_argument('dense',type=Path);p.add_argument('subset',type=Path);p.add_argument('dense_report',type=Path);p.add_argument('out',type=Path);q=p.parse_args()
    dm,dt,dz,ds=dat(q.dense);sm,st,sz,ss=dat(q.subset);r=read(q.dense_report);assert ds==ss and r['sourceSha256']==dm['manifest'] and r['captureSha256']==sha(q.dense/'capture.bin') and r['coverage']['calibrationSha256']==sha(CALIB)
    assert dm['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==sm['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb'] and all(dm[k]==sm[k] for k in ('parts','base','j','w','i','bind','boneNames','jointNames','probes','step'))
    idx={t:i for i,t in enumerate(dt)};assert all(t in idx for t in st)
    n=sm['beltVertexCount'];db=np.memmap(q.dense/'belt.bin','<f4','r',shape=(len(dt),n,3));sb=np.memmap(q.subset/'belt.bin','<f4','r',shape=(len(st),n,3))
    rows=[]
    for i,t in enumerate(st):
        j=idx[t];assert r['rows'][j]['t']==t and np.array_equal(dz[j],sz[i]) and np.array_equal(db[j],sb[i]),(i,t)
        rows.append(r['rows'][j])
    out=dict(sourceSha256=sm['manifest'],captureSha256=sha(q.subset/'capture.bin'),auditSha256=r['auditSha256'],coverage=r['coverage'],method=r['method'],samples=len(rows),rows=rows,summary=summarize(rows),validation={'method':'Independent default render capture. Every source triangle, skinning input, skirt/ribbon/belt vertex, and time equals an independently audited pose.','denseReportSha256':sha(q.dense_report),'denseCaptureSha256':r['captureSha256'],'identicalPoses':len(rows)})
    q.out.write_text(json.dumps(out,separators=(',',':')),encoding='utf8')
if __name__=='__main__':main()