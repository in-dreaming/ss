"""Full rendered-mesh primary thigh/arm audit, optionally reusing explicitly matched poses."""
import argparse,concurrent.futures as F,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'slit-repair/verification'))
from delta import a,dat,read,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('out',type=Path);p.add_argument('--known',nargs=2,action='append',default=[]);p.add_argument('--workers',type=int,default=6);q=p.parse_args()
 m,t,z,off=dat(q.capture);rows=[None]*len(t);used=[];idx={float(x):i for i,x in enumerate(t)}
 for cap,file in q.known:
  cap=Path(cap);file=Path(file);b,bt,bz,bo=dat(cap);doc=read(file);assert bo==off and doc['sourceSha256']==b['manifest'] and all(b[k]==m[k] for k in ('parts','base','j','w','i','bind','boneNames','jointNames','probes','step'))
  assert b['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==m['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']
  rr=doc.get('frames',doc.get('rows'));assert len(rr)==len(bt);n=0
  for j,x in enumerate(bt):
   i=idx.get(float(x))
   if i is not None and rows[i] is None and x==rr[j]['t'] and np.array_equal(bz[j],z[i]):rows[i]=rr[j];n+=1
  used.append(dict(matched=n,reportSha256=sha(file),knownCaptureSha256=sha(cap/'capture.bin')))
 ix=[i for i,r in enumerate(rows) if r is None];print('Matched',len(rows)-len(ix),'recasting',len(ix),flush=True)
 if ix:
  with F.ProcessPoolExecutor(max_workers=q.workers,initializer=a.init,initargs=(q.capture,True)) as ex:
   for i,x in zip(ix,ex.map(a.run_one,ix,chunksize=4)):rows[i]=x
 a.dump(q.out,dict(sourceSha256=m['manifest'],captureSha256=sha(q.capture/'capture.bin'),coverage={'skinTriangles':108820,'known':used,'recast':len(ix)},rows=rows))
if __name__=='__main__':main()
