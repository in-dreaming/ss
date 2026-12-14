"""Evaluate selected actual, non-native timestamps with the full Body + Face skin."""
from pathlib import Path
import sys, argparse,concurrent.futures as F
from delta import a,dat
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=7);q=p.parse_args()
 m,ts,_,_=dat(q.capture)
 with F.ProcessPoolExecutor(max_workers=q.workers,initializer=a.init,initargs=(q.capture,True)) as ex:rows=list(ex.map(a.run_one,range(len(ts)),chunksize=5))
 a.dump(q.out,dict(sourceSha256=m['manifest'],rows=rows));print(len(rows),max(max(v['skirtThigh']['right'].get('patchDepthMm',0),v['skirtThigh']['right']['maxDepthMm']) for v in rows))
