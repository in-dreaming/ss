"""Rebuild dense render corrections from world-space meshes; the CLI has no named poses or event times."""
import argparse,os,sys,json,hashlib
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path,help='Browser capture with all native and halfway poses');p.add_argument('output',type=Path);p.add_argument('--response',choices=('gather','bow','protected'),default='protected');p.add_argument('--workers',type=int,default=5);p.add_argument('--expected-source',help='Optional expected baseline NeDO track SHA-256');q=p.parse_args()
 os.environ['SKIN_REFERENCE']=str(q.reference.resolve())
 if q.expected_source:os.environ['SKIN_EXPECTED_SOURCE']=q.expected_source
 from relax import bake,source,m,cap,cal
 g=q.output/'gather'; bake(g,q.workers)
 if q.response in ('bow','protected'):
  from soften import bake as bow
  dest=q.output/'bow';bow(g,dest,q.workers)
 else:dest=g
 if q.response=='protected':
  from arm_guard import run as guard
  src=dest/'deltas.i16.bin';dest=q.output/'protected';guard(src,dest,q.workers)
 sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 digest=sha(dest/'deltas.i16.bin');src=Path(__file__).resolve().parent
 rec={'sourceSha256':source,'characterSha256':cal['actorSha256'],'transferSha256':m['manifest']['garment/transfer.bin'],'captureSha256':sha(cap/'capture.bin'),'response':q.response,'denseSha256':digest,'sampleIntervalSeconds':m['step']/2,'codeSha256':{f.name:sha(f) for f in sorted(src.glob('*.py'))}}
 (dest/'receipt.json').write_text(json.dumps(rec,indent=2),encoding='utf8');print(digest,dest,flush=True)
if __name__=='__main__':main()
