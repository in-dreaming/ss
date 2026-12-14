"""Keep the upper authored drape, including hand clearance, fixed. Same rule at every pose."""
from pathlib import Path
import argparse,json,hashlib,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parents[2]
def protect(source,out):
 m=json.loads((D/'garment/transfer.json').read_text('utf8'))['split-skirt'];b=(D/'garment/transfer.bin').read_bytes();geom=json.loads((D/'garment/proxy.json').read_bytes())['layout']['skirt'];ix=np.frombuffer(b,'<u2',m['n']*3,m['ind']).reshape(-1,3);w=np.frombuffer(b,'<f4',m['n']*3,m['w']).reshape(-1,3);n=int(geom['columns']);r=(ix//n*w).sum(1);h=geom['rows']-1
 # The full upper 60% and sewn waist remain on the proven incoming NeDO/rest-fit surface.
 # The rest transitions smoothly into the lower leg support. All material duplicates retain the same weight.
 s=np.clip((r/h-.6)/.12,0,1);g=s*s*(3-2*s)
 v=np.fromfile(source,'<i2').reshape(-1,len(r),3);d=np.rint(v*g[None,:,None]).astype('<i2')
 out.mkdir(exist_ok=True,parents=True);d.tofile(out/'deltas.i16.bin')
 print('controlled upper vertices',np.count_nonzero(s==0),'transition',np.count_nonzero((s>0)&(s<1)),'dense',hashlib.sha256(d.tobytes()).hexdigest(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('dense',type=Path);p.add_argument('output',type=Path);q=p.parse_args();protect(q.dense,q.output)
