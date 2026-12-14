"""Verify the installed sparse track decodes to the exact dense solver output and pin the rebuild sources."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1];T=D.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def verify(write):
 m=json.loads((D/'cache.json').read_bytes());f=D/m['file'];assert sha(f)==m['sha256']
 raw=f.read_bytes();n=m['sampleCount'];v=m['vertexCount'];offset=np.frombuffer(raw,'<u4',n+1);rows=np.frombuffer(raw,'<i2',offset=(n+1)*4).reshape(-1,4);assert offset[0]==0 and offset[-1]==len(rows) and np.all(offset[1:]>=offset[:-1])
 dense=np.zeros((n,v,3),'<i2')
 for i in range(n):
  rec=rows[offset[i]:offset[i+1]];idx=rec[:,0];assert np.all(idx[1:]>idx[:-1]) and (not len(idx) or min(idx)>=0 and max(idx)<v);dense[i,idx]=rec[:,1:]
 assert hashlib.sha256(dense.tobytes()).hexdigest()==m['denseInputSha256']
 src=[*sorted((D/'solver').glob('*.py')),*[D/x for x in ('calibration/build.py','calibration/topology.json','calibration/lower-limbs.mjs','calibration/surface.py','playback.mjs','tools/pack.py','tools/stage.py','tools/build-receipt.py')]]
 snap={str(p.relative_to(T)).replace(chr(92),'/'):sha(p)for p in src}
 for key,val in m['sourceSha256'].items():
  p=T/key
  if key=='player.mjs':p=D/'baseline'/key
  assert sha(p)==val,key
 report={'tinyNeDOSha256':m['baseSha256'],'denseResultSha256':m['denseInputSha256'],'playbackSha256':m['sha256'],'samples':n,'vertices':v,'nonzeroSamples':m['nonzeroSamples'],'manifestSha256':sha(D/'cache.json'),'sourceSha256':snap}
 f=D/'evidence/build.json'
 if write:f.write_text(json.dumps(report,indent=2),encoding='utf8')
 else:assert json.loads(f.read_bytes())==report
 print('Verified dense reconstruction and build sources',m['sha256'])
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--write',action='store_true');q=a.parse_args();verify(q.write)
