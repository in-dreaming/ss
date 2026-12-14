"""Pack quantized world offsets from a uniform solver track, without dropping any signed component."""
from pathlib import Path
import hashlib,json,sys,base64,argparse
import numpy as np
here=Path(__file__).resolve().parents[1];root=here.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def run(input,capture,out,scale,receipt):
 m=json.loads((capture/'meta.json').read_bytes());p=next(x for x in m['parts'] if x['name']=='split-skirt');n=p['n']
 q=np.fromfile(input,'<i2').reshape(-1,n,3); F=len(q); sub,rem=divmod(F-1,m['frames']-1);assert sub>0 and not rem and 0<scale<.01
 active=np.any(q!=0,axis=2); rows,verts=np.where(active); ptr=np.r_[0,np.cumsum(active.sum(axis=1))].astype('<u4'); out.mkdir(exist_ok=True,parents=True)
 records=np.empty((len(rows),4),'<i2');records[:,0]=verts;records[:,1:]=q[rows,verts]
 f=out/'displacements.bin';f.write_bytes(ptr.tobytes()+records.tobytes()); top=base64.b64decode(p['idx'])
 m2=dict(schema='ss-skinned-skirt/1',file=f.name,target=p['name'],baseSha256=m['manifest']['physics/positions.i16.bin'],sha256=sha(f),trianglesSha256=hashlib.sha256(top).hexdigest(),vertexCount=n,frameCount=m['frames'],frameTime=m['step'],sampleCount=F,subdivisions=sub,metresPerUnit=scale,denseInputSha256=sha(input),nonzeroSamples=int(active.any(axis=1).sum()),nonzeroVertexSamples=len(rows),sourceSha256=m['manifest'])
 if receipt:m2['solverReceiptSha256']=sha(receipt)
 (out/'cache.json').write_text(json.dumps(m2,indent=2)+'\n',encoding='utf8')
 # Decode and compare every quantized component, including zero rows.
 restore=np.zeros_like(q); restore[rows,records[:,0]]=records[:,1:]; assert np.array_equal(q,restore)
 print(json.dumps({k:m2[k] for k in ('sha256','sampleCount','nonzeroSamples','nonzeroVertexSamples')}))
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('input',type=Path);a.add_argument('capture',type=Path);a.add_argument('out',type=Path);a.add_argument('--scale',type=float,default=.0001);a.add_argument('--receipt',type=Path);s=a.parse_args();run(s.input,s.capture,s.out,s.scale,s.receipt)
