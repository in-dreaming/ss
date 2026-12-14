"""Pose the original body and rendered garment from a release-pinned, uniformly sampled browser capture."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np,sys,hashlib,json,functools
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import open3d as o
from importlib.util import spec_from_file_location,module_from_spec
DD=Path(__file__).resolve().parents[2];TEM=Path(os.getenv('TEMP','.'));cap=Path(os.getenv('SKIN_REFERENCE',str(TEM/'ss-calf579-final-full')));assert cap.exists()
sys.path.insert(0,str(DD/'slit-repair/verification'));from delta import a,dat
def module(loc,name):
 s=spec_from_file_location(name,loc);mod=module_from_spec(s);s.loader.exec_module(mod);return mod
other=module(DD/'slit-repair/verification/other-skin.py','other');other.init(cap,cap);m,tm,snap,split=dat(cap);source=m['manifest']['physics/positions.i16.bin'];expected=os.getenv('SKIN_EXPECTED_SOURCE');assert len(source)==64 and (not expected or source==expected), 'Reference capture/source hash mismatch'
ids=a.clothes[1];ed=a.edgesBy[1];met=json.loads((DD/'garment/transfer.json').read_text('utf8'))['split-skirt'];buf=(DD/'garment/transfer.bin').read_bytes(); ix=np.frombuffer(buf,'<u2',met['n']*3,met['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',met['n']*3,met['w']).reshape(-1,3);r=(ix//33*w).sum(1);c=(ix%33*w).sum(1);of=np.frombuffer(buf,'<f4',met['n'],met['distance']);uv=np.stack((r,c),1).astype('f');edgeFaces={tuple(u):np.flatnonzero(np.isin(ids,u).sum(1)==2)for u in ed};bEd={k:a.edges(v)for k,v in enumerate(other.rf)}
cal=json.loads((DD/'skin-contact/calibration/topology.json').read_text('utf8'));assert cal['actorSha256'] in m['manifest'].values() and hashlib.sha256(buf).hexdigest()==m['manifest']['garment/transfer.bin'], 'Original character or garment binding changed; regenerate its mapping';zone=np.array(cal['regions']);sfaces=a.bodyTri[np.array(cal['sourceFaceIds'])];faces=dict(enumerate(other.rf));faces[8]=sfaces[zone<5];faces[9]=sfaces[zone>=5];bEd.update({k:a.edges(faces[k])for k in (8,9)})
normstep=m['step'];nframe=m['frames'];ix2=np.array([np.argmin(abs(tm-f*normstep/2))for f in range(2*nframe-1)]);assert np.max(abs(tm[ix2]-np.arange(len(ix2))*normstep/2) )<1.e-8
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def unit(x,axis=-1):return x/np.maximum(1.e-9,np.linalg.norm(x,axis=axis,keepdims=True))
def sigma(seconds):return max(.001,round(seconds/(normstep/2),3))
def neighborhood(half_seconds):return 2*int(round(half_seconds/(normstep/2)))+1
def sz(d):return a.make_scene(d,ids)
class Pose:
 def __init__(self,i):
  self.i=i;self.b=other.skin(i);self.sk=snap[i,split[1]:].reshape(-1,3);self.sc={};self.waist=self.sk[r<.1].mean(0);self.floor=self.b[:,1].min();self.lip=(r>.20)
 def body(self,k):
  if k not in self.sc:self.sc[k]=a.make_scene(self.b,faces[k])
  return self.sc[k]
 def hits(self,q,k,detail=False):
  q=np.ascontiguousarray(q,'f');border=bEd[k];u,v=self.b[border[:,0]],self.b[border[:,1]]
  lo=q.min(0)-.0001;hi=q.max(0)+.0001;lim=np.all((np.maximum(u,v)>=lo)&(np.minimum(u,v)<=hi),axis=1);hit,h,fi=a.cast_edges(sz(q),self.b,border[lim],True);ch,cv=a.cast_edges(self.body(k),q,ed)
  if not detail:return len(hit)+len(ch)
  ff=set(fi.tolist())
  for e in ed[ch]:ff.update(edgeFaces[tuple(e)])
  return len(hit)+len(ch),np.array(sorted(ff),int)
