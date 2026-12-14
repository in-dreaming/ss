"""Full-resolution garment/calf contact in the frozen f827e35a browser capture."""
import sys,os,hashlib,json,functools
from pathlib import Path
import numpy as np,open3d as o
DD=Path(__file__).resolve().parents[2];T=Path(os.environ['TEMP']);source=os.environ.get('CALF_SOURCE','f827e35afc64bbed09595b8e986e12556741f49b8793edae30d6690eda057404')
cap=Path(os.getenv('CALF_CAPTURE',str(T/'ss-slit-final2-half')))
ref=Path(os.getenv('CALF_BASE',str(DD/'calf-repair/baseline/physics')))
sys.path.insert(0,str(DD/'slit-repair/verification'));from delta import a,dat
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('other',DD/'slit-repair/verification/other-skin.py');other=module_from_spec(spec);spec.loader.exec_module(other)
other.init(cap,cap);m,tm,snap,split=dat(cap);assert m['manifest']['physics/positions.i16.bin']==source
M=json.loads((ref/'cache.json').read_text('utf8'));assert M['sha256']==source
old=np.fromfile(ref/M['file'],'<i2').reshape(745,588,3);assert hashlib.sha256(old.tobytes()).hexdigest()==source
shape=np.memmap(Path(os.getenv('CALF_SHAPE',str(T/'ss-calf-shape-f827e35a.bin'))),'<f4','r',shape=(745,3,588,3));assert np.max(abs(shape[:,2]-shape[:,0]-old.astype('f')*M['metresPerUnit']))<.000001
Z=shape[:,2,:429,:].reshape(745,13,33,3);ids=a.clothes[1];edges=a.edgesBy[1];met=json.loads((DD/'garment/transfer.json').read_text('utf8'))['split-skirt'];buf=(DD/'garment/transfer.bin').read_bytes()
bind=np.frombuffer(buf,'<u2',met['n']*3,met['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',met['n']*3,met['w']).reshape(-1,3);ofs=np.frombuffer(buf,'<f4',met['n'],met['distance']);rows=(bind//33*w).sum(1);cols=(bind%33*w).sum(1);ef={tuple(u):np.flatnonzero(np.isin(ids,u).sum(1)==2) for u in edges};waist=[185,334,454,455]
def render(z,waistref):
 A,B,C=z.reshape(-1,3)[bind].transpose(1,0,2);ba=B-A;ca=C-A;n=np.cross(ba,ca);high=A+ba*w[:,1,None]+ca*w[:,2,None]+n*(ofs/np.maximum(1.e-15,np.linalg.norm(n,axis=1)))[:,None];high[waist]=waistref[waist];return np.ascontiguousarray(high,'f')
regionEdges={k:a.edges(v) for k,v in enumerate(other.rf)}
class Pose:
 def __init__(self,f):
  self.f=f;self.i=np.argmin(abs(tm-f*M['frameTime']));self.b=other.skin(self.i);self.z=Z[f];self.sk=snap[self.i,split[1]:].reshape(-1,3);self.sc={};self.ring=self.z.mean(1);self.row=np.arange(13)
 def test(self,q,reg,detail=False):
  if reg not in self.sc:
   tri=other.rf[reg];self.sc[reg]=(a.make_scene(self.b,tri),regionEdges[reg])
  sf,ed=self.sc[reg];x,h,fi=a.cast_edges(a.make_scene(q,ids),self.b,ed,True);y,hh=a.cast_edges(sf,q,edges)
  if detail:
   fs=set(map(int,fi))
   for e in edges[y]:fs.update(map(int,ef[tuple(e)]))
   return (len(x)+len(y),np.array(sorted(fs),dtype=int))
  return len(x)+len(y)
def inspect(frames):
 for f in frames:
  z=Pose(f);q=render(z.z,z.sk);assert np.max(abs(q-z.sk))<2.e-6
  for side in [5,6]:
   h,ix=z.test(q,side,True)
   if h:
    u=ids[ix];print(f,other.names[side],h,'mat row,col ranges',np.round([rows[u].min(),rows[u].max(),cols[u].min(),cols[u].max()],1),'mean',np.round(q[u].mean((0,1)),2),'radial',np.round(q[u].mean((0,1))-z.ring[round(rows[u].mean())],2),flush=True)
if __name__=='__main__':inspect(list(map(int,sys.argv[1:])) or range(556,605,3))
