"""Read actual posed body skin from the embedded glTF buffers for garment calibration."""
import struct,json,numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from pathlib import Path
def fitted_body(base):
 folder=base/'body/metahuman_hanfu'
 f=(folder/'hanfu-dancer.glb').open('rb');f.read(12);n,_=struct.unpack('<II',f.read(8));g=json.loads(f.read(n));_,_=struct.unpack('<II',f.read(8));dat=f.read()
 fit=json.loads((folder/'verification/fitting.json').read_text(encoding='utf-8-sig')); root=np.eye(4);root[:3,:3]*=fit['fittingActorScale'];root[:3,3]=fit['fittingActorOffset']
 def arr(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]; D={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];t=np.dtype({5126:'<f4',5121:'u1',5123:'<u2',5125:'<u4'}[a['componentType']]);return np.ndarray((a['count'],D),t,buffer=dat,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',D*t.itemsize),t.itemsize)).copy()
 matrices={};parents={}
 def walk(i,mat):
  d=g['nodes'][i];m=np.eye(4)
  if 'matrix' in d:m=np.array(d['matrix']).reshape(4,4).T
  else:
   q=fit['fittingArmLocalRotations'].get(d.get('name'),d.get('rotation',[0,0,0,1]))
   m[:3,:3]=Rotation.from_quat(q).as_matrix()@np.diag(d.get('scale',[1]*3));m[:3,3]=d.get('translation',[0,0,0])
  matrices[i]=mat@m
  for c in d.get('children',[]):parents[c]=i;walk(c,matrices[i])
 for i in g['scenes'][g.get('scene',0)]['nodes']:walk(i,root)
 sk=g['skins'][0];joints=sk['joints'];ms=np.stack([matrices[i] for i in joints]);inv=arr(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);skin=ms@inv
 locs={g['nodes'][j].get('name'):matrices[j][:3,3] for j in joints}
 pos=[];normal=[]
 for d in g['nodes']:
  if 'skin' not in d:continue
  for pr in g['meshes'][d['mesh']]['primitives']:
   m=g['materials'][pr['material']]['name']
   if m not in ['Body skin','Face skin']:continue
   a=pr['attributes'];ps=arr(a['POSITION']);ns=arr(a['NORMAL']);J=arr(a['JOINTS_0']);W=arr(a['WEIGHTS_0']).astype('float64');W/=np.maximum(1e-10,W.sum(1,keepdims=True));tr=np.einsum('ab,abij->aij',W,skin[J]);ps=np.einsum('aij,aj->ai',tr[:,:3,:3],ps)+tr[:,:3,3];ns=np.einsum('aij,aj->ai',tr[:,:3,:3],ns);ns/=np.maximum(1e-8,np.linalg.norm(ns,axis=1,keepdims=True))
   keep=(ps[:,1]<1.475)
   if m=='Face skin':keep&=(ps[:,1]>1.17)
   pos.append(ps[keep]);normal.append(ns[keep])
 return locs,np.concatenate(pos),np.concatenate(normal)
if __name__=='__main__':
 locs,ps,ns=fitted_body(Path(__file__).resolve().parents[3]);print({n:np.round(locs[n],3) for n in ['upperarm_l','lowerarm_l','hand_l','spine_05','pelvis']});print(ps.min(0),ps.max(0))
