import numpy as np,struct,json,sys
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
base=Path(__file__).resolve().parents[3]
f=(base/'cloth'/'tang_dynasty_chest-high_hanfu.glb').open('rb');f.read(12);n,_=struct.unpack('<II',f.read(8));g=json.loads(f.read(n));l,_=struct.unpack('<II',f.read(8));data=f.read(l)
def accessor(a):
 a=g['accessors'][a]; b=g['bufferViews'][a['bufferView']]; e={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']];dt={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']];return np.ndarray((a['count'],e),dt,buffer=data,offset=b.get('byteOffset',0)+a.get('byteOffset',0),strides=(b.get('byteStride',np.dtype(dt).itemsize*e),np.dtype(dt).itemsize)).copy()
def walk(i,mat):
 n=g['nodes'][i];m=np.eye(4)
 if 'matrix'in n:m=np.array(n['matrix']).reshape(4,4).T
 else:
  m[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1]*3));m[:3,3]=n.get('translation',[0]*3)
 mat=mat@m
 if 'mesh'in n:
  pr=g['meshes'][n['mesh']]['primitives'][0];ps=accessor(pr['attributes']['POSITION']); vs=(ps@mat[:3,:3].T+mat[:3,3])*.001;idc=accessor(pr['indices']).ravel().reshape(-1,3);lab=np.unique(np.round(vs,5),axis=0,return_inverse=True)[1];ed=lab[idc[:,[0,1,1,2,2,0]].reshape(-1,2)]; graph=coo_matrix((np.ones(len(ed)),(ed[:,0],ed[:,1])),shape=(lab.max()+1,lab.max()+1));N,ids=connected_components(graph,directed=False);ids=ids[lab];groups=[]
  for j in range(N):
   v=vs[ids==j];groups.append([len(v),j,*np.round(v.min(0),3),*np.round(v.max(0),3)])
  print(n['name'],len(vs),sorted(groups,reverse=True)[:26]);yield(n['name'],vs,idc,ids)
 for c in n.get('children',[]):yield from walk(c,mat)
def extract():
 for i in g['scenes'][g.get('scene',0)]['nodes']:yield from walk(i,np.eye(4))
if __name__=='__main__':list(extract())
