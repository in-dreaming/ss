"""Inspect the narrow hem fold found by the all-clip dihedral-angle regression."""
import argparse,json,base64,hashlib
from pathlib import Path
import numpy as np
def run(before,after,dest):
 t=11.899881; faces=[849,926];common=[607,609];result={'timeS':t,'triangleIds':faces,'sharedVertexIds':common}
 for folder,key in [(before,'before'),(after,'after')]:
  m=json.loads((folder/'meta.json').read_bytes());i=m['times'].index(t);p=m['parts'][1];tri=np.frombuffer(base64.b64decode(p['idx']),'<u4').reshape(-1,3)
  data=np.memmap(folder/'capture.bin','<f4',mode='r').reshape(len(m['times']),-1);s=data[i,-3*p['n']:].reshape(-1,3);pt=s[tri[faces]].astype(float);norm=np.cross(pt[:,1]-pt[:,0],pt[:,2]-pt[:,0]);area=np.linalg.norm(norm,axis=1)
  result[key]={'dihedralDegrees':float(np.degrees(np.arccos(np.clip((norm[0]@norm[1])/np.prod(area),-1,1)))),'faceAreaMm2':(area*500000).tolist(),'edgeLengthMm':np.linalg.norm(s[common[0]]-s[common[1]]).item()*1000,'asset':m['manifest'].get('skin-contact/displacements.bin',m['manifest']['physics/positions.i16.bin'])}
 dest.write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 for x in ['before','after','output']:a.add_argument(x,type=Path)
 q=a.parse_args();run(q.before,q.after,q.output)
