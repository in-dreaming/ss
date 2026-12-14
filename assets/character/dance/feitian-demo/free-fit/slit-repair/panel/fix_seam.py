"""Repair eight vertices on the left lip of the slit that are on the angular branch cut."""
from pathlib import Path
import numpy as np,json,hashlib,argparse
LIP=[183,185,332,334,449,450,454,455]
def repair(ind,w):
 for vi in LIP:
  rr=np.dot(ind[vi]//33,w[vi]);i=min(11,int(rr));f=rr-i;k=i*33;ind[vi]=[k,k+1,k+33];w[vi]=[1-f,0,f]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
 root=Path(__file__).resolve().parents[2]/'slit-repair/verification/baseline/garment';m=json.loads((root/'transfer.json').read_text('utf8'))['split-skirt']
 data=bytearray((root/'transfer.bin').read_bytes()); ind=np.frombuffer(data,'<u2',m['n']*3,m['ind']).reshape(-1,3);w=np.frombuffer(data,'<f4',m['n']*3,m['w']).reshape(-1,3)
 repair(ind,w);a.output.write_bytes(data);print(a.output,hashlib.sha256(data).hexdigest())
