import os,sys,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D/'verification'));import audit as qa
TEMP=Path(os.environ['TEMP'])
def init():
 qa.init(Path(os.environ.get('SS_BASE_CAPTURE',TEMP/'ss-free-fit-final-full')),complete=True)
 global raw,pr,mp,ix,w,h,ct,skinIds
 assert (qa.M['manifest'].get('physics/positions.i16.bin') or qa.M['manifest'].get('physics\\positions.i16.bin'))=='08d55215e8c41bbe0f16f529e7d71dbdd41460fa585018267d61af9f3015a8e5','Mismatched source pose capture';raw=np.memmap(Path(os.environ.get('SS_BASE_SHAPE',TEMP/'feitian-free-shape.bin')),'<f4','r',shape=(745,3,588,3));pr=qa.read(D/'garment/proxy.json');mp=qa.read(D/'garment/transfer.json')['split-skirt'];d=(D/'garment/transfer.bin').read_bytes();ct=mp['n'];ix=np.frombuffer(d,'<u2',3*ct,mp['ind']).reshape(-1,3);w=np.frombuffer(d,'<f4',3*ct,mp['w']).reshape(-1,3);h=np.frombuffer(d,'<f4',ct,mp['distance']);skinIds=np.unique(qa.faces[3])
def pose(f):
 t=f*qa.M['step'];i=int(np.argmin(abs(np.array(qa.M['times'])-t)));b,wm,j,r,s=np.split(qa.rows[i],qa.cuts);pal=b.reshape(-1,4,4);world=wm.reshape(4,4);v=np.zeros((len(qa.J),4),np.float32)
 for k in range(4):v+=qa.W[:,k,None]*np.einsum('ij,ijk->ik',qa.hom,pal[qa.J[:,k]],optimize=False)
 body=np.ascontiguousarray((v@world)[:,:3]);p=raw[f,2,:429].reshape(13,33,3).copy()
 return p,body,s.reshape(-1,3)
def render(p):
 ar=p.reshape(-1,3)[ix];n=np.cross(ar[:,1]-ar[:,0],ar[:,2]-ar[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-16);return ((ar*w[:,:,None]).sum(1)+h[:,None]*n).astype('f')
def check(p,body):
 cloth=render(p);res=[]
 for k in [2,3]:
  s=qa.make_scene(body,qa.faces[k]);cs=qa.make_scene(cloth,qa.clothes[1]);a,_=qa.cast_edges(cs,body,qa.bodyEdges[k]);b,_=qa.cast_edges(s,cloth,qa.edgesBy[1]);res.append((len(a),len(b)))
 return res
if __name__=='__main__':
 init();p,body,h0=pose(438);print('parity (m)',abs(render(p)-h0).max());print(check(p,body));print('position column FRONT0 FRONT32 SIDES',p[[0,1,3,5,7,12]][:,[0,8,16,24,32],:].round(2));print('thigh',body[skinIds].mean(0),np.percentile(body[skinIds],[0,25,50,75,100],axis=0));print('row/column indices of crossed garment faces');xx=qa.read(D/'verification/contact.json');row=min(xx['frames'],key=lambda r:abs(r['t']-438*qa.M['step']));print(np.unique(ix[qa.clothes[1][row['skirtThigh']['right']['clothFaceIds']]],return_counts=False).reshape(-1)//33);print('most penetrating face UV mid, pos:',(np.c_[ix//33,ix%33] if False else np.stack([(ix//33*w).sum(1),(ix%33*w).sum(1)],-1))[qa.clothes[1][row['skirtThigh']['right']['worstFaceId']]])
