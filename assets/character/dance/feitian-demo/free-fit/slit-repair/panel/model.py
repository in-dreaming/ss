import sys,os,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2];BASE=D/'slit-repair/verification/baseline';sys.path.insert(0,str(D/'verification'));import audit as qa
T=Path(os.environ['TEMP']);cap=Path(os.getenv('SLIT_CAPTURE_DIR',str(T/'ss-free-fit-final-full')));qa.init(cap,complete=True)
Z=np.memmap(Path(os.getenv('SLIT_BASE_SHAPE',str(T/'feitian-free-shape.bin'))),dtype='<f4',mode='r',shape=(745,3,588,3));Zm=Z[:,2,:429,:].reshape(745,13,33,3)
t=np.fromfile(BASE/'garment/transfer.bin','u1');m=json.load(open(BASE/'garment/transfer.json'))['split-skirt'];tri=np.frombuffer(t,'<u2',m['n']*3,m['ind']).reshape(-1,3);w=np.frombuffer(t,'<f4',m['n']*3,m['w']).reshape(-1,3);offs=np.frombuffer(t,'<f4',m['n'],m['distance']);ru=(((tri//33)*w).sum(1));cu=((tri%33)*w).sum(1);n=m['n']
def parts(f):
 i=np.argmin(abs(np.asarray(qa.M['times'])-f*qa.M['step']));v=qa.rows[i]
 pm,world,js,r,s=np.split(v,qa.cuts);bones=pm.reshape(-1,4,4);world=world.reshape(4,4);p=np.zeros((len(qa.J),4),np.float32)
 for k in range(4):p+=qa.W[:,k,None]*np.einsum('ij,ijk->ik',qa.hom,bones[qa.J[:,k]],optimize=False)
 return np.ascontiguousarray((p@world)[:,:3]),s.reshape(-1,3),i
def render(z):
 a,b,c=z.reshape(-1,3)[tri].transpose(1,0,2);nc=np.cross(b-a,c-a);nc/=np.maximum(np.linalg.norm(nc,axis=1,keepdims=1),1.e-15);return a+w[:,1,None]*(b-a)+w[:,2,None]*(c-a)+nc*offs[:,None]
def main():
 j=json.load(open(D/'verification/contact.json',encoding='utf8'));f=438;body,s,i=parts(f);z=Zm[f];h=j['frames'][i]['skirtThigh']['right'];print('max render diff',np.max(abs(render(z)-s)),h)
 print('hit ranges', np.c_[ru[qa.clothes[1][h['clothFaceIds']]].mean(1),cu[qa.clothes[1][h['clothFaceIds']]].mean(1)].round(2))
 for j in [0,1,2,3,5,8,12]:
  print('row',j, np.round(z[j,[0,8,16,20,22,24,26,28,30,32]],2))
if __name__=='__main__':main()
