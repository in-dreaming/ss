from support import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
import hashlib,shutil
def amount(f):
 return smooth((f-405)/14)*smooth((480-f)/13)
def schedule(z,f):
 a=amount(f);am=3*a*np.array([1]*5+[.85,.65,.4,.15,0,0,0,0]);am[:3]=np.array([10,7.9,5.1])*a;return refit(z,am)
def generate(stage):
 f0,f1=405,480;N=f1-f0+1; vals=np.zeros((N,13,33));ns=np.zeros((N,3));cases=[]; raw=np.zeros((N,13,33,3));entries=[]
 for f in range(f0,f1+1):
  zz=Zm[f];a=amount(f);t=Support(f);x=schedule(zz,f);ox,err,h,n=t.solve(3*a,70,top=10*a);d=ox-x;g=np.einsum('ijk,k->ij',d,n);cases.append([f,err,float(h)]);vals[f-f0]=g;ns[f-f0]=n;raw[f-f0]=x;entries.append(t)
 # Widen support around contact onset. The local projections are upper-surface inequalities;
 # a maximum-filtered envelope prevents undershoot and temporal popping between frames.
 ext=maximum_filter1d(vals,5,axis=0,mode='nearest');q=gaussian_filter1d(ext,1.6,axis=0,mode='nearest');vals=np.maximum(vals,q)*1.02
 dcache=np.zeros((745,588,3));fail=[]
 for j in range(N):
  f=f0+j;x=raw[j]+vals[j,:,:,None]*ns[j];h,vi=entries[j].test(render(x),True)
  if h:fail.append((f,h))
  dcache[f,:429]=(x-Zm[f]).reshape(-1,3)
 print('baseline exact',[(x,y) for x,y,h in cases if y], 'final issues',fail, 'max delta',np.linalg.norm(dcache,axis=2).max(),flush=True)
 Dst=Path(stage);Dst.mkdir(parents=True,exist_ok=True);cm=json.load(open(BASE/'physics/cache.json',encoding='utf8'));ori=np.fromfile(BASE/'physics'/cm['file'],dtype='<i2').astype('i4').reshape(745,588,3);sh=cm['sha256'];new=(ori+np.rint(dcache/cm['metresPerUnit']).astype('i4')).astype('<i2').tobytes();(Dst/cm['file']).write_bytes(new);cm['sha256']=hashlib.sha256(new).hexdigest();cm['beltGuide']=dict(file='../slit-repair/belt/waist.i16.bin',vertexCount=66,source=sh);cm['slitPanel']={'source':sh,'activeNativeFrames':[f0,f1],'maxDeltaMm':float(np.linalg.norm(dcache,axis=2).max()*1000),'method':'Pose-windowed right opening, top perimeter weighted separately from lower skirt. Local directional right thigh support.'};(Dst/'cache.json').write_text(json.dumps(cm,ensure_ascii=False,indent=2),encoding='utf8')
 np.save(T/'ss-slit-panel-delta.npy',dcache)
if __name__=='__main__':generate(T/'ss-freefit-slit-panel')
