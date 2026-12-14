"""Deterministic post-NeDO skirt support for the high bent left leg in Feitian.
Apply a coherent rotation in world space, allow the right lower hem to yield,
then lower the raised cloth onto the actual left leg without folding into itself.
The only writable output is the requested directory. No high-res faces are removed.
"""
from geometry import *
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree
import argparse
RR,CC=np.mgrid[0:13,0:33]

def unit(v):return v/max(np.linalg.norm(v),1e-10)

def smooth(v):v=np.clip(v,0,1);return v*v*(3-2*v)

def locright(p):
 # The right foot relies on the opposite lower panel near material column 29.
 u=np.exp(-.5*(((RR-8.9)/2.8)**2+((CC-29.7)/3.0)**2))*smooth((RR-3)/2)*smooth((CC-18)/4)
 d=unit((p.z[9,30]-p.ring[9])*[1,0,1]);return u[:,:,None]*d

def warp(p,deg,w=.32,nr=.46,hr=.16,shift=0,extras=(0.,0.)):
 oz=p.ring[0].copy();cen=p.b[other.rf[5].ravel()].mean(0);d=cen-oz;d[1]=0;d=unit(d);dz=unit(np.cross(d,[0,1.,0]));v=p.z-oz
 x=np.einsum('ijk,k->ij',v,d);y=v[:,:,1];lat=np.einsum('ijk,k->ij',v,dz);r=np.hypot(x,y);co=x/np.maximum(.04,r)
 # Axial/transverse and radial envelope shared by neighboring layers, not arbitrary cloth vertex labels.
 ang=np.radians(deg)*smooth((r-hr)/(nr-hr))*np.exp(-.5*((lat-shift)/w)**2)*smooth((co+.14)/.74)
 cx=np.cos(ang);sx=np.sin(ang);xx=x*cx-y*sx;yy=x*sx+y*cx
 yy+=extras[0]*(xx-x);dl=extras[1]*(yy-y)
 q=p.z+(xx-x)[:,:,None]*d+dl[:,:,None]*dz;q[:,:,1]+=yy-y;q[0]=p.z[0]
 return q.astype('f')

def bake():
 f0,f1=536,642;vv=np.arange(f0,f1+1);aa=[];bad=[];delta=np.zeros((745,588,3),'f');allstats=[];rmat=1.0
 for f in vv:
  p=Pose(f);b=p.test(p.sk,5);amin=0
  if b:
   for amin in np.arange(2,88,1.5):
    q=render(warp(p,amin,.44,.50,.22),p.sk)
    if not p.test(q,5) and not p.test(q,3):break
   else:bad.append((int(f),amin))
  aa.append(amin)
 a=np.maximum(aa,gaussian_filter1d(maximum_filter1d(aa,9),2.5)) + 2.0*smooth(np.asarray(aa)/5)
 a=gaussian_filter1d(maximum_filter1d(a,3),1.3)
 rr=.016*smooth((vv-557)/8)*smooth((624-vv)/7);print('initial exceptional',bad,'max angle',max(a),flush=True);bf=[];extra=[];torso=[]
 for j,f in enumerate(vv):
  p=Pose(f);z=warp(p,a[j],.44,.50,.22);z+=locright(p)*rr[j];q=render(z,p.sk);oo=[p.test(p.sk,k) for k in [5,6,3,4,0,1,2]];nn=[p.test(q,k) for k in [5,6,3,4,0,1,2]];allstats.append((int(f),oo,nn));delta[f,:429]=(z-p.z).reshape(-1,3)
  if any(nn[:4]):bf.append((f,nn[:4]))
  if any(n>v for n,v in zip(nn[-3:],oo[-3:])):extra.append([f,oo[-3:],nn[-3:]])
 print('bad',bf,'other higher',extra,flush=True);print('max m, diff',np.linalg.norm(delta,axis=2).max(),np.linalg.norm(np.diff(delta,axis=0),axis=2).max(),flush=True);return delta,allstats

def support(p,x):
 # The margin is measured at the nearest horizontal positions on the actual posed left leg.
 cloud=p.b[np.unique(np.concatenate([other.rf[3].ravel(),other.rf[5].ravel()]))];xz=cloud[:,[0,2]];q=x.reshape(-1,3);qt=q[:,[0,2]];tree=cKDTree(xz);dist,ix=tree.query(qt,k=40,workers=1)
 # Use samples from the skin only once per native frame. The footprint extrapolates down toward the hanging sides.
 return (cloud[ix,1]-.80*dist).max(1).reshape(13,33)

def lower(p,q,fac=.92,margin=.016):
 h=support(p,q)+margin;up=np.maximum(0,q[:,:,1]-p.z[:,:,1]);dz=np.minimum(up,np.maximum(0,q[:,:,1]-h)*fac);out=q.copy();out[:,:,1]-=dz;return out

def distant():
 uv=np.stack((rows,cols),1)[ids];mn=uv.min(1);mx=uv.max(1);mesh=o.geometry.TriangleMesh();mesh.triangles=o.utility.Vector3iVector(ids.astype('i4'))
 def test(q):
  mesh.vertices=o.utility.Vector3dVector(q.astype('f8'));pairs=np.asarray(mesh.get_self_intersecting_triangles(),dtype='i4').reshape(-1,2);x,y=pairs.T;gap=np.maximum(mn[x],mn[y])-np.minimum(mx[x],mx[y]);far=np.any(gap>1.05,axis=1);sep=32+np.minimum(mn[x,1],mn[y,1])-np.maximum(mx[x,1],mx[y,1]);wa=(np.maximum(mn[x,0],mn[y,0])<=1)&(gap[:,0]<=1.05)&(gap[:,1]>1.05)&(sep<=1.05)
  return set(map(tuple,np.sort(pairs[far&~wa],axis=1)))
 return test

def output(delta,stats,name):
 import copy
 kk=np.rint(delta/M['metresPerUnit']).astype('i4');raw=old.astype('i4')+kk;assert raw.min()>=-32768 and raw.max()<=32767;data=raw.astype('<i2').tobytes();m=copy.deepcopy(M);m['sha256']=hashlib.sha256(data).hexdigest();m['lowerLegRepair']={'source':source,'frames':np.flatnonzero(kk.any((1,2)))[[0,-1]].tolist(),'method':'Rotate the lower skirt over the raised left leg in world space. Settle its lower folds onto the posed leg surface with self-collision and articulated skin checks. Keep the original waist ring and permit a small outward displacement over the opposite lower leg.'};folder=Path(name);folder.mkdir(exist_ok=True);(folder/'cache.json').write_text(json.dumps(m,ensure_ascii=False,indent=2));(folder/M['file']).write_bytes(data);(folder/'native.json').write_text(json.dumps(stats));np.save(folder/'delta.npy',delta);print(folder,m['sha256'],flush=True)

def build(delta,name):
 test=distant();f0,f1=536,642;ts=np.arange(f0,f1+1);bl=[];diff=[];Ps=[];Bs=[]
 for f in ts:
  p=Pose(f);q0=(p.z+delta[f,:429].reshape(13,33,3)).astype('f');ref=render(q0,p.sk);low=lower(p,q0);direction=low-q0;oldfold=test(ref);b=0;fits=[]
  for b in [1,.9,.8,.7,.6,.5,.4,.3,.2,.1,0]:
   q=render(q0+b*direction,p.sk);fits.append(b)
   if not (test(q)-oldfold) and not any(p.test(q,k) for k in [5,3,6,4]):break
  Ps.append(p);Bs.append(q0);bl.append(b);diff.append(direction)
 safe=np.array(bl);sm=gaussian_filter1d(minimum_filter1d(safe,5,mode='nearest'),1.8,mode='nearest');amp=np.minimum(safe,sm);stats=[];bad=[]
 for j,f in enumerate(ts):
  p=Ps[j];q0=Bs[j];beta=amp[j];q=render(q0+beta*diff[j],p.sk);n=len(test(q)-test(render(q0,p.sk)));cn=[p.test(q,k)for k in [5,6,3,4]]
  if n or any(cn):bad.append([int(f),beta,n,cn])
  delta[f,:429]=(q0+beta*diff[j]-p.z).reshape(-1,3);stats.append([int(f),round(float(beta),3),cn,n])
 print('min full local scale',min(amp),'focus',amp[578-f0],'native residuals',bad,'max/speed',np.linalg.norm(delta,axis=2).max(),np.linalg.norm(np.diff(delta,axis=0),axis=2).max(),flush=True);output(delta,stats,name)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('output',type=Path)
 parser.add_argument('--lift',action='store_true',help='Write the supported cloth before gravity settling')
 args=parser.parse_args()
 delta,stats=bake()
 if args.lift:output(delta,stats,args.output)
 else:build(delta,args.output)
