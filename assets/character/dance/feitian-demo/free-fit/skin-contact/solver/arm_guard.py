"""Protect existing contact and near-contact with actual nontarget skin, including fingers.
The reference and proposed moving skirt triangles are both sampled. Face distances and
smooth spatial/temporal weights retain the base mesh locally without freezing a material band.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from geometry import *
from scipy.ndimage import minimum_filter1d,gaussian_filter1d
from scipy.spatial.distance import cdist
import argparse,concurrent.futures as cf
DENSE=None
def load_state(filepath):
 global DENSE
 DENSE=np.memmap(filepath,'<i2','r',shape=(len(ix2),len(r),3))
def protect_one(j):
 pos=Pose(ix2[j]);q0=pos.sk;d=DENSE[j].astype('f')*.0001;q1=q0+d
 # Use the actual posed torso, arm, hand and finger surfaces. The calibrated knee-toe mask
 # explicitly removes toe triangles which may share the word 'index' or 'middle' with fingers.
 keep=np.isin(other.labels,(0,1,2));keep[np.asarray(cal['sourceFaceIds'],int)]=False
 # Constrain the search volume only for speed. The protected distance is smaller than the pad.
 moving=np.any(d!=0,axis=1)
 if not moving.any():return j,np.ones(len(r),'f')
 adj=np.flatnonzero(moving[ids].any(1));clothFaces=ids[adj];cpoints=np.r_[q0[clothFaces].reshape(-1,3),q1[clothFaces].reshape(-1,3)];lo=cpoints.min(0)-.18;hi=cpoints.max(0)+.18
 f0=a.bodyTri[keep];bf=pos.b[f0];bf=f0[((bf.max(1)>=lo)&(bf.min(1)<=hi)).all(1)]
 if not len(bf):return j,np.ones(len(r),'f')
 sc=a.make_scene(pos.b,bf)
 # Sample face interiors and edges. Nine subdivisions keep the smaller fingers covered even on large skirt triangles.
 G=8;ww=np.array([(i/G,k/G,(G-i-k)/G) for i in range(G+1) for k in range(G+1-i)],'f')
 base=np.einsum('ki,tic->tkc',ww,q0[clothFaces]);step=np.einsum('ki,tic->tkc',ww,d[clothFaces]);mins=np.ones(len(adj),'f')
 for posfrac in [0,.5,1.]:
  pts=np.ascontiguousarray(base+step*posfrac,'f');ds=sc.compute_distance(o.core.Tensor(pts.reshape(-1,3)),nthreads=1).numpy().reshape(pts.shape[:2]);mins=np.minimum(mins,ds.min(1))
 # Keep a contacted face as a unit. Face-wise distance is conservative for a triangle
 # straddling a finger even when all three garment vertices lie outside the finger.
 # The interpolation cushion is derived from each triangle's physical edge lengths.
 eg=np.maximum.reduce([np.linalg.norm(q0[clothFaces[:,x]]-q0[clothFaces[:,y]],axis=1) for x,y in [(0,1),(1,2),(2,0)]])
 cushion=.008+eg/G
 st=smooth((mins-cushion)/.100)
 mask=np.ones(len(r),'f');np.minimum.at(mask,clothFaces.ravel(),np.repeat(st,3))
 return j,mask

def limit_neighbor_weights(v,mask):
 # A face interior at a finger can lock a corner beside a different face. Bound that
 # weight gradient in real metres to avoid inverting the tiny source triangles at seams.
 # Considering both endpoint shapes prevents nearby sides of a folded sheet diverging.
 near=np.flatnonzero(v.any((1,2))&(mask<.995).any(1));sm=mask.copy()
 for j in near:
  q0=snap[ix2[j],split[1]:].reshape(-1,3);q1=q0+v[j]*.0001
  seeds=np.flatnonzero(mask[j]<.999);dist=np.minimum(cdist(q0,q0[seeds]),cdist(q1,q1[seeds]))
  sm[j]=np.minimum(mask[j],(mask[j,seeds][None,:]+dist/.115).min(1))
 # Only expand protection. A zero weight remains zero, on the true moving hand surface.
 return np.minimum(sm,gaussian_filter1d(minimum_filter1d(sm,neighborhood(.01667),axis=0),sigma(.0125),axis=0))

def run(src,out,workers):
 src=Path(src);out=Path(out);out.mkdir(exist_ok=True,parents=True);load_state(src);active=np.flatnonzero(DENSE.any((1,2)));safe=np.ones((len(ix2),len(r)),'f')
 with cf.ProcessPoolExecutor(max_workers=workers,initializer=load_state,initargs=(src,)) as ex:
  for ii,(j,mask) in enumerate(ex.map(protect_one,active,chunksize=4)):
   safe[j]=mask
   if ii%120==0:print('protect actual skin',ii,len(active),flush=True)
 sm=np.minimum(safe,gaussian_filter1d(minimum_filter1d(safe,neighborhood(.03333),axis=0),sigma(.025),axis=0))
 sm=limit_neighbor_weights(DENSE,sm)
 raw=np.rint(DENSE*sm[:,:,None]).astype('<i2');raw.tofile(out/'deltas.i16.bin');np.save(out/'protection.npy',sm)
 print('corrective delta relative to incoming track maximum m',float(np.linalg.norm((raw.astype(float)-DENSE)*.0001,axis=2).max()),'protected samples',int(np.any(DENSE!=raw,axis=(1,2)).sum()),hashlib.sha256(raw.tobytes()).hexdigest(),flush=True)
if __name__=='__main__':
 q=argparse.ArgumentParser(description=__doc__);q.add_argument('source',type=Path);q.add_argument('output',type=Path);q.add_argument('--workers',type=int,default=2);p=q.parse_args();run(p.source,p.output,p.workers)
