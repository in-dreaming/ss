"""Local contact finishing of an existing NeDO bake against rendered garment and real Aera skin.
This reads verification/gather.cjs geometry and writes a staged cache. It never modifies a source cache.
Usage: py -3.12 surface-finish.py <capture-dir> <base-cache-dir> <stage-output-dir> [--workers 5]
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,hashlib,concurrent.futures,json,base64,math,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter,gaussian_filter1d
import open3d as o3
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'verification'));import audit as qa
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def tensor(x):return o3.core.Tensor(np.ascontiguousarray(x,np.float32))
def init(cap,completion):
 global transfer,pieces,cache,mask,n,pr,available
 import psutil
 try:
  active=[int(x) for x in os.environ.get('SS_FIT_CPUS','').split(',') if x]; psutil.Process().cpu_affinity(active) if active else None
 except (ValueError,psutil.Error):pass
 qa.init(cap);available=completion
 transfer=read(D.parent/'garment/transfer.json');data=(D.parent/'garment/transfer.bin').read_bytes()
 pr=read(D.parent/'garment/proxy.json');n=len(pr['pins']);mask=np.asarray(pr['pins'],bool);pieces=[]
 for j,(name,label) in enumerate((('long-ribbon','ribbon'),('split-skirt','skirt'))):
  m=transfer[name];h=m['n'];ind=np.frombuffer(data,'<u2',3*h,m['ind']).reshape(-1,3);w=np.frombuffer(data,'<f4',3*h,m['w']).reshape(-1,3);st,ct=pr['sections'][label]
  V=sp.csr_matrix((w.ravel(),(np.repeat(np.arange(h),3),ind.ravel()-st)),shape=(h,ct))
  faces=qa.clothes[j].astype(np.int32);rows=pr['layout'][label]['rows'];cols=pr['layout'][label]['columns']
  pieces.append((faces,V,st,ct,rows,cols,mask[st:st+ct],np.flatnonzero((qa.labels==2*j+1)|(qa.labels==2*j+2))))
def getpos(idx):
 m,world,js,rb,sk=np.split(qa.rows[idx],qa.cuts);pal=m.reshape(-1,4,4);out=np.zeros((len(qa.J),4),np.float32)
 for k in range(4):out+=qa.W[:,k,None]*np.einsum('ij,ijk->ik',qa.hom,pal[qa.J[:,k]],optimize=False)
 return np.ascontiguousarray((out@world.reshape(4,4))[:,:3]),(rb.reshape(-1,3),sk.reshape(-1,3))
def solve(idx):
 body,part=getpos(idx);sc=qa.make_scene(body,qa.bodyTri);delta=np.zeros((n,3),np.float32);counts=[]
 for j,(f,V,st,ct,rows,cols,pins,limb) in enumerate(pieces):
  if available not in ('both',('ribbon','skirt')[j]):counts.append([0,0]);continue
  high=part[j];pos=high[f];cen=pos.mean(1);rad=np.linalg.norm(pos-cen[:,None,:],axis=2).max(1)
  limbsc=qa.make_scene(body,qa.bodyTri[limb]);ds=limbsc.compute_distance(tensor(cen),nthreads=1).numpy()
  keep=np.flatnonzero(ds<rad+.095);pieceDelta=delta[st:st+ct];ct0=0;peak=0
  if not len(keep):counts.append([ct0,peak]);continue
  # Includes triangle interiors and long garment edges. Harder cases can increase N.
  N=7;b=np.asarray([[x/N,y/N,1-(x+y)/N] for x in range(N+1) for y in range(N+1-x)],np.float32)
  tri=f[keep];nq=len(b);nr=len(tri)*nq
  S=sp.csr_matrix((np.tile(b,(len(tri),1)).ravel(),(np.repeat(np.arange(nr),3),np.repeat(tri,nq,axis=0).ravel())),shape=(nr,len(high)))
  A=(S@V).tocsr();base=np.ascontiguousarray(S@high); region=(1,2) if j==0 else (3,4)
  # Recover the outward material normal, independent of the imported triangles' winding.
  # Opposite sides of an embedded cloth patch must choose the same side of a raised thigh.
  grid=np.stack(np.meshgrid(np.arange(rows),np.arange(cols),indexing='ij'),axis=-1).reshape(-1,2);uv=(V@grid)[f]
  u,v=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0];orientation=np.sign(u[:,0]*v[:,1]-u[:,1]*v[:,0])
  faceNorm=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0])*orientation[:,None]
  R=sp.coo_matrix((np.ones(3*len(f)),(f.ravel(),np.repeat(np.arange(len(f)),3))),shape=(len(high),len(f))).tocsr()
  field=np.ascontiguousarray(V.T@(R@faceNorm))
  for dim in range(3):field[:,dim]=gaussian_filter(field[:,dim].reshape(rows,cols),(1.2,1.5),mode='nearest').ravel()
  field/=np.maximum(1e-8,np.linalg.norm(field,axis=1,keepdims=True))
  outward=A@field;outward/=np.maximum(1e-8,np.linalg.norm(outward,axis=1,keepdims=True))
  activeIds=None
  for it in range(14):
   if it%4==0:work=np.arange(len(base))
   else:work=activeIds
   if not len(work):break
   Ba=A[work];pts=base[work]+Ba@pieceDelta;cp=sc.compute_closest_points(tensor(pts),nthreads=1);cp0=cp['points'].numpy();normal=cp['primitive_normals'].numpy()
   d=pts-cp0;length=np.linalg.norm(d,axis=1);inside=(d*normal).sum(1)<0;l=qa.labels[cp['primitive_ids'].numpy()]
   clearance=.006;belong=np.isin(l,region)
   # The whole skinned body resolves boundaries of the non-watertight limb patches.
   activeIds=work[np.flatnonzero(belong & (inside|(length<.045)))];pot=np.flatnonzero(belong & (inside|(length<clearance)))
   if len(pot)==0:break
   neg=pot[inside[pot]];real=np.zeros(len(pts),bool)
   if len(neg):real[neg]=sc.compute_occupancy(tensor(pts[neg]),nthreads=1,nsamples=3).numpy()>.5
   signed=np.where(real,-length,length);sel=pot[signed[pot]<clearance-.0001]
   if not len(sel):break
   d=clearance-signed[sel];ws=np.minimum(8,1+d/.008)
   if not it:ct0=len(sel);peak=float(max(0,-signed[sel].min()))
   active=Ba[sel]
   move=normal[sel]*d[:,None]
   if j==1:
    mat=outward[work[sel]];dire=mat.copy();align=(dire*normal[sel]).sum(1)
    # Smooth nearby exterior normals are preferable if they face the intended side.
    dire+=np.maximum(0.,align)[:,None]*normal[sel]*.65;dire/=np.maximum(1e-7,np.linalg.norm(dire,axis=1,keepdims=True))
    origin=pts[sel]+.55*dire;rays=np.c_[origin,-dire];hit=limbsc.cast_rays(tensor(rays),nthreads=1)['t_hit'].numpy()
    travel=.55-hit+clearance
    good=(travel>0)&(travel<.42)&(align<.75)&(signed[sel]<0)
    move[good]=dire[good]*travel[good,None]
   raw=active.T@(move*ws[:,None]);den=np.asarray(active.T@ws).ravel()
   sigma=(1.0,.9) if j==1 else (1.15,.9)
   for c in range(3):raw[:,c]=gaussian_filter(raw[:,c].reshape(rows,cols),sigma,mode='nearest').ravel()
   den=gaussian_filter(den.reshape(rows,cols),sigma,mode='nearest').ravel()
   raw/=np.maximum(.45,den)[:,None];# A raised thigh can interpenetrate the skinned waist itself. The neural attachment
   # still tracks its original target exactly; allow the skin-contact layer to lift that
   # short waist span (the belt covers it) rather than stretch the next row against it.
   if j==0:raw[pins]=0
   norm=np.linalg.norm(raw,axis=1,keepdims=True);raw*=np.minimum(1,.050/np.maximum(1e-9,norm))
   pieceDelta+=1.16*raw
   norm=np.linalg.norm(pieceDelta,axis=1,keepdims=True);limit=(np.repeat(np.linspace(.050,.120,rows),cols)[:,None] if j==1 else .105);pieceDelta*=np.minimum(1,limit/np.maximum(1e-9,norm))
  # At a crossing, constrain the material point at the surface, rather than
  # displacing every corner of a long triangle in the same direction.
  if j==1 and peak>.0004:
   limbsets=[qa.faces[2],qa.faces[3]];scs=[qa.make_scene(body,qf) for qf in limbsets];clEdges=qa.edgesBy[1]
   fields=[None,None];loft=float(os.environ.get('FIT_LOFT','0.25'));maxshift=np.repeat(np.linspace(.050,.120,rows),cols)
   for it2 in range(12):
    cloth=np.ascontiguousarray(high+V@pieceDelta);csc=qa.make_scene(cloth,f);moved=False
    for side,tf in enumerate(limbsets):
     bv=np.unique(tf);cloud=body[bv];bEd=qa.bodyEdges[2+side];a,h,faceid=qa.cast_edges(csc,body,bEd,True);b,hc=qa.cast_edges(scs[side],cloth,clEdges)
     if not (len(a) or len(b)):continue
     # Recover exact material coordinates of each body-edge and garment-edge crossing.
     VR=[];WC=[];P=[]
     if len(a):
      tri=f[faceid];TT=cloth[tri];u=TT[:,1]-TT[:,0];v=TT[:,2]-TT[:,0];w=h-TT[:,0];uu=np.einsum('ij,ij->i',u,u);uv=np.einsum('ij,ij->i',u,v);vv=np.einsum('ij,ij->i',v,v);wu=np.einsum('ij,ij->i',w,u);wv=np.einsum('ij,ij->i',w,v);det=np.maximum(1e-15,uu*vv-uv*uv);c1=np.clip((vv*wu-uv*wv)/det,0,1);c2=np.clip((uu*wv-uv*wu)/det,0,1-c1)
      VR.append(tri);WC.append(np.c_[1-c1-c2,c1,c2]);P.append(h)
     if len(b):
      eg=clEdges[b];a0=cloth[eg[:,0]];t=cloth[eg[:,1]]-a0;val=np.clip(np.einsum('ij,ij->i',hc-a0,t)/np.maximum(1e-12,np.einsum('ij,ij->i',t,t)),0,1)
      VR.append(eg[:,[0,1,1]]);WC.append(np.c_[1-val,val,val*0]);P.append(hc)
     V0=np.vstack(VR);W0=np.vstack(WC);loc=np.vstack(P);nr=len(loc);S0=sp.csr_matrix((W0.ravel(),(np.repeat(np.arange(nr),3),V0.ravel())),shape=(nr,len(high)));C0=S0@V
     if fields[side] is None:
      center=cloud.mean(0);_,_,ax=np.linalg.svd(cloud-center,full_matrices=False);axis=ax[0];o=np.asarray((C0@field).mean(0));o[1]=0;axis[1]=0;axis/=max(.1,np.linalg.norm(axis));perp=np.array([axis[2],0.,-axis[0]])
      if np.dot(perp,o)<0:perp*=-1
      n3=perp+np.array([0.,loft,0.]);n3/=max(1e-7,np.linalg.norm(n3));fields[side]=n3
     n3=fields[side];dirs=np.broadcast_to(n3,(nr,3));origin=loc+.49*dirs;hit=scs[side].cast_rays(tensor(np.c_[origin,-dirs]),nthreads=1)['t_hit'].numpy();want=np.clip(.49-hit+.008,.005,.21)
     raw=np.zeros(ct); touched=np.zeros(ct)
     for ii in range(nr):
      a0,b0=C0.indptr[ii:ii+2];nodes=C0.indices[a0:b0];ww=C0.data[a0:b0];err=want[ii]-(ww@raw[nodes])
      if err>0:raw[nodes]+=np.minimum(.035,ww*err/(np.dot(ww,ww)+.001));touched[nodes]+=ww
     # Extend neighbouring points just enough to avoid a kink, with a fixed total
     # excursion bound. Contributions from trace weights are correspondingly small.
     sm=gaussian_filter(raw.reshape(rows,cols),(.9,1.15),mode='nearest').ravel();old=pieceDelta.copy()
     pieceDelta+=np.maximum(raw*.83,sm)[:,None]*n3;norm=np.linalg.norm(pieceDelta,axis=1,keepdims=True);pieceDelta*=np.minimum(1,maxshift[:,None]/np.maximum(1e-9,norm))
     moved|=np.max(np.abs(pieceDelta-old))>.00015
    if not moved:break
  if j==1 and ct0:
   # Compare candidates on the same dense material sample set. Stick with the
   # original NeDO shape if a bounded correction cannot materially improve it.
   def error(dd):
    pts=np.ascontiguousarray(base+A@dd);cp=sc.compute_closest_points(tensor(pts),nthreads=1);xyz=pts-cp['points'].numpy();ds=np.linalg.norm(xyz,axis=1);g=qa.labels[cp['primitive_ids'].numpy()];u=np.flatnonzero(((xyz*cp['primitive_normals'].numpy()).sum(1)<0)&np.isin(g,region)&(ds>.0001))
    if len(u):u=u[sc.compute_occupancy(tensor(pts[u]),nthreads=1,nsamples=3).numpy()>.5]
    return (float(np.max(ds[u])) if len(u) else 0.)+.7*float(np.sqrt((ds[u]**2).sum()/max(1,len(pts)))); 
   if peak>.015:
    before=error(pieceDelta*0);after=error(pieceDelta);half=error(.5*pieceDelta)
    if before<min(after,half):pieceDelta*=0
    elif half<after:pieceDelta*=.5
  counts.append([ct0,peak])
 return idx,delta,counts
def chunk(ids):
 return [solve(i) for i in ids]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('capture',type=Path);ap.add_argument('base',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--workers',type=int,default=5);ap.add_argument('--pieces',choices=['both','skirt','ribbon'],default='both');args=ap.parse_args();cap=args.capture;cm=read(args.base/'cache.json');meta=read(cap/'meta.json')
 assert args.base.resolve()!=args.output.resolve() and D.resolve()!=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
 assert meta['manifest']['physics/positions.i16.bin']==cm['sha256'];init(cap,args.pieces)
 rawfile=(args.base/cm['file']).read_bytes();assert digest(rawfile)==cm['sha256']
 ids=[i for i,t in enumerate(meta['times']) if abs(t/cm['frameTime']-round(t/cm['frameTime']))<1e-5]
 if len(ids)!=cm['frameCount']:raise ValueError('Full native frame capture required')
 frames=cm['frameCount'];chunks=[ids[k:k+8] for k in range(0,len(ids),8)];start=time.monotonic();total=np.zeros((frames,n,3),np.float32);stats=np.zeros((frames,2,2))
 with concurrent.futures.ProcessPoolExecutor(args.workers,initializer=init,initargs=(cap,args.pieces)) as ex:
  for j,recs in enumerate(ex.map(chunk,chunks)):
   for i,ds,m in recs:
    frame=round(meta['times'][i]/cm['frameTime']);total[frame]=ds;stats[frame]=m
   if j%12==0:print(f'{j*8}/{frames} {time.monotonic()-start:.1f}s',flush=True)
 if args.pieces!='both':
  other='ribbon' if args.pieces=='skirt' else 'skirt';st,ct=pr['sections'][other];total[:,st:st+ct]=0
 # Retain the peak clearance at each sample and bring a smaller part to both neighboring
 # samples for continuity. Interior tests are still required on the published result.
 smooth=gaussian_filter1d(total,1.10,axis=0,mode='nearest')
 # Smooth the correction itself to prevent discontinuities as contact switches sides,
 # retaining the underlying 30 Hz neural motion and attachment position in clean areas.
 total=.18*total+.82*smooth

 raw=np.frombuffer(rawfile,'<i2').reshape(frames,n,3).astype(np.int32);k=np.rint(total/cm['metresPerUnit']).astype(np.int32);assert not k[:,mask & (np.array(pr['regions'])=='ribbon')].any();values=raw+k;assert np.abs(values).max()<=32767
 out=values.astype('<i2').tobytes();(args.output/cm['file']).write_bytes(out);cm['sha256']=digest(out)
 cm['surfaceFinish']={'inputCacheSha256':digest(rawfile),'algorithm':'Rendered garment face barycentric samples against signed closest posed body surface, 6 mm contact guide, local bounded proxy corrections, up to 50 mm of waist seam lift and up to 120 mm at the hem, temporally filtered. The neural attachments themselves stay on their driven targets before this surface step. Worst contacts measured separately by independent QA.','nativeFrames':frames,'maxAdditionalOffsetMm':float(np.linalg.norm(total,axis=-1).max()*1000),'pieces':args.pieces,'snapshotManifest':{k:v for k,v in meta['manifest'].items() if any(x in k for x in ['transfer','proxy.json','feitian.bin','hanfu-dancer.glb'])},'correctionSourcesSha256':digest(Path(__file__).read_bytes())}
 cm['notes']+=' The NeDO/displacement statistics are from the pre-finish solve; surfaceFinish records the supplementary render-skin correction.'
 (args.output/'cache.json').write_text(json.dumps(cm,indent=2)+'\n');print(cm['surfaceFinish'])
if __name__=='__main__':main()
