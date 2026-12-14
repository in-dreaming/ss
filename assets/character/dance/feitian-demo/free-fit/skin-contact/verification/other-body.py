"""Additional contacts on exposed skin other than the thigh, for neighborhoods actually changed.
Classify body triangles by total skin weights of pelvis/trunk, arms/thighs, lower legs/feet, head.
Return true triangle crossings (edge rays both ways); sample patch interiors in affected triangle IDs.
"""
from pathlib import Path
import argparse,json,base64,sys,os,concurrent.futures as F
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'slit-repair/verification'));from delta import a,read,dat,ranges,sha
import open3d as o
def region(b):
 s=0 if b.endswith('_l') else 1 if b.endswith('_r') else -1
 if s>=0:
  if any(x in b for x in ('upperarm','lowerarm','hand','wrist','pinky','middle','index','ring','thumb')):return 1+s
  if 'thigh' in b:return 3+s
  if any(x in b for x in ('calf','knee','shin','foot','ball','ankle','toe')):return 5+s
 if any(x in b for x in ('head','neck','face','facial','jaw')):return 7
 return 0
names=['trunk','leftArm','rightArm','leftThigh','rightThigh','leftLowerLegAndFoot','rightLowerLegAndFoot','headAndNeck']
def init(od,nd):
 global zo,zn,tt,off,labels,rf,be,ed,tri
 a.init(od,complete=True);m,tt,zo,off=dat(od);m,_,zn,_=dat(nd)
 tags=np.array([region(k.lower()) for k in a.M['boneNames']])[a.J]
 wi=np.stack([((tags==i)*a.W).sum(1) for i in range(8)],-1)
 labels=wi[a.bodyTri].sum(1).argmax(1);cal=read(ROOT/'skin-contact/calibration/topology.json');face=np.array(cal['sourceFaceIds']);zone=np.array(cal['regions']);assert np.array_equal(np.array(cal['sourceVertexIds'])[np.array(cal['indices']).reshape(-1,3)],a.bodyTri[face]);labels[face]=5+zone//5;rf=[a.bodyTri[labels==i] for i in range(8)]
 tri=a.clothes[1];ed=a.edges(tri)
def skin(i):
 bm,wm,js,r,s=np.split(zo[i],a.cuts);v=np.zeros((len(a.J),4),np.float32)
 for k in range(4):v+=a.W[:,k,None]*np.einsum('ij,ijk->ik',a.hom,bm.reshape(-1,4,4)[a.J[:,k]],optimize=False)
 return np.ascontiguousarray((v@wm.reshape(4,4))[:,:3])
def run(i):
 body=skin(i);sk0=zo[i,off[1]:].reshape(-1,3);sk1=zn[i,off[1]:].reshape(-1,3)
 vchange=np.any(sk0!=sk1,axis=1);mfaces=np.any(vchange[tri],axis=1)
 if not np.any(mfaces):return {}
 ids=tri[mfaces];edges=a.edges(ids);skinScene=a.make_scene(body,a.bodyTri);r={}
 vlo=np.minimum(sk0[ids].min((0,1)),sk1[ids].min((0,1)))-.0002;vhi=np.maximum(sk0[ids].max((0,1)),sk1[ids].max((0,1)))+.0002
 facepos=body[a.bodyTri];flt=((facepos.max(1)>=vlo)&(facepos.min(1)<=vhi)).all(1)
 for tag in [0,1,2,5,6,7]:
  skinFaces=a.bodyTri[flt&(labels==tag)]
  if not len(skinFaces):continue
  surf=a.make_scene(body,skinFaces);sedges=a.edges(skinFaces);samples=[]
  for cloth in [sk0,sk1]:
   clothSurf=a.make_scene(cloth,ids)
   e,h,fi=a.cast_edges(clothSurf,body,sedges,True);ce,ch=a.cast_edges(surf,cloth,edges)
   fi=set(map(int,fi))
   for ee in edges[ce]:fi.update(np.flatnonzero(np.isin(ids,ee).sum(1)==2).tolist())
   test=np.unique(ids);cloud=[cloth[test]]
   for face in fi:
    tr=cloth[ids[face]];u=tr[1]-tr[0];v=tr[2]-tr[0];edge_len=max(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(u-v));n=min(14,max(3,int(np.ceil(edge_len/.003))));bu,bv=a.bary_grid(n);cloud.append(tr[0]+bu*u+bv*v)
   p=np.vstack(cloud).astype('f4');x=skinScene.compute_closest_points(o.core.Tensor(p),nthreads=1);d=p-x['points'].numpy();inward=((d*x['primitive_normals'].numpy()).sum(-1)<-.00001)&(labels[x['primitive_ids'].numpy()]==tag)
   dep=0
   if inward.any():
    idx=np.flatnonzero(inward);idx=idx[skinScene.compute_occupancy(o.core.Tensor(p[idx]),nthreads=1,nsamples=3).numpy()>.5]
    if len(idx):dep=float(np.linalg.norm(d[idx],axis=1).max())*1000
   samples.append(dict(edges=len(ce)+len(e),depthMm=round(dep,3)))
  if any(s['depthMm'] or s['edges'] for s in samples):r[names[tag]]=samples
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=7);p.add_argument('--kick-start',type=float,default=0);p.add_argument('--kick-end',type=float,default=100);q=p.parse_args()
 m,ts,z,s=dat(q.old);m2,ts2,z2,s2=dat(q.new);assert np.array_equal(ts,ts2);assert np.array_equal(z[:,:s[1]],z2[:,:s[1]])
 changed=np.flatnonzero(np.any(z[:,s[1]:]!=z2[:,s[1]:],axis=1)&(ts>=q.kick_start)&(ts<=q.kick_end));out=[]
 with F.ProcessPoolExecutor(max_workers=q.workers,initializer=init,initargs=(q.old,q.new)) as ex:
  for i,b in zip(changed,ex.map(run,changed,chunksize=3)):
   if b:out.append({'i':int(i),'t':float(ts[i]),'regions':b})
 summary={}
 for tag in [0,1,2,5,6,7]:
  n=names[tag];rows=[(x['i'],x['t'],*x['regions'][n]) for x in out if n in x['regions']]
  if not rows:continue
  h=lambda z:z['edges']>0 or z['depthMm']>.01
  rr=[(i,t,o,v) for i,t,o,v in rows if h(v) and not h(o)];worse=[(i,t,o,v) for i,t,o,v in rows if v['depthMm']-o['depthMm']>.5]
  summary[n]=dict(previousContactPoses=sum(h(o) for i,t,o,v in rows),newContactPoses=sum(h(v) for i,t,o,v in rows),newWhereClean=len(rr),changedPosesWorseByOver05mm=len(worse),maxDepthIncreaseMm=max(max(0,v['depthMm']-o['depthMm']) for i,t,o,v in rows),maxNewDepthMm=max(v['depthMm'] for i,t,o,v in rows),maxOldDepthMm=max(o['depthMm'] for i,t,o,v in rows),newContactExamples=rr[:3],worstExample=max(rows,key=lambda row:row[3]['depthMm']-row[2]['depthMm']))
 report={'method':'Only rendered skirt triangles with at least one actually displaced vertex are tested in both original and candidate at each identical pose. Both garment edges vs skin and skin edges vs skirt are tested; depths sample all modified triangle corners and extra 14-step crossing-face interiors. Poses and triangles whose complete geometry is byte-identical cannot acquire new contacts. Other limbs are grouped by triangle skin weights. Does not test skirt self-contact.','coverageNote':'For regional attribution all 18,904 calibrated knee/shank/ankle/foot/toe faces are assigned to lower-limb sides before reporting torso/arm changes.','calibrationSha256':sha(ROOT/'skin-contact/calibration/topology.json'),'testedChangedPoses':len(changed),'newCache':m2['manifest']['physics/positions.i16.bin'],'sourceSha256':m2['manifest'],'baselineSourceSha256':m['manifest'],'summary':summary,'rows':out}
 q.out.write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
