"""Build a single-layer proxy and render transfer for the released Style3D source mesh.
Requires NumPy and SciPy. Input files are read only. All coordinates here are fitted metres.
"""
from pathlib import Path
import numpy as np,json,struct
from scipy.spatial import cKDTree
from garment_source import extract,base
from body_reference import fitted_body
dest=Path(__file__).resolve().parent
loc,body,normal=fitted_body(base)
tree=cKDTree(body)
bones=['pelvis','spine_02','spine_04','spine_05','clavicle_l','upperarm_l','lowerarm_l','clavicle_r','upperarm_r','lowerarm_r','thigh_l','thigh_r','calf_l','calf_r','hang_l','hang_r']
regions=['band','leftSleeve','rightSleeve','skirt','leftScarf','rightScarf']
def sm(x,lo,hi):
 t=np.clip((x-lo)/(hi-lo),0,1);return t*t*(3-2*t)
def armAmount(p):
 return sm(abs(p[:,0]),.120+(.017*(1-sm(p[:,1],1.16,1.36))),.171+(.014*(1-sm(p[:,1],1.16,1.36))))
def seam_membership(p,tri):
 # Slice below the armpit. Sleeves and shirt side have overlapping coordinates there
 # but remain different pattern surfaces up to the sewn armhole at y=1.23 m.
 from scipy.sparse import coo_matrix,diags
 from scipy.sparse.csgraph import connected_components
 from scipy.sparse.linalg import spsolve
 u,back=np.unique(p.round(5),axis=0,return_inverse=True);tt=back[tri]
 cut=tt[(u[tt,1]<1.213).all(1)];edges=cut[:,[0,1,1,2,2,0]].reshape(-1,2)
 shape=(len(u),len(u));gg=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=shape);_,lbl=connected_components(gg,directed=False)
 z=armAmount(u);hard=np.zeros(len(u),bool)
 for group in np.flatnonzero(np.bincount(lbl)>40):
  locs=lbl==group;z[locs]=float(abs(u[locs,0].mean())>.140);hard[locs]=True
 edges=np.unique(np.sort(tt[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
 edges=edges[edges[:,0]!=edges[:,1]]
 w=1/np.maximum(np.linalg.norm(u[edges[:,0]]-u[edges[:,1]],axis=-1),.001)
 A=coo_matrix((w,(edges[:,0],edges[:,1])),shape=shape).tocsr();A=A+A.T
 d=np.asarray(A.sum(1)).ravel();strength=.003+.075*sm(u[:,1],1.23,1.34)
 hard|=(abs(u[:,0])<.075)
 M=diags(d*(1+strength)+1e-8)-A;free=~hard
 z[free]=spsolve(M[free][:,free],d[free]*strength[free]*z[free]-M[free][:,hard]@z[hard])
 return np.clip(z[back],0,1)
def weights(p,part,arm_override=None):
 n=len(p);y=p[:,1];x=p[:,0]; w=np.zeros((n,len(bones)))
 spine=sm(y,.91,1.14);upper=sm(y,1.10,1.28);w[:,0]=1-spine;w[:,1]=spine*(1-upper);w[:,2]=spine*upper*.36;w[:,3]=spine*upper*.64
 if part=='skirt':
  legs=(1-sm(y,.12,1.08))*.61;w*=1-legs[:,None];left=sm(x,-.092,.092);calf=(1-sm(y,.20,.53))*.30
  w[:,10]=legs*left*(1-calf);w[:,11]=legs*(1-left)*(1-calf);w[:,12]=legs*left*calf;w[:,13]=legs*(1-left)*calf
 if part in ('leftSleeve','rightSleeve','top','collar'):
  arm=armAmount(p) if arm_override is None else arm_override
  if part in ("leftSleeve","rightSleeve"):arm=np.ones(n)
  if part=='collar':arm*=.28
  w*=1-arm[:,None]
  for off,sign in [(4,1),(7,-1)]:
   amt=arm*(x*sign>0);cl=sm(y,1.276,1.385)*.83;low=1-sm(y,1.01,1.14)
   w[:,off]+=amt*cl;w[:,off+1]+=amt*(1-cl)*(1-low);w[:,off+2]+=amt*(1-cl)*low
 if part in ('leftScarf','rightScarf'):
  l=part=='leftScarf';hang=(1-sm(y,.84,1.0));a=sm(abs(x),.055,.205)
  w.fill(0);w[:,3]=(1-a)*(1-hang);w[:,6 if l else 9]=a*(1-hang);w[:,14 if l else 15]=hang
 return w
def skinEase(p,part):
 # Ease only the near-fitting panels. Avoid moving decorative over-layers across folds.
 q=p.copy()
 if part in ['band','skirt','top','leftSleeve','rightSleeve','collar','tie','strap']:
  bandfac=sm(q[:,1],.93,1.20)*(1-sm(q[:,1],1.33,1.46));axis=np.abs(q[:,0]);corefac=(1-sm(axis,.14,.22))
  q[:,2]=-.018+(q[:,2]+.018)*(1+.11*bandfac*corefac)
  q[:,0]*=1+.035*bandfac*corefac
 if part not in ('leftScarf','rightScarf'):
  dist,idx=tree.query(q,k=6);ww=1/np.maximum(dist,.0015)**2;ww/=ww.sum(1,keepdims=True)
  norm=(normal[idx]*ww[:,:,None]).sum(1);norm/=np.maximum(1e-8,np.linalg.norm(norm,axis=1,keepdims=True))
  b=(body[idx]*ww[:,:,None]).sum(1);s=((q-b)*norm).sum(1)
  # Push cloth out along the body surface when it starts inside. Reject remote nearest points.
  amp=np.clip(.006-s,0,.034)*(1-sm(dist[:,0],.040,.065))
  if part in ('skirt','tie'):amp*=sm(q[:,1],.88,1.17)
  q+=norm*amp[:,None]
 return q
parts={}
def classify(i,j):
 if i==2:return 'skirt' if j==0 else 'band'
 if i==3:return 'top'
 if i==4:return 'top' if j==0 else 'leftSleeve'
 if i==6 and j==0:return 'rightSleeve'
 if i==9 and j==2:return 'tie'
 if (i==9 and j==1) or (i==10 and j==3):return 'strap'
 if i==10 and j in [1,2]:return 'tie'
 if i==11 and j==0:return 'collar'
 if i==12:return 'rightScarf'
 if i==13:return 'leftScarf'
 return 'skirt'
cloud={r:[] for r in regions}
for name,p,tris,labels in extract():
 i=int(name.split('_')[-1]);q=p.copy();weightsAll=np.zeros((len(p),len(bones)));reg=np.zeros(len(p),int);gain=np.ones(len(p));audit=np.full(len(p),-1)
 for j in np.unique(labels):
  mask=labels==j;part=classify(i,j);ps=p[mask];qs=skinEase(ps,part);q[mask]=qs
  wpart=part if part not in ('tie','strap') else ('skirt' if part=='tie' else 'collar')
  aweight=None
  if part=='top':
   srcidx=np.flatnonzero(mask); conv=np.full(len(mask),-1);conv[srcidx]=np.arange(len(srcidx));tt=conv[tris[mask[tris].all(1)]]
   aweight=seam_membership(ps,tt)
  weightsAll[mask]=weights(qs,wpart,aweight)
  if part=='top':
   arm=aweight;rr=np.where(arm>.50,np.where(qs[:,0]>0,1,2),0);gain[mask]=np.where(arm>.5,arm,1-arm);at=np.where(arm>.75,rr,-1)
  elif part in regions:rr=np.full(len(ps),regions.index(part));at=rr if part in ['band','leftSleeve','rightSleeve'] else np.full(len(ps),-1)
  else:
   rr=np.where(qs[:,1]<1.18,3,0) if part=='tie' else np.zeros(len(ps),int);at=np.full(len(ps),-1)
   if part=='collar' or part=='strap':gain[mask]=.33
  reg[mask]=rr;audit[mask]=at
  if part in regions or part=='top':
   for n in np.unique(rr):cloud[regions[n]].append(qs[rr==n])
 parts[name]=(p,q,weightsAll,reg,gain,audit)
cloud={r:np.concatenate(v) for r,v in cloud.items()}
V=[];I=[];P=[];R=[];W=[];componentRanges={}
def tube(region,segments,nrings,make,pin):
 start=len(V);comp=[]; pins=[]
 for k in range(nrings):
  for s in range(segments):
   comp.append(make(k/(nrings-1),2*np.pi*s/segments));pins.append(int(pin(k,s)))
 for k in range(nrings-1):
  for j in range(segments):
   a=start+k*segments+j;b=start+k*segments+(j+1)%segments;I.extend([a,b,a+segments,b,b+segments,a+segments])
 V.extend(comp);W.extend(weights(np.array(comp),region));P.extend(pins);R.extend([region]*len(comp));componentRanges[region]=(start,len(V))
# Use actual folded panels to estimate ring radii with a small angular/height neighborhood.
def estimate(p,y,x,z,a,ideal,clamp):
 ang=np.arctan2(p[:,0]-x,p[:,2]-z);r=np.hypot(p[:,0]-x,p[:,2]-z);ad=np.abs((ang-a+np.pi)%(2*np.pi)-np.pi);score=((p[:,1]-y)/.035)**2+(ad/.19)**2
 ii=np.argpartition(score,17)[:17]; ww=np.exp(-np.minimum(80,score[ii]-score[ii].min())); me=np.sum(r[ii]*ww)/ww.sum()
 return np.clip(.40*ideal+.60*me,*clamp)
def torso(t,a,part):
 skirt=part=='skirt'
 y=(1.226+.064*np.cos(a))*(1-t)+.021*t if skirt else 1.298+.058*np.cos(a)-.062*t
 z=-.003+.026*t if skirt else -.003; x=-.0014
 ex=(.153+.122*t) if skirt else .148; ez=(.111+.114*t) if skirt else .112
 ideal=1/np.sqrt((np.sin(a)/ex)**2+(np.cos(a)/ez)**2)
 r=estimate(cloud[part],y,x,z,a,ideal,(ideal*.76,ideal*1.29))
 return [x+r*np.sin(a),y,z+r*np.cos(a)]
tube('band',28,3,lambda t,a:torso(t,a,'band'),lambda k,s:k in (0,2) and s%2==0)
tube('skirt',28,11,lambda t,a:torso(t,a,'skirt'),lambda k,s:k==0)
def sleeve(t,a,side):
 y=1.315-.544*t;s=1 if side=='leftSleeve' else -1; suffix='l' if s==1 else 'r'
 b,e,h=[loc[k+'_'+suffix] for k in ['upperarm','lowerarm','hand']]
 u=np.interp(y,[h[1],e[1],b[1]],[h[0],e[0],b[0]]);w=np.interp(y,[h[1],e[1],b[1]],[h[2],e[2],b[2]])
 ex=.051+.018*t;ez=.053+.02*t;ideal=1/np.sqrt((np.sin(a)/ex)**2+(np.cos(a)/ez)**2)
 r=estimate(cloud[side],y,u,w,a,ideal,(ideal*.83,ideal*1.27));return [u+r*np.sin(a),y,w+r*np.cos(a)]
for side in ['leftSleeve','rightSleeve']:
 tube(side,12,8,lambda t,a:sleeve(t,a,side),lambda k,s:k==0 or (k in [3,5] and s%4==0))
def scarf(part):
 start=len(V);p=cloud[part];s=1 if part=='leftScarf' else -1; comp=[]; nr=12; nc=5
 for iy in range(nr):
  y=.96-.93*iy/(nr-1);sl=p[(np.abs(p[:,1]-y)<.052)&(p[:,0]*s>.16)];sl=sl if len(sl)>10 else p[np.argsort(np.abs(p[:,1]-y))[:30]]; u=np.linspace(0,1,nc)
  # Free hanging ribbon is nearly vertical and curves into the arm at the top.
  axis=np.linalg.svd(sl[:,[0,2]]-np.mean(sl[:,[0,2]],0),full_matrices=False)[2][0]
  if axis[1]<0:axis=-axis
  m=np.mean(sl[:,[0,2]],0);ran=np.percentile((sl[:,[0,2]]-m)@axis,[5,95]);ran=np.clip(ran,-.09,.09)
  for j in range(nc):
   a=m+axis*(ran[0]*(1-u[j])+ran[1]*u[j]);comp.append([a[0],y,a[1]])
   if iy<nr-1 and j<nc-1:
    k=start+iy*nc+j;I.extend([k,k+1,k+nc,k+1,k+nc+1,k+nc])
 V.extend(comp);W.extend(weights(np.array(comp),part));P.extend([int(i<nc) for i in range(nc*nr)]);R.extend([part]*len(comp));componentRanges[part]=(start,len(V))
for part in ['leftScarf','rightScarf']:scarf(part)
V=np.array(V);W=np.array(W)
def packweights(w):
 idx=np.argsort(-w,axis=1)[:,:4]; ws=np.take_along_axis(w,idx,axis=1);ws/=np.maximum(ws.sum(1,keepdims=True),1e-6);ws=np.round(ws*255).astype('i4');ws[:,0]+=255-ws.sum(1);return idx.astype('u1'),ws.astype('u1')
j,we=packweights(W)
primitive={'bones':bones,'rest':V.round(6).ravel().tolist(),'indices':I,'pins':P,'regions':R,'joints':j.ravel().tolist(),'weights':we.ravel().tolist(),'fit':json.loads((base/'body/metahuman_hanfu/verification/fitting.json').read_text(encoding='utf-8-sig'))['fittingArmLocalRotations'],'sections':componentRanges}
(dest/'proxy.json').write_text(json.dumps(primitive,separators=(',',':')))
meta={};file=bytearray()
def blob(x):
 while len(file)%4:file.extend(b'\0')
 off=len(file);file.extend(x.tobytes());return off
for name,(p,q,w,reg,gain,audit) in parts.items():
 idx,ws=packweights(w)
 near=np.empty((len(p),4),'u2');pw=np.zeros((len(p),4),'f8')
 for rid in np.unique(reg):
  m=reg==rid;st,en=componentRanges[regions[rid]];treeP=cKDTree(V[st:en]);ds,ii=treeP.query(q[m],k=4);oa=1/np.maximum(ds,.002)**2;oa/=oa.sum(1,keepdims=True);near[m]=ii+st;pw[m]=oa
 gidx=np.argsort(-pw,axis=1);near=np.take_along_axis(near,gidx,1);pw=np.take_along_axis(pw,gidx,1);pw=(pw*255).round().astype('i4');pw[:,0]+=255-pw.sum(1)
 cage=(reg==3).astype('u1')
 # Map each skirt vertex to its two adjacent rows and circumferential columns, preserving
 # each original fold in the local ring coordinates. Nearest Euclidean neighbors can
 # cross to a distant fabric fold when a knee sweeps through the skirt.
 if cage.any():
  mask=cage.astype(bool);a=np.arctan2(q[mask,0]+.0014,q[mask,2]-.009)
  for _ in range(3):
   top=1.226+.064*np.cos(a);t=np.clip((top-q[mask,1])/(top-.021),0,1)
   a=np.arctan2(q[mask,0]+.0014,q[mask,2]-(-.003+.026*t))
  c=np.mod(a,2*np.pi)*28/(2*np.pi);cc=np.floor(c).astype(int);u=c-cc;cc%=28; nn=(cc+1)%28
  r=t*10;row=np.minimum(9,np.floor(r).astype(int));v=r-row;k0=componentRanges['skirt'][0]+row*28
  near[mask]=np.stack((k0+cc,k0+nn,k0+28+cc,k0+28+nn),axis=1)
  ws4=np.stack(((1-u)*(1-v),u*(1-v),(1-u)*v,u*v),axis=1);ws4=(ws4*255).round().astype('i4');rr=np.arange(len(ws4));ws4[rr,np.argmax(ws4,axis=1)]+=255-ws4.sum(1);pw[mask]=ws4
 meta[name]=dict(cage=blob(cage),n=len(p),rest=blob(q.astype('<f4')),joints=blob(idx),weights=blob(ws),near=blob(near.astype('<u2')),pweights=blob(pw.astype('u1')),gain=blob(np.round(gain*255).astype('u1')),audit=blob((audit+1).astype('u1')))
(dest/'transfer.bin').write_bytes(file);(dest/'transfer.json').write_text(json.dumps(meta,indent=2))
print('proxy',len(V),'triangles',len(I)//3,'pins',sum(P),'transfer',len(file),'sections',componentRanges)
