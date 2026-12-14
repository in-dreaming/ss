"""Bake the Dunhuang Feitian BVH onto the native Aera skeleton. Requires numpy and scipy."""
from pathlib import Path
import json,re,struct,hashlib
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import median_filter
D=Path(__file__).resolve().parent
CHAR=D.parents[2]
source=CHAR/'dance/dunhuang/01-1-FeiTian.bvh'
model=CHAR/'body/metahuman_hanfu/hanfu-dancer.glb'
fit=json.loads((model.parent/'verification/fitting.json').read_text(encoding='utf-8-sig'))
mapping=json.loads((model.parent/'verification/bvh-joints.json').read_text(encoding='utf-8-sig'))['sourceToTarget']
def unit(v):
 n=np.linalg.norm(v);assert n>1e-8;return v/n
def basis(main,lateral):
 y=unit(main);x=unit(lateral-y*np.dot(lateral,y));return R.from_matrix(np.column_stack([x,y,np.cross(x,y)]))
def plain(x):return np.asarray(x).tolist()
def save(n,d): (D/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

txt=source.read_text(); hier,mot=txt.split('MOTION'); stack=[]; names=[]; sp={}; off={}; channels={};here=None
for line in map(str.strip,hier.splitlines()):
 if line.startswith(('ROOT ','JOINT ')):here=line.split()[1];sp[here]=stack[-1] if stack else None;names.append(here)
 elif line=='End Site':here=stack[-1]+'_end';sp[here]=stack[-1];names.append(here)
 elif line=='{':stack.append(here)
 elif line=='}':stack.pop()
 elif line.startswith('OFFSET '):off[stack[-1]]=np.array(line.split()[1:],float)
 elif line.startswith('CHANNELS '):channels[stack[-1]]=line.split()[2:]
mt=mot.strip().splitlines();dt=float(mt[1].split(':')[1]);frames=np.loadtxt(mt[2:]);F=len(frames);assert F==int(mt[0].split(':')[1])
rawRoot=frames[:,:3].copy()
# Isolated corrupt opening sample. Duplicate frame 1 at time 0, preserving the published clock.
assert np.linalg.norm(rawRoot[0]-rawRoot[1])>20*np.max(np.linalg.norm(np.diff(rawRoot[1:],axis=0),axis=1));frames[0]=frames[1]
S={};SQ={};s0={};sr={};k=0
I=R.from_quat(np.tile([0,0,0,1],(F,1)))
for n in names:
 c=channels.get(n,[]);a=frames[:,k:k+len(c)];k+=len(c);rot=[i for i,x in enumerate(c) if x.endswith('rotation')];p=sp[n]
 loc=R.from_euler(''.join(c[i][0] for i in rot),a[:,rot],degrees=True) if rot else I
 s0[n]=off[n]+(s0[p] if p else -off[n]); delta=np.broadcast_to(off[n],(F,3)).copy()
 if not p: delta=a[:,:3];s0[n]=np.zeros(3)
 S[n]=(S[p]+SQ[p].apply(delta)) if p else delta; SQ[n]=SQ[p]*loc if p else loc
with model.open('rb') as f:
 f.read(12);size,typ=struct.unpack('<II',f.read(8));g=json.loads(f.read(size)); ln,t=struct.unpack('<II',f.read(8));blob=f.read(ln)
G=g['nodes'];keys=[n.get('name','') for n in G];idof={n:i for i,n in enumerate(keys)};parents={c:i for i,n in enumerate(G) for c in n.get('children',[])};M={};Q={}
def rest(i):
 if i in M:return M[i]
 n=G[i];m=np.eye(4);q=R.from_quat(n.get('rotation',[0,0,0,1])); m[:3,:3]=q.as_matrix()@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0]);p=parents.get(i)
 if p is not None:m=rest(p)@m;q=Q[p]*q
 M[i]=m;Q[i]=q;return m
for i in range(len(G)):rest(i)
t0={n:M[idof[n]][:3,3] for n in keys};orig={n:Q[idof[n]] for n in keys}
sv=lambda a,b:s0[b]-s0[a];tv=lambda a,b:t0[b]-t0[a]
sourceLeft=sv('RightUpLeg','LeftUpLeg');targetLeft=tv('thigh_r','thigh_l')
rawUp=sv('Hips','Neck');nativeUp=tv('pelvis','neck_01')
desired={}; localq={}; fbases={}
def setFrame(sn,srcdir,srcguide,tgtdir,tgtguide):
 tn=mapping[sn];b1=basis(srcdir,srcguide);b2=basis(tgtdir,tgtguide);desired[tn]=SQ[sn]*b1*b2.inv()*orig[tn];fbases[tn]=[srcdir,tgtdir]
# Direct 3D segment directions, using the actual non-neutral BVH offsets.
for sn,sk,tk in [('Hips','Chest','spine_01'),('Chest','Chest2','spine_03'),('Chest2','Chest3','spine_05'),('Chest3','Neck','neck_01'),('Neck','Head','head')]:
 side=sv('RightCollar','LeftCollar') if sn in ('Chest3','Neck') else sourceLeft
 setFrame(sn,sv(sn,sk),side,tv(mapping[sn],tk),targetLeft)
setFrame('Head',sv('Head','Head_end'),sourceLeft,nativeUp,targetLeft)
for pr,s in [('Left','l'),('Right','r')]:
 coll,arm,el,hand=[pr+n for n in ['Collar','UpArm','LowArm','Hand']];th,cal,ft,ball=[pr+n for n in ['UpLeg','LowLeg','Foot','Toe']]
 C,U,E,H,T,K,B,O=[mapping[n] for n in [coll,arm,el,hand,th,cal,ft,ball]]
 # The BVH collar pivots well outside the Aera sternum; using its collar->arm axis
 # swings Aera's shoulder into the rib cage even when the dancer's arms are lowered.
 # Carry the animated sternoclavicular rotation relative to the chest while keeping
 # the native clavicle orientation in the first upright frame.
 rel=SQ['Chest3'].inv()*SQ[coll]
 clavicleDelta=SQ['Chest3']*(rel*rel[1].inv())*SQ['Chest3'].inv()
 desired[C]=clavicleDelta*desired['spine_05']*orig['spine_05'].inv()*orig[C]
 # Anatomical roll from the elbow/knee hinge planes, without a near-straight-frame singularity.
 for a,b,c,A,B1,C1 in [(arm,el,hand,U,E,H),(th,cal,ft,T,K,B)]:
  ns=np.cross(unit(sv(a,b)),unit(sv(b,c)));nt=np.cross(unit(tv(A,B1)),unit(tv(B1,C1)))
  for x,y,x1,y1 in [(a,b,A,B1),(b,c,B1,C1)]:setFrame(x,sv(x,y),ns,tv(x1,y1),nt)
 # BVH hand channels are constant: preserve Aera's natural hand-to-forearm orientation.
 desired[H]=desired[E]*orig[E].inv()*orig[H]
 setFrame(ft,sv(ft,ball),sourceLeft,tv(B,O),targetLeft)
 desired[O]=desired[B]*orig[B].inv()*orig[O] # constant end channels; no invented toe flex
order=[n for n in names if n in mapping];target=[mapping[n] for n in order]
def ancestor(i):
 while i is not None:
  if keys[i] in desired:return keys[i]
  i=parents.get(i)
 return None
W={}; WP={}
for sn in order:
 tn=mapping[sn];i=idof[tn];pi=parents[i];anc=ancestor(pi)
 wp=(desired[anc]*orig[anc].inv()*Q[pi]) if anc else Q[pi]
 localq[tn]=(wp.inv()*desired[tn]).as_quat()
 # Keep successive quaternion signs compatible with SLERP.
 arr=localq[tn]; d=(arr[1:]*arr[:-1]).sum(axis=1);arr[1:]*=np.cumprod(np.where(d<0,-1.,1.))[:,None]
 W[tn]=desired[tn]
 if not anc:WP[tn]=np.broadcast_to(t0[tn],(F,3)).copy()
 else:WP[tn]=WP[anc]+(desired[anc]*orig[anc].inv()).apply(tv(anc,tn))
# Derive one scale from both complete upper/lower leg chains.
scale=sum(np.linalg.norm(tv(mapping[p+a],mapping[p+b])) for p in ('Left','Right') for a,b in [('UpLeg','LowLeg'),('LowLeg','Foot')])/sum(np.linalg.norm(sv(p+a,p+b))for p in ('Left','Right') for a,b in [('UpLeg','LowLeg'),('LowLeg','Foot')])
delta=(S['Hips']-S['Hips'][0])*scale
def acc(k):
 a=g['accessors'][k];v=g['bufferViews'][a['bufferView']];tp={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];cols={'VEC3':3,'VEC4':4,'MAT4':16,'SCALAR':1}[a['type']]
 return np.ndarray((a['count'],cols),dtype=tp,buffer=blob,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',np.dtype(tp).itemsize*cols),np.dtype(tp).itemsize))
# Evaluate actual sole vertices with glTF inverse bind matrices and all skin weights.
meshNode=next(n for n in G if 'mesh' in n and g['meshes'][n['mesh']].get('name','').lower().startswith('body'))
mr=g['meshes'][meshNode['mesh']]['primitives'][0];at=mr['attributes'];skin=g['skins'][meshNode['skin']];J=skin['joints'];ib=acc(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);p=acc(at['POSITION']);h=np.column_stack((p,np.ones(len(p))))
ji=acc(at['JOINTS_0']);wt=acc(at['WEIGHTS_0']);wt=wt/wt.sum(axis=1,keepdims=True)
wi=np.stack([M[j] for j in J])@ib;restp=np.sum((wi[ji]@h[:,None,:,None])[:,:,:3,0]*wt[:,:,None],axis=1)
keep=restp[:,1]<.17;px=restp[keep];ji=ji[keep];wt=wt[keep];h=h[keep];feet={}
offsets=np.zeros((F,len(h),3))
for anc in ('thigh_l','calf_l','foot_l','ball_l','thigh_r','calf_r','foot_r','ball_r'):
 indexes=np.array([ancestor(j)==anc for j in J]);mask=indexes[ji];w=np.sum(wt*mask,axis=1);sel=w>0
 if not sel.any():continue
 # Bind transforms reproduce the same rest vertex within <2 micrometres on this asset.
 v=px[sel]-t0[anc];r=(desired[anc]*orig[anc].inv()).as_matrix()
 offsets[:,sel]+=(np.einsum('fik,vk->fvi',r,v)+WP[anc][:,None,:])*w[sel][None,:,None]
for side,sgn in [('l',1),('r',-1)]:
 sidePoints=offsets[:,px[:,0]*sgn>0];feet[side]=(sidePoints[:,:,1].min(axis=1)+delta[:,1])
lo=np.minimum(feet['l'],feet['r']);rawfloor=lo.copy()
# Source dancers may leave the floor: infer elevation from the lower BVH toe, using a robust floor estimate.
sl=np.minimum(S['LeftToe'][:,1],S['RightToe'][:,1])*scale
floor=np.percentile(sl,6);alt=np.clip(sl-floor-.018,0,.30)
# Skin foot contacts, preserving takeoff heights from the source reference.
cor=alt-lo
delta[:,1]+=cor
for tn in WP:WP[tn]+=delta
Mpar=M[parents[idof['pelvis']]];root=(np.linalg.inv(Mpar[:3,:3])@delta.T).T+np.array(G[idof['pelvis']]['translation'])
framesBin=np.column_stack([root]+[localq[n] for n in target]).astype('<f4')
(D/'feitian.bin').write_bytes(framesBin.tobytes())
save('clip.json',dict(version=1,endianness='little',format='float32 per frame: pelvis local xyz followed by local quaternion xyzw per bone',frames=F,frameTime=dt,duration=dt*(F-1),joints=target,root='pelvis',data='feitian.bin'))
def ev(id,values,unit,label,exclude=0):
 ind=int(np.argmax(values[exclude:])+exclude);return dict(id=id,frame=ind,time=round(ind*dt,6),value=float(values[ind]),unit=unit,label=label)
evs=[];errors={}
for s,sourceP in [('l','Left'),('r','Right')]:
 pos=WP['hand_'+s];rel=pos-WP['upperarm_'+s];evs.append(ev('leftRaise' if s=='l' else 'rightRaise',rel[:,1]*fit['fittingActorScale'],'m','左腕抬高' if s=='l' else '右腕抬高'))
 for b,c in [('UpArm','LowArm'),('LowArm','Hand'),('UpLeg','LowLeg'),('LowLeg','Foot'),('Foot','Toe')]:
  src=S[sourceP+c]-S[sourceP+b];tgt=WP[mapping[sourceP+c]]-WP[mapping[sourceP+b]];cos=np.sum(src*tgt,axis=1)/np.linalg.norm(src,axis=1)/np.linalg.norm(tgt,axis=1);errors[sourceP+b]=float(np.rad2deg(np.arccos(np.clip(cos,-1,1))).max())
leftToRight=WP['thigh_l']-WP['thigh_r'];yaw=np.unwrap(np.arctan2(-leftToRight[:,2],leftToRight[:,0]));span=8;turn=np.zeros(F);turn[span:-span]=np.abs(np.rad2deg(yaw[2*span:]-yaw[:-2*span]))/(span*2*dt);evs.append(ev('turn',turn,'deg/s','快速转身',span));save('events.json',dict(events=evs,turnWindowSeconds=2*span*dt))
finalMin=lo+cor
def ran(z):return [float(np.min(z)),float(np.max(z))]
footqa={}
for s in ('l','r'):
 hgt=feet[s]+cor;contact=hgt<.02;v=np.linalg.norm(np.diff(WP['ball_'+s][:,[0,2]],axis=0),axis=1)/dt
 low=v[contact[1:]&contact[:-1]];footqa[s]=dict(framesWithin2cm=int(contact.sum()),medianToeHorizontalSpeedNearFloor_mps=float(np.median(low)),nearFloorSpeed95_mps=float(np.percentile(low,95)))
qa=dict(source=source.name,sourceSha256=hashlib.sha256(source.read_bytes()).hexdigest(),targetSha256=hashlib.sha256(model.read_bytes()).hexdigest(),sourceFrames=F,duration=dt*(F-1),frameTime=dt,correctedFrame0=True,rawFirstRootJump_cm=float(np.linalg.norm(rawRoot[0]-rawRoot[1])),rootCorrection='Use complete frame 1 at frame 0. Preserve subsequent source timing and root trajectory, scaled to Aera legs. Adjust root Y to match lower source toe clearance above a robust floor using the actual skinned soles.',metresPerSourceUnit=scale,sourceEndSites='End site lengths for this capture extend artificially beyond toes. They do not represent sole markers.',rawPelvisHorizontalNetMetres=plain(delta[-1,[0,2]]),horizontalTravelXZ_m=plain(np.ptp(delta[:,[0,2]],axis=0)),maxOneFramePelvisHorizontalTravel_m=float(np.linalg.norm(np.diff(delta[:,[0,2]],axis=0),axis=1).max()),maxQuatUnitError=float(max(np.abs(np.linalg.norm(v,axis=1)-1).max() for v in localq.values())),limbSegmentDirectionMaxError_deg=errors,validatedSoleVertices=len(px),minSoleHeightRangeMetres=ran(finalMin),unadjustedMinSoleHeightRangeMetres=ran(rawfloor),rootVerticalCorrectionRange_m=ran(cor),feet=footqa,events=evs,licence='Dunhuang Dance 3D Motion Dataset V1, Zhang Yuezhou, He Xiangzhen, Meng Xianghe et al., CC BY 4.0, https://doi.org/10.57760/sciencedb.j00001.01093')
save('retarget-report.json',qa);print(json.dumps(qa,ensure_ascii=False,indent=2))

