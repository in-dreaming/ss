"""Create a rest-pose material map of Aera's existing lower-limb skin triangles."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ACTOR=HERE.parents[4]/'body/metahuman_hanfu/hanfu-dancer.glb'
NAMES=[side+part for side in ['left','right'] for part in ['Knee','Shank','Ankle','Foot','Toe']]
def load(path):
 raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+n]);buf=raw[28+n:]
 def attr(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];k={'VEC3':3,'VEC4':4,'SCALAR':1,'MAT4':16}[a['type']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);r=np.ndarray((a['count'],k),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',k*dt.itemsize),dt.itemsize)).copy();return r.astype('f')/np.iinfo(dt).max if a.get('normalized') else r
 p=next(p for m in g['meshes'] for p in m['primitives'] if g['materials'][p['material']]['name']=='Body skin');at=p['attributes'];x,j,w,tri=attr(at['POSITION']),attr(at['JOINTS_0']),attr(at['WEIGHTS_0']),attr(p['indices']).reshape(-1,3).astype(np.uint32);skin=g['skins'][0];names=[g['nodes'][i]['name'] for i in skin['joints']];names=[b.lower() for b in names];inv=attr(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);bind={b:np.linalg.inv(inv[i])[:3,3] for i,b in enumerate(names)};return x,j,w,tri,names,bind,hashlib.sha256(raw).hexdigest()
def group(b):
 side=0 if b.endswith('_l') else 1 if b.endswith('_r') else -1
 if side>=0:
  if any(s in b for s in ('upperarm','lowerarm','hand','wrist','pinky','middle','index','ring','thumb')):return 1+side
  if 'thigh' in b:return 3+side
  if any(s in b for s in ('calf','knee','shin','foot','ball','ankle','toe')):return 5+side
 if any(s in b for s in ('head','neck','face','facial','jaw')):return 7
 return 0

def create(path):
 x,j,w,tri,names,bind,sha=load(path); G=np.array([group(b) for b in names])[j];weights=np.stack([((G==i)*w).sum(1) for i in range(8)],axis=1);label=weights[tri].sum(1).argmax(1);center=x[tri].mean(1);region=np.full(len(tri),-1);original=np.zeros(len(tri),bool);extension=np.zeros(len(tri),bool);lowerFirst=np.array([((5 if b.endswith('_l') else 6) if b.endswith(('_l','_r')) and 'toe' in b else group(b)) for b in names])[j];actual=np.stack([((lowerFirst==k)*w).sum(1) for k in range(8)],axis=1)[tri].sum(1).argmax(1)
 for side,lr in enumerate(['l','r']):
  hip,knee,ankle,ball=[bind[tag+'_'+lr] for tag in ('thigh','calf','foot','ball')];thigh=knee-hip;shin=ankle-knee;foot=ball-ankle;foot=foot-shin*(foot@shin)/(shin@shin);prox=((center-hip)@thigh)/(thigh@thigh);q=((center-knee)@shin)/(shin@shin);t=((center-ankle)@foot)/(foot@foot)
  # The pre-existing QA classifier names several toe bones ('middletoe','indextoe','ringtoe') as hands.
  # Use an anatomically ordered classifier for ownership, and keep the old assay as a coverage comparison.
  old=label==5+side;names_mask=np.array([int(b.endswith('_'+lr) and any(a in b for a in ('calf','knee','shin','foot','ball','ankle','toe'))) for b in names])[j];is_lower=(names_mask*w).sum(1)[tri].sum(1)>1.5
  # Majority lower-limb weight plus all previously audited faces and a consistent band of distal thigh skin.
  # Distal thigh supplies the open proximal border well above the knee.
  wanted=old|(actual==5+side)|is_lower|((label==3+side)&(prox>=.74));original|=old;extension|=wanted&~old
  ankle_band=(q>.79)&(t<.32);sub=np.where(q<.18,0,np.where(q<=.79,1,np.where(ankle_band,2,np.where(t>=.96,4,3))));region[wanted]=5*side+sub[wanted]
 faces=np.flatnonzero(region>=0);verts,compact=np.unique(tri[faces].ravel(),return_inverse=True);assert not np.any(original&(region<0)) and not np.any(np.isin(actual,[5,6])&(region<0));assert np.array_equal(verts[compact].reshape(-1,3),tri[faces]);regions=region[faces].astype(int)
 return {'schema':'ss-aera-lower-limb-skin/1','actorSha256':sha,'material':'Body skin','bodyVertexCount':len(x),'bodyTriangleCount':len(tri),'bodyIndexSha256':hashlib.sha256(tri.astype('<u4').tobytes()).hexdigest(),'regionNames':NAMES,'sourceVertexIds':verts.tolist(),'sourceFaceIds':faces.tolist(),'indices':compact.astype(int).tolist(),'regions':regions.tolist(),'restCalibration':{'surface':'Original, unwelded and uninflated Aera skin. Open boundary extends into the distal thigh.','referenceLowerLegFaces':int(original.sum()),'anatomicalLowerLegFaces':int(np.isin(actual,[5,6]).sum()),'previouslyMisclassifiedToeFaces':int((np.isin(actual,[5,6])&~original).sum()),'distalThighFaces':int((extension&~np.isin(actual,[5,6])).sum()),'referenceFacesIncluded':int(np.count_nonzero(original[faces])),'additionalKneeOrToeFaces':int(extension.sum()),'trianglesByRegion':{n:int((regions==k).sum())for k,n in enumerate(NAMES)},'parameterThresholds':{'distalThighStart':.74,'upperShinKneeEnd':.18,'midShinEnd':.79,'footStart':.32,'toeStart':.96},'units':'dimensionless fractions of rest bone vectors'}}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--actor',type=Path,default=ACTOR);p.add_argument('--out',type=Path,default=HERE/'topology.json');a=p.parse_args();res=create(a.actor);a.out.write_text(json.dumps(res,separators=(',',':'))+'\n',encoding='utf8');print(res['restCalibration'])