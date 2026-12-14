"""Check all ribbon vertices, including body areas outside the primary arm/leg audit.
Run against a deterministic verification/gather.cjs snapshot. Designed for supplementary QA."""
import sys, json, argparse, concurrent.futures, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verification'))
import audit as A
import numpy as np
import open3d as o3
def add_face_skin():
 # Body and Face skin on this export share bindMatrix, world conversion matrix and skeleton.
 # Seven actual Three.js vertices at five poses independently test the reconstruction.
 global face_start,probes
 here=Path(__file__).resolve();p=here.parents[4]/'body/metahuman_hanfu/hanfu-dancer.glb'
 raw=p.read_bytes();n=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+n]);data=raw[28+n:]
 def attrib(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];k={'VEC3':3,'VEC4':4,'SCALAR':1}[a['type']];dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);return np.ndarray((a['count'],k),dtype,buffer=data,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',k*dtype.itemsize),dtype.itemsize)).copy()
 pr=next(pr for m in g['meshes'] for pr in m['primitives'] if g['materials'][pr['material']]['name']=='Face skin'); at=pr['attributes'];pts=attrib(at['POSITION']);j=attrib(at['JOINTS_0']);w=attrib(at['WEIGHTS_0']);idx=attrib(pr['indices']).ravel().reshape(-1,3);face_start=len(A.J)
 A.hom=np.concatenate((A.hom,np.pad(pts,((0,0),(0,1)),constant_values=1)@np.array(A.M['bind'],np.float32).reshape(4,4)))
 A.J=np.concatenate((A.J,j));A.W=np.concatenate((A.W,w));A.bodyTri=np.concatenate((A.bodyTri,idx+face_start));rv=A.read(here.parents[1]/'evidence/face-reference.json');assert len(pts)==rv['count'];probes={b['frame']:b['verts'] for b in rv['rows']}
def init(snapshot):
 global anchorRows
 A.init(Path(snapshot));add_face_skin()
 proxy=A.read(Path(__file__).resolve().parents[1]/'garment/proxy.json')
 start,n=proxy['sections']['ribbon']; rp=proxy['layout']['ribbon']; pins=np.array(proxy['pins'][start:start+n]).reshape(rp['rows'],rp['columns']); anchorRows=[round(i*(len(A.ribbonPath)-1)/(rp['rows']-1)) for i in np.flatnonzero(np.any(pins,axis=1))]
def run(ii):
  t=A.M['times'][ii]
  bm,wm,js,raw,s=np.split(A.rows[ii],A.cuts); bone=bm.reshape(-1,4,4); v=np.zeros((len(A.J),4),np.float32)
  for k in range(4): v+=A.W[:,k,None]*np.einsum('ij,ijk->ik',A.hom,bone[A.J[:,k]],optimize=False)
  body=np.ascontiguousarray((v@wm.reshape(4,4))[:,:3]);fr=t/A.M['step'];f=round(fr)
  if abs(fr-f)<1e-5 and f in probes:
   err=max(np.linalg.norm(body[face_start+i]-xyz) for i,*xyz in probes[f]);assert err<.0002, (f,err)
  P=raw.reshape(-1,3); sc=A.make_scene(body,A.bodyTri)
  inp=o3.core.Tensor(np.ascontiguousarray(P)); closest=sc.compute_closest_points(inp,nthreads=1);normals=closest['primitive_normals'].numpy();base=closest['points'].numpy();direction=P-base;ds=np.linalg.norm(direction,axis=1);into=np.einsum('ij,ij->i',direction,normals)<0; inside=np.zeros(len(P),bool)
  if into.any():inside[into]=sc.compute_occupancy(o3.core.Tensor(np.ascontiguousarray(P[into])),nthreads=1,nsamples=3).numpy()>.5
  signed=np.where(inside,-ds,ds)*1000.;worst=int(np.argmin(signed));tri=A.bodyTri[closest['primitive_ids'].numpy()[worst]];W=np.zeros(len(A.M['boneNames']));np.add.at(W,A.J[tri].ravel(),A.W[tri].ravel());
  ordered=np.array([np.mean(signed[r]) for r in A.ribbonPath]); idx=int(np.argmin(ordered));return dict(t=t,ribbonVerticesInside2mm=int((signed< -2).sum()),ribbonVerticesInside10mm=int((signed< -10).sum()),deepestMm=round(float(max(0,-signed.min())),2),nearestJoint=A.M['boneNames'][W.argmax()],nearestRow=idx,nearestRowMeanSignedMm=round(float(ordered[idx]),2),minAnchorSurfaceGapMm=[round(float(np.min(np.abs(signed[A.ribbonPath[i]]))),2) for i in anchorRows],meanAnchorSignedMm=[round(float(ordered[i]),2) for i in anchorRows])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('snapshot');p.add_argument('output');p.add_argument('--mode',default='all');p.add_argument('--workers',type=int,default=4);q=p.parse_args()
 meta=A.read(Path(q.snapshot)/'meta.json'); ts=meta['times']; indices=[i for i,t in enumerate(ts) if q.mode not in ('spots','survey') or abs(t-11.78)<.004 or abs(t-6.5)<.003 or abs(t-11.97)<.000001 or t==0 or (q.mode=='survey' and (i%16==0 or 11.60<=t<=11.97))]
 if q.workers==1:
  init(q.snapshot);r=list(map(run,indices))
 else:
  with concurrent.futures.ProcessPoolExecutor(max_workers=q.workers,initializer=init,initargs=(q.snapshot,)) as ex:r=list(ex.map(run,indices,chunksize=12))
 def brief(rows):
  return dict(sampleCount=len(rows),max=max(rows,key=lambda z:z['deepestMm']),samplesOver2mm=sum(x['ribbonVerticesInside2mm']>0 for x in rows),samplesOver10mm=sum(x['ribbonVerticesInside10mm']>0 for x in rows),medianOfAnchorMinGapMm=round(float(np.median([i['minAnchorSurfaceGapMm'] for i in rows])),2))
 out=dict(sourceSha256=meta['manifest'],turn=brief([v for v in r if 11.60<=v['t']<=11.97]),method='All displayed ribbon vertices against unmasked Body skin and Face skin together, including the neck cover. A vertex is inside only if its nearest primitive normal and three-ray occupancy agree. Closest joint indicates regional skin weights. Includes areas beyond the primary arm check.',sampleCount=len(r),max=max(r,key=lambda z:z['deepestMm']),samplesOver10mm=sum(x['ribbonVerticesInside10mm']>0 for x in r),maxOfAnchorMinGapMm=max(max(i['minAnchorSurfaceGapMm']) for i in r),medianOfAnchorMinGapMm=round(float(np.median([i['minAnchorSurfaceGapMm'] for i in r])),2),frames=r);Path(q.output).write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')),encoding='utf8');print(json.dumps({k:v for k,v in out.items() if k not in ['method','frames','sourceSha256']},ensure_ascii=False))
