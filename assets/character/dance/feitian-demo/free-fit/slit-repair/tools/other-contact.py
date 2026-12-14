"""Check additional visible-skirt contacts outside primary thigh audit for changed poses only.
Unchanged skirt + body samples are proven equal before being skipped. Distances/edge counts
are paired against the old mesh, on precisely the same complete Aera pose and triangles."""
from pathlib import Path
import os,sys,json,concurrent.futures,argparse
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D/'verification'))
import audit as a
import numpy as np,open3d as o
def meta(d):return json.loads((Path(d)/'meta.json').read_text(encoding='utf-8-sig'))
def init(b,c):
 global old,ix,co,fac,labels,edgeGroups,regionNames,cl,ce,uv,skinIds,lu
 a.init(Path(c),complete=True);m=meta(b);pairs={round(t,8):i for i,t in enumerate(m['times'])}
 old=np.memmap(Path(b)/'capture.bin','<f4','r',shape=(len(m['times']),a.rows.shape[1]));ix=[pairs.get(round(t,8)) for t in a.M['times']];cl=a.clothes[1].astype('int32');ce=a.edgesBy[1];co=a.cuts[-1]
 def region(n):
  if 'thigh' in n:return 0
  side=n[-1:] if n.endswith(('_l','_r')) else '-'
  if ('calf' in n or 'foot' in n or 'ball' in n or 'toe' in n) and side in 'lr':return 1+(side=='r')
  if ('pelvis' in n or 'spine' in n or 'root'==n):return 3
  if any(z in n for z in ('upperarm','lowerarm','hand','index','pinky','thumb','middle','ring')):return 4
  return 5
 regionNames=['thigh','leftLowerLegFoot','rightLowerLegFoot','pelvisTorso','armsHands','other'];tags=np.array([region(n) for n in a.M['boneNames']])[a.J];s=np.zeros((len(tags),6),np.float32)
 for g in range(6):s[:,g]=np.where(tags==g,a.W,0).sum(axis=1)
 labels=s[a.bodyTri].sum(axis=1).argmax(axis=1)
 # Legs, hips, torso and arms suffice; face/head cannot plausibly touch these poses but all triangles are tested.
 fac=[a.bodyTri[labels==k] for k in range(6)];edgeGroups=[a.edges(f) for f in fac]
 tm=json.loads((D/'garment/transfer.json').read_text());buf=(D/'garment/transfer.bin').read_bytes();p=tm['split-skirt'];n=p['n'];q=np.frombuffer(buf,'<u2',count=3*n,offset=p['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',count=3*n,offset=p['w']).reshape(-1,3);uv=np.c_[((q//33)*w).sum(1),((q%33)*w).sum(1)][cl].mean(1)
def selfhits(z):
 mesh=o.geometry.TriangleMesh(o.utility.Vector3dVector(z.astype('f8')),o.utility.Vector3iVector(cl))
 hits=np.asarray(mesh.get_self_intersecting_triangles()).reshape(-1,2)
 if len(hits):
  # Opposing shell/trim seams on the same patch are intentional. Count only distant material patches.
  delta=np.abs(uv[hits[:,0]]-uv[hits[:,1]]);hits=hits[(delta[:,0]>1.6)|(delta[:,1]>3.5)]
 return len(hits)
def run(i):
 j=ix[i];m=a.M;t=m['times'][i]
 if j is None:return None
 p=a.rows[i];q=old[j]
 if not np.array_equal(p[:co],q[:co]):raise RuntimeError('Body or ribbon differences at '+str(t))
 if np.array_equal(p[co:],q[co:]):return {'t':t,'same':True}
 bm,world,_,_,s=np.split(p,a.cuts);v=np.zeros((len(a.J),4),np.float32);B=bm.reshape(-1,4,4)
 for k in range(4):v+=a.W[:,k,None]*np.einsum('ij,ijk->ik',a.hom,B[a.J[:,k]],optimize=False)
 skin=np.ascontiguousarray((v@world.reshape(4,4))[:,:3]);before=q[co:].reshape(-1,3);after=s.reshape(-1,3)
 changed=np.any(before!=after,axis=1);changedFaces=cl[np.any(changed[cl],axis=1)];used=np.unique(changedFaces)
 # All other triangles are equal. Restrict candidate ray queries to paired changed triangles.
 lo=np.minimum(before[used].min(0),after[used].min(0))-.0002;hi=np.maximum(before[used].max(0),after[used].max(0))+.0002
 adj=a.edges(changedFaces);groups=[]
 for gi in range(1,6):
  f=fac[gi]
  if not len(f):continue
  verts=skin[f];mask=((verts.max(1)>=lo)&(verts.min(1)<=hi)).all(1);near=f[mask];groups.append((gi,(a.make_scene(skin,near),a.edges(near)) if len(near) else None))
 def calc(z):
  surf=a.make_scene(z,changedFaces);row={'remoteSelfTrianglePairs':selfhits(z) if changed.sum()>12 else None}
  for gi,near in groups:
   edgeHits=0
   if near:
    region,M=near;edgeHits=len(a.cast_edges(surf,skin,M)[0])+len(a.cast_edges(region,z,adj)[0])
   row[regionNames[gi]]=[edgeHits,0]
  return row
 return {'t':t,'before':calc(before),'after':calc(after)}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('candidate');p.add_argument('out');p.add_argument('--workers',type=int,default=5);p.add_argument('--focus',action='store_true');u=p.parse_args();ts=meta(u.candidate)['times'];ids=range(len(ts)) if not u.focus else sorted({min(range(len(ts)),key=lambda i:abs(ts[i]-t)) for t in [14.06,14.3,14.6,14.9,15.2,15.5,15.65]});rs=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=u.workers,initializer=init,initargs=(u.base,u.candidate)) as ex:
  for r in ex.map(run,ids,chunksize=6):
   if r:rs.append(r)
 changed=[r for r in rs if not r.get('same')];summary={}
 for g in ['leftLowerLegFoot','rightLowerLegFoot','pelvisTorso','armsHands','other']:
  pairs=[(r['t'],r['before'][g],r['after'][g]) for r in changed if g in r['before']];h=lambda x:x[0]>0 or x[1]>.05
  summary[g]=dict(new=[t for t,b,c in pairs if not h(b) and h(c)],removed=sum(1 for t,b,c in pairs if h(b) and not h(c)),moreCrossingEdges=sum(1 for t,b,c in pairs if c[0]>b[0]),maxChangeInEdgeCount=max((c[0]-b[0] for t,b,c in pairs),default=0))
 measured=[r for r in changed if r['before']['remoteSelfTrianglePairs'] is not None]
 out=dict(paired=len(rs),unchanged=len(rs)-len(changed),changed=len(changed),summary=summary,selfTrianglePairs=dict(beforeMax=max((r['before']['remoteSelfTrianglePairs'] for r in measured),default=0),afterMax=max((r['after']['remoteSelfTrianglePairs'] for r in measured),default=0),numHigher=sum(r['after']['remoteSelfTrianglePairs']>r['before']['remoteSelfTrianglePairs'] for r in measured)),notes='Body and skirt byte-identical samples skipped. Only modified triangles need rechecking. Bidirectional skin/skirt crossings tested on calf-foot, torso, arms and other surfaces; depths are outside the scope of this secondary check. Self pairs on the full skirt counted for poses with >12 moved vertices; exploratory, not distinct folds.',rows=changed);Path(u.out).write_text(json.dumps(out,separators=(',',':')),encoding='utf8');print(json.dumps({k:v for k,v in out.items() if k not in ['rows','notes']})[:2400])
