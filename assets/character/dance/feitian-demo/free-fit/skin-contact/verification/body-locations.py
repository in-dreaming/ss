"""Nontarget coverage and actual intersecting skirt triangle IDs at each worst arm/trunk pose.
Absolute skin and garment intersections are computed separately in the old and new geometry.
"""
import argparse,importlib.util,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('changed_body',HERE/'other-body.py');target=importlib.util.module_from_spec(spec);spec.loader.exec_module(target)
from delta import a,read,ranges
def segments(scene,xyz,ed):
 if len(ed)==0:return []
 p=xyz[ed[:,0]];d=xyz[ed[:,1]]-p;ln=np.linalg.norm(d,axis=1);resp=scene.list_intersections(target.o.core.Tensor(np.ascontiguousarray(np.c_[p,d],'f4')),nthreads=1);i=resp['ray_ids'].numpy().astype(int);hit=resp['t_hit'].numpy();tri=resp['primitive_ids'].numpy();tol=.00005/np.maximum(.0001,ln[i]);sel=(ln[i]>.0001)&(hit>tol)&(hit<1-tol)
 return zip(i[sel],tri[sel])
def owned(tris):
 owner={}
 for i,tri in enumerate(tris):
  for p,q in ((tri[0],tri[1]),(tri[0],tri[2]),(tri[1],tri[2])):
   owner.setdefault(tuple(sorted((p,q))),[]).append(i)
 return owner
def pairs(xyz,body,clothTri,bodyTri,clothIds,skinIds):
 ce=a.edges(clothTri);be=a.edges(bodyTri);ceo=owned(clothTri);beo=owned(bodyTri);bs=a.make_scene(body,bodyTri);cs=a.make_scene(xyz,clothTri);rows=set();bb=[]
 for edge,tr in segments(bs,xyz,ce):
  for src in ceo[tuple(ce[edge])]:rows.add((int(clothIds[src]),int(skinIds[tr])))
 for edge,tr in segments(cs,body,be):
  for src in beo[tuple(be[edge])]:rows.add((int(clothIds[tr]),int(skinIds[src])))
 return rows
def main():
 p=argparse.ArgumentParser();p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('other_report',type=Path);p.add_argument('out',type=Path);q=p.parse_args()
 d=read(q.other_report);target.init(q.before,q.after);times=target.tt; out={}
 def active(x):return bool(x['edges'] or x['depthMm']>.01)
 for name in ['leftArm','rightArm','trunk','headAndNeck']:
  rr=[(v['i'],*v['regions'][name]) for v in d['rows'] if name in v['regions']];key=target.names.index(name)
  new=[i for i,o,n in rr if active(n) and not active(o)];worse=[i for i,o,n in rr if n['depthMm']-o['depthMm']>.5]
  change=lambda v:v[2]['depthMm']-v[1]['depthMm']
  regions=dict(newFromClean=ranges(new,times),increasedOverHalfMm=ranges(worse,times),samples=[])
  if rr:
   representative=set(new[:3]+[max(rr,key=change)[0]]+[max([r for r in rr if first<=times[r[0]]<=last],key=change)[0] for first,last,_ in regions['increasedOverHalfMm']])
   for i,o,n in rr:
    if i not in representative or not active(n):continue
    body=target.skin(i);x0=target.zo[i,target.off[1]:].reshape(-1,3);x1=target.zn[i,target.off[1]:].reshape(-1,3)
    clothIds=np.flatnonzero(np.any(np.any(x0!=x1,axis=1)[target.tri],axis=1));clothTri=target.tri[clothIds]
    lo=np.minimum(x0[clothTri].min((0,1)),x1[clothTri].min((0,1)))-.0002;hi=np.maximum(x0[clothTri].max((0,1)),x1[clothTri].max((0,1)))+.0002;bp=body[a.bodyTri]
    skids=np.flatnonzero(((bp.max(1)>=lo)&(bp.min(1)<=hi)).all(1)&(target.labels==key));skinTri=a.bodyTri[skids]
    if not len(skids):continue
    old=pairs(x0,body,clothTri,skinTri,clothIds,skids);cur=pairs(x1,body,clothTri,skinTri,clothIds,skids)
    of={x for x,y in old};nf={x for x,y in cur};os={y for x,y in old};ns={y for x,y in cur}
    regions['samples'].append(dict(t=float(times[i]),old=o,current=n,sameExactFacePairs=len(old&cur),oldFacePairs=len(old),newFacePairs=len(cur),commonClothFaces=len(of&nf),commonSkinFaces=len(os&ns),oldClothFaces=sorted(of),newClothFaces=sorted(nf),examplesCommon=[list(q) for q in sorted(old&cur)[:8]],examplesNew=[list(q) for q in sorted(cur-old)[:8]]))
  out[name]=regions
 report=dict(sourceSha256=d['sourceSha256'],method='Representative worst pose for each contiguous changed interval over 0.5 mm, global worst per region, and first three newly active samples. Face pairs are real garment source face ID and real body source face ID with at least one bidirectional finite edge crossing. Intervals are consecutive on the sampled timeline; zero length denotes a single sampled time.',samples=len(times),regions=out)
 q.out.write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
