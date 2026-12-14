"""Measure real visible skirt deformation, independent of the collision objective. Same-pose A/B."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D/'slit-repair/verification'));from delta import dat,a
def measure(old,new,out):
 m,t,z,k=dat(old);n,tt,w,kk=dat(new);assert m['parts']==n['parts'] and k==kk and np.array_equal(t,tt)
 tri=a.unpack(m['parts'][1]['idx'],'<u4',3);edges=a.edges(tri)
 both=[x[:,k[1]:].reshape(len(t),-1,3)for x in (z,w)]
 def lengths(x,ed):return np.linalg.norm(x[ed[:,0]]-x[ed[:,1]],axis=-1)
 def jac(x):return np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]])
 rows=[];es=[];ars=[];worstE=None;smallestE=None
 for i,(b,c) in enumerate(zip(*both)):
  d=np.linalg.norm(c-b,axis=1)*1000;changed=d.max()>1.e-5
  if not changed:continue
  le=lengths(b,edges);lc=lengths(c,edges);act=(d[edges].max(axis=1)>.05)&(le>.005);e=lc[act]/le[act]
  if not len(e):continue
  jb=jac(b);jc=jac(c);ar=np.linalg.norm(jb,axis=1);ar2=np.linalg.norm(jc,axis=1);sel=(ar>.00002)&(d[tri].max(axis=1)>.05)
  arRatio=ar2[sel]/ar[sel];es.append(e);ars.append(arRatio)
  r=dict(t=float(t[i]),maxDisplacementMm=round(float(d.max()),3),edgeP01=float(np.quantile(e,.01)),edgeP50=float(np.quantile(e,.5)),edgeP99=float(np.quantile(e,.99)),totalAreaRatio=float(ar2.sum()/ar.sum()),triangleAreaP01=float(np.quantile(arRatio,.01)))
  rows.append(r)
  for mode in ('min','max'):
   ix=np.flatnonzero(act)[np.argmin(e) if mode=='min' else np.argmax(e)];val=float(lc[ix]/le[ix]);item=dict(ratio=val,t=float(t[i]),vertexIds=edges[ix].tolist(),beforeMm=float(le[ix]*1000),afterMm=float(lc[ix]*1000))
   if mode=='min' and (smallestE is None or val<smallestE['ratio']):smallestE=item
   if mode=='max' and (worstE is None or val>worstE['ratio']):worstE=item
 es=np.concatenate(es);ars=np.concatenate(ars);indexes=[np.argmin(abs(t-s))for s in (3.17,11.77,14.60,19.266474)]
 dp=(both[1]-both[0]);native=np.flatnonzero(abs(t/m['step']-np.rint(t/m['step']))<.00001);assert len(native)==745
 speed=lambda x:np.linalg.norm(np.diff(x[native],axis=0),axis=2).max(axis=1)*1000
 report=dict(afterManifest=n['manifest'],samples=len(t),changedPoses=len(rows),maxDisplacement=max(rows,key=lambda x:x['maxDisplacementMm']),affectedEdgeRatios={str(i):float(np.percentile(es,i))for i in [1,5,50,95,99]},mostShortenedVisibleEdge=smallestE,mostStretchedVisibleEdge=worstE,affectedTriangleAreaRatios={str(i):float(np.percentile(ars,i))for i in [1,5,50,95,99]},minTotalArea=min(rows,key=lambda x:x['totalAreaRatio']),maxTotalArea=max(rows,key=lambda x:x['totalAreaRatio']),peakNativeStepMm=dict(before=float(speed(both[0]).max()),after=float(speed(both[1]).max()),additional=float(speed(dp).max())),anchors=[dict(t=float(t[i]),maxChangeMm=float(np.linalg.norm(dp[i],axis=1).max()*1000))for i in indexes],rows=rows,method='Visible outer skirt plus its garment lining. Report length ratios for edges >5 mm before and affected by >0.05 mm vertex movement; triangle area ratios for triangles >10 square mm before. All ratios compare the same pose before/after.')
 out.write_text(json.dumps(report,separators=(',',':')),encoding='utf8')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for arg in ['before','after','output']:p.add_argument(arg,type=Path)
 q=p.parse_args();measure(q.before,q.after,q.output)
