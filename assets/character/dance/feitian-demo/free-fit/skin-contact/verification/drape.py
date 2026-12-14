"""Screen changes in the angle between neighboring, actually rendered skirt triangles."""
import argparse,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'slit-repair/verification'));from delta import a,dat,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);q=p.parse_args();b,t,z,o=dat(q.before);c,tt,w,h=dat(q.after);assert b['parts']==c['parts'] and np.array_equal(t,tt) and o==h
 tri=a.unpack(b['parts'][1]['idx'],'<u4',3);lookup={}
 for i,face in enumerate(tri):
  for a0,b0 in ((face[0],face[1]),(face[0],face[2]),(face[1],face[2])):lookup.setdefault(tuple(sorted((int(a0),int(b0)))),[]).append(i)
 edge=[];faces=[]
 for ed,ff in lookup.items():
  if len(ff)==2:edge.append(ed);faces.append(ff)
 edge=np.array(edge);faces=np.array(faces);win={'worst':None,'peakSimultaneousOver30deg':None,'peakP95':None,'peakP99':None};rows=[];tot30=0
 def update(k,name,r):
  if win[k] is None or r[name]>win[k][name]:win[k]=r
 def angles(v):
  x=v[tri];n=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);a2=np.linalg.norm(n,axis=1);unit=n/np.maximum(a2[:,None],1e-16);return np.degrees(np.arccos(np.clip(np.sum(unit[faces[:,0]]*unit[faces[:,1]],axis=1),-1,1))),a2
 for i,u in enumerate(t):
  s=z[i,o[1]:].reshape(-1,3);v=w[i,h[1]:].reshape(-1,3)
  if np.array_equal(s,v):continue
  s=s.astype('f8');v=v.astype('f8');old,oa=angles(s);new,na=angles(v);vld=(np.minimum(oa[faces].min(1),na[faces].min(1))>.00002)&(old<150)&(np.linalg.norm(s[edge[:,0]]-s[edge[:,1]],axis=1)>.005)
  ids=np.flatnonzero(vld);delta=np.abs(old[ids]-new[ids]);ix=ids[np.argmax(delta)];r=dict(t=float(u),p95Deg=round(float(np.quantile(delta,.95)),2),p99Deg=round(float(np.quantile(delta,.99)),2),maxDeg=round(float(delta.max()),2),over30deg=int((delta>30).sum()),over15deg=int((delta>15).sum()),edge=edge[ix].tolist(),triangles=faces[ix].tolist(),oldDeg=round(float(old[ix]),2),newDeg=round(float(new[ix]),2));tot30+=r['over30deg']
  for k,name in [('worst','maxDeg'),('peakSimultaneousOver30deg','over30deg'),('peakP95','p95Deg'),('peakP99','p99Deg')]:update(k,name,r)
  rows.append(r)
 result=dict(method='Unoriented normal-angle change across exactly two index-adjacent garment triangles. Reference shared edges must exceed 5 mm, each actual triangle must exceed 10 square mm in both poses, and the reference normal angle must be below 150 degrees to omit sharp sewn edges. This measures fold changes, not physical collision or visual preference.',sourceSha256=c['manifest'],referenceSha256=b['manifest'],captureSha256=sha(q.after/'capture.bin'),referenceCaptureSha256=sha(q.before/'capture.bin'),timeSamples=len(t),changedPoses=len(rows),totalOccurrencesOver30deg=tot30,**win,rows=rows)
 q.out.write_text(json.dumps(result,separators=(',',':')),encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k in ('changedPoses','totalOccurrencesOver30deg','peakP95','peakP99')}))
if __name__=='__main__':main()
