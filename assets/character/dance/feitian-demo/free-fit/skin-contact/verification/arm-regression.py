"""Immediate independent check at exact old non-target regressions; never used to drive the solver."""
import argparse,sys,json,importlib.util,subprocess,tempfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('recheck_world',HERE/'recheck-body-self.py');world=importlib.util.module_from_spec(spec);spec.loader.exec_module(world)
from delta import a,dat,read,sha
def main():
 p=argparse.ArgumentParser()
 for k in ('original','candidate','reference_locations','out'):p.add_argument(k,type=Path)
 p.add_argument('--workers',type=int,default=3);q=p.parse_args()
 m,t,z,off=dat(q.original);n,tt,zz,nof=dat(q.candidate);assert world.eq(m,n) and nof==off and np.array_equal(z[:,:off[1]],zz[:,:off[1]])
 prev=read(q.reference_locations);allT={r['t'] for s in prev['regions'].values() for r in s['samples']};grid={float(v):i for i,v in enumerate(t)};ix=np.array(sorted(grid[k] for k in allT),dtype=int);tri=a.unpack(n['parts'][1]['idx'],'<u4',3)
 details={}
 for side,region in prev['regions'].items():
  details[side]=[]
  for r in region['samples']:
   i=grid[r['t']];face=sorted(set(r['oldClothFaces'])|set(r['newClothFaces']));verts=np.unique(tri[face]); orig=z[i,off[1]:].reshape(-1,3);now=zz[i,off[1]:].reshape(-1,3);d=np.linalg.norm(orig[verts]-now[verts],axis=1)*1000
   details[side].append(dict(t=r['t'],faces=face,vertexCount=len(verts),identicalVertices=int((d==0).sum()),maxOffsetOnFacesMm=round(float(d.max()),5)))
 with tempfile.TemporaryDirectory() as tmp:
  f=Path(tmp);world.cut(q.original,f/'b',ix);world.cut(q.candidate,f/'c',ix)
  cmd=[sys.executable,'-B',str(HERE/'other-body.py'),str(f/'b'),str(f/'c'),str(f/'raw.json'),'--workers',str(q.workers)]
  subprocess.run(cmd,check=True);v=read(f/'raw.json')
 out=dict(referenceLocationSha256=sha(q.reference_locations),faceParityVsOriginal=details,**v);world.write(q.out,out)
if __name__=='__main__':main()
