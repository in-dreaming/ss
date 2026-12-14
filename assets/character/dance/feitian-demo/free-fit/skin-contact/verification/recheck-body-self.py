"""Recheck all changed browser poses for garment self-intersection and other-body contact.

Only reuse rows after proving exact agreement of animation, posed inputs and the entire
garment. Rebuild modified-pose results against the original baseline with the same scanners.
"""
from pathlib import Path
import argparse,json,hashlib,sys,subprocess,tempfile
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'slit-repair/verification'));from delta import dat,sha,read
def write(path,value):path.write_text(json.dumps(value,separators=(',',':')),encoding='utf8')
def eq(a,b):
 return all(a[k]==b[k] for k in ('times','step','i','j','w','bind','boneNames','base','probes','jointNames','parts','beltVertexCount'))
def cut(src,dest,ii):
 dest.mkdir(exist_ok=True);m,t,z,_=dat(src);m['scope']='subset of independently captured '+m['scope'];m['times']=t[ii].tolist();write(dest/'meta.json',m)
 np.asarray(z[ii],dtype='<f4').tofile(dest/'capture.bin');b=np.memmap(src/'belt.bin','<f4','r',shape=(len(t),m['beltVertexCount']*3));np.asarray(b[ii],dtype='<f4').tofile(dest/'belt.bin')
def summarize(rows):
 ans={};hit=lambda v:v['edges']>0 or v['depthMm']>.01
 for name in sorted({k for r in rows for k in r['regions']}):
  rr=[(r['i'],r['t'],*r['regions'][name]) for r in rows if name in r['regions']];fresh=[r for r in rr if hit(r[3]) and not hit(r[2])];ds=lambda r:r[3]['depthMm']-r[2]['depthMm']
  ans[name]=dict(previousContactPoses=sum(hit(o) for _,_,o,v in rr),newContactPoses=sum(hit(v) for _,_,o,v in rr),newWhereClean=len(fresh),changedPosesWorseByOver05mm=sum(ds(r)>.5 for r in rr),maxDepthIncreaseMm=max(0,max(map(ds,rr))),maxNewDepthMm=max(r[3]['depthMm'] for r in rr),maxOldDepthMm=max(r[2]['depthMm'] for r in rr),newContactExamples=fresh[:3],worstExample=max(rr,key=ds))
 return ans
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('baseline_capture','reference_capture','candidate_capture','reference_others','reference_self','reference_motion','out'):p.add_argument(k,type=Path)
 p.add_argument('--workers',type=int,default=6);q=p.parse_args();q.out.mkdir(exist_ok=True,parents=True)
 m,t,z,of=dat(q.baseline_capture);ref,rt,rz,rf=dat(q.reference_capture);new,nt,nz,nf=dat(q.candidate_capture)
 assert eq(m,ref) and eq(m,new) and of==rf==nf;assert np.array_equal(z[:,:of[1]],nz[:,:of[1]]) and np.array_equal(z[:,:of[1]],rz[:,:of[1]])
 common=sha(q.baseline_capture/'belt.bin');assert common==sha(q.reference_capture/'belt.bin')==sha(q.candidate_capture/'belt.bin')
 mot=read(q.reference_motion);assert mot['baselineCaptureSha256']==sha(q.baseline_capture/'capture.bin') and mot['captureSha256']==sha(q.reference_capture/'capture.bin') and mot['sourceSha256']==ref['manifest']
 refO=read(q.reference_others);assert refO['sourceSha256']==ref['manifest'] and refO['baselineSourceSha256']==m['manifest'] and refO['calibrationSha256']==sha(ROOT/'skin-contact/calibration/topology.json')
 ss=read(q.reference_self);assert [r['t'] for r in ss]==nt.tolist()
 ix=np.flatnonzero(np.any(rz!=nz,axis=1));print('Strictly identical',len(t)-len(ix),'retesting full original and candidate skirt',len(ix),flush=True)
 if len(ix):
  with tempfile.TemporaryDirectory() as root:
   path=Path(root);cut(q.baseline_capture,path/'b',ix);cut(q.candidate_capture,path/'n',ix);run=lambda args:subprocess.run([sys.executable,'-B',*map(str,args)],check=True)
   run([ROOT/'slit-repair/verification/self-skin.py',path/'b',path/'n',path/'self.json']);ss2=read(path/'self.json');assert [r['t'] for r in ss2]==nt[ix].tolist()
   for i,r in zip(ix,ss2):ss[i]=r
   write(q.out/'self-contact.json',ss)
   run([HERE/'other-body.py',path/'b',path/'n',path/'other.json','--workers',q.workers])
   nr=read(path/'other.json');selected=set(map(int,ix));rows=[r for r in refO['rows'] if r['i'] not in selected]
   for r in nr['rows']:
    r['i']=int(ix[r['i']]);assert t[r['i']]==r['t'];rows.append(r)
   rows.sort(key=lambda r:r['i'])
 else: rows=refO['rows']
 receipt=dict(referenceCaptureSha256=mot['captureSha256'],baselineCaptureSha256=mot['baselineCaptureSha256'],candidateCaptureSha256=sha(q.candidate_capture/'capture.bin'),referenceOtherReportSha256=sha(q.reference_others),referenceSelfReportSha256=sha(q.reference_self),sampleCount=len(t),changedPoses=len(ix),changedTimes=t[ix].tolist(),identicalPoses=len(t)-len(ix),beltSha256=common)
 refO.update(sourceSha256=new['manifest'],newCache=new['manifest']['physics/positions.i16.bin'],summary=summarize(rows),testedChangedPoses=int(np.any(z!=nz,axis=1).sum()),rows=rows,incrementalValidation=receipt)
 write(q.out/'other-body.json',refO);write(q.out/'self-contact.json',ss);write(q.out/'recheck-world-mesh.json',receipt)
if __name__=='__main__':main()
