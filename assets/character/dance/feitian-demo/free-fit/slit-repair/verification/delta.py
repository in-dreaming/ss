"""Bit-identical old & new world positions may reuse the previous exact geometry check.
All changed frames run the same verifier again. Run with Python 3.12, numpy, Open3D."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,base64,concurrent.futures as F,hashlib,json,sys,subprocess,tempfile,shutil
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'verification'));import audit as a
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dat(d):
 m=read(d/'meta.json');t=np.array(m['times']);p=len(m['boneNames'])*16+16+len(m['jointNames'])*3; nr,ns=[k['n']*3 for k in m['parts']];s=p+nr+ns
 z=np.memmap(d/'capture.bin','<f4','r',shape=(len(t),s))
 return m,t,z,(p,p+nr,s)
def ranges(idx,ts):
 out=[];tmp=[]
 for i in idx:
  if tmp and i!=tmp[-1]+1:out.append(tmp);tmp=[]
  tmp.append(i)
 if tmp:out.append(tmp)
 return [[float(ts[g[0]]),float(ts[g[-1]]),len(g)] for g in out]
def pack(values,ts):
 y=np.array(values);i=np.argmax(y,axis=0)
 return {'max':round(float(y[i]),6),'time':float(ts[i]),'p95':round(float(np.quantile(y,.95)),6),'p99':round(float(np.quantile(y,.99)),6)}
def load(ref):j=read(ref);return j.get('frames',j.get('rows'))
def diff_frames(old,new,ts):
 out={}
 for k in ('skirtThigh','ribbonArm'):
  out[k]={}
  for side in ('left','right'):
   o=[x[k][side] for x in old];n=[x[k][side] for x in new]
   def h(v):return bool(v['garmentEdges']+v['skinEdges']) or v['maxDepthMm']>.01
   def deep(v):return max(v['maxDepthMm'],v.get('patchDepthMm',0))
   oc=np.array(list(map(h,o)));nc=np.array(list(map(h,n)));od=np.array(list(map(deep,o)));nd=np.array(list(map(deep,n)));delta=nd-od
   r=dict(previousContactSamples=int(oc.sum()),candidateContactSamples=int(nc.sum()),newlyContactingSamples=int((~oc&nc).sum()),resolvedSamples=int((oc&~nc).sum()),remaining=int((oc&nc).sum()),newContactRuns=ranges(np.flatnonzero(~oc&nc),ts),currentContactRuns=ranges(np.flatnonzero(nc),ts),depthWorseSamplesTolerance01mm=int((delta>.01).sum()),depthReallyWorseSamplesTolerance1mm=int((delta>1).sum()),peakDepthMm=pack(nd,ts),maxDepthIncreaseMm=pack(np.maximum(0,delta),ts),beforePeakDepthMm=pack(od,ts))
   if k=='ribbonArm':r['maxWindingChangeDeg']=float(max(abs(x['windingDeg']-y['windingDeg']) for x,y in zip(o,n)))
   out[k][side]=r
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('old_report',type=Path);p.add_argument('report',type=Path);p.add_argument('difference',type=Path);p.add_argument('--workers',type=int,default=7);p.add_argument('--force',action='store_true');p.add_argument('--verified-report',type=Path);p.add_argument('--verified-capture',type=Path);q=p.parse_args()
 m0,t0,z0,s0=dat(q.old);m1,ts,z1,s1=dat(q.new);assert np.array_equal(ts,t0) and s0==s1
 for k in ('j','w','base','i','bind','boneNames','jointNames','parts'):assert m0[k]==m1[k], k+' changed; recalibrate comparison'
 og=load(q.old_report);assert len(og)==len(ts) and all(x['t']==y for x,y in zip(og,ts))
 beforeSrc=read(q.old_report).get('sourceSha256')
 if beforeSrc:
  for k in beforeSrc:assert m0['manifest'][k]==beforeSrc[k],k+' baseline snapshot mismatch'
 changed=np.any(z0!=z1,axis=1); report={'sampleCount':len(ts),'identicalCapturedPoses':int((~changed).sum()),'changedCapturedPoses':int(changed.sum()),'changedRuns':ranges(np.flatnonzero(changed),ts)}
 for label,lo,hi in [('skinningAndArms',0,s0[0]),('ribbon',s0[0],s0[1]),('skirt',s0[1],s0[2])]:
  diff=(z1[:,lo:hi]-z0[:,lo:hi]);m=np.abs(diff).max(axis=1) if label=='skinningAndArms' else np.linalg.norm(diff.reshape(len(ts),-1,3),axis=-1).max(axis=1)*1000
  report[label+'Change'+('' if label=='skinningAndArms' else 'Mm')]=pack(m,ts)
 n=m0['beltVertexCount']; assert n==m1['beltVertexCount'];bo=np.memmap(q.old/'belt.bin','<f4','r',shape=(len(ts),n,3));bn=np.memmap(q.new/'belt.bin','<f4','r',shape=bo.shape)
 bdiff=np.linalg.norm(bn-bo,axis=-1)*1000
 report['belt']={'vertices':n,'poseVertexMeasurements':bdiff.size,'maxDisplacementMm':pack(bdiff.max(1),ts),'changedPoses':int(np.any(bdiff>0,axis=1).sum()),'baselineSha256':sha(q.old/'belt.bin'),'candidateSha256':sha(q.new/'belt.bin')}
 idxs=np.arange(len(ts)) if q.force else np.flatnonzero(changed)
 if q.old_report.name=='contact.json':
  verifier=read(q.old_report).get('auditSha256',{});assert all(sha((ROOT/'verification')/k)==v for k,v in verifier.items() if Path(k).name not in ('gather.cjs',)), 'Different verifier; run both sides afresh'
 rows=og[:];print('poses',len(rows),'remeasure',len(idxs),'changed runs',report['changedRuns'],flush=True)
 if q.verified_report:
  assert q.verified_capture is not None; tracked=read(q.verified_report); vm,vt,vz,vs=dat(q.verified_capture)
  for key in ('times','bind','j','w','i','base','boneNames','jointNames','parts'):assert vm[key]==m1[key],key
  assert tracked['sourceSha256']==vm['manifest'] and np.array_equal(vz,z1) and sha(q.verified_capture/'belt.bin')==sha(q.new/'belt.bin')
  rows=load(q.verified_report);assert len(rows)==len(ts)
 elif len(idxs):
  if q.workers==1:
   a.init(q.new,complete=True)
   for i in idxs:rows[i]=a.run_one(i)
  else:
   with F.ProcessPoolExecutor(max_workers=q.workers,initializer=a.init,initargs=(q.new,True)) as ex:
    for i,x in zip(idxs,ex.map(a.run_one,idxs,chunksize=5)):rows[i]=x
 report['contactChanges']=diff_frames(og,rows,ts)
 support={'baselineRenderSnapshotSha256':sha(q.old/'capture.bin'),'newRenderSnapshotSha256':sha(q.new/'capture.bin'),'baselineReportSha256':sha(q.old_report),'matchingPoses':int((~changed).sum()),'retainedIdentical':not q.force,'method':'Exactly equal skeleton, arm, skirt and ribbon bytes may reuse known verdict. Recast actual skin triangles and measure patch interiors for every changed pose.'}
 if q.verified_report:support.update(independentlyMeasuredCandidateReportSha256=sha(q.verified_report),independentlyMeasuredCandidateCaptureSha256=sha(q.verified_capture/'capture.bin'),exactFinalBrowserVertexMatch=True)
 if m1['scope']=='half':
  with tempfile.TemporaryDirectory() as tmp:
   a.dump(Path(tmp)/'validated.json',{'sourceSha256':m1['manifest'],'skinTriangles':108820,'frameIds':[0,len(rows)],'rows':rows})
   cp=subprocess.run([sys.executable,str(ROOT/'verification/audit.py'),str(q.new),str(q.report),'--merge',tmp],capture_output=True,text=True)
   if cp.returncode:raise RuntimeError(cp.stderr)
  j=read(q.report);j['differentialValidation']=support; j['auditSha256']['../slit-repair/verification/gather.cjs']=sha(HERE/'gather.cjs');j['auditSha256']['../slit-repair/verification/delta.py']=sha(Path(__file__));a.dump(q.report,j)
 else:a.dump(q.report,dict(sourceSha256=m1['manifest'],rows=rows,differentialValidation=support))
 report['provenance']=support
 # Actual outer/lining garment lengths, relative to the baseline at the identical pose.
 co=a.unpack(m0['parts'][1]['idx'],'<u4',3);ed=a.edges(co);sk0=z0[:,s0[1]:].reshape(len(ts),-1,3);sk1=z1[:,s0[1]:].reshape(len(ts),-1,3);shape=[]
 for i in np.flatnonzero(changed):
  old=sk0[i];new=sk1[i];e0=np.linalg.norm(old[ed[:,0]]-old[ed[:,1]],axis=1);e1=np.linalg.norm(new[ed[:,0]]-new[ed[:,1]],axis=1);valid=e0>=.005;ratio=e1[valid]/e0[valid];q1=np.argmax(ratio)
  c0=np.cross(old[co[:,1]]-old[co[:,0]],old[co[:,2]]-old[co[:,0]]);c1=np.cross(new[co[:,1]]-new[co[:,0]],new[co[:,2]]-new[co[:,0]]);l0=np.linalg.norm(c0,axis=1);l1=np.linalg.norm(c1,axis=1);same=l0>.00002
  shape.append(dict(t=float(ts[i]),maxGarmentDisplacementMm=round(np.max(np.linalg.norm(new-old,axis=1)).item()*1000,3),p01EdgeFactor=round(float(np.quantile(ratio,.01)),4),p99EdgeFactor=round(float(np.quantile(ratio,.99)),4),maxEdgeFactor=round(float(ratio[q1]),4),maxEdgeBaselineMm=round(float(e0[valid][q1]*1000),2),maxEdgeNewMm=round(float(e1[valid][q1]*1000),2),minAreaFactor=round(float(np.min(l1[same]/l0[same])),4)))
 report['deformation']=shape
 f=np.flatnonzero(abs(ts/m1['step']-np.rint(ts/m1['step']))<1e-5)
 if len(f)>1:
  delta=sk1[f]-sk0[f];velocity=np.linalg.norm(np.diff(delta,axis=0),axis=-1).max(axis=1)*1000;speed0=np.linalg.norm(np.diff(sk0[f],axis=0),axis=-1).max(axis=1)*1000;speed1=np.linalg.norm(np.diff(sk1[f],axis=0),axis=-1).max(axis=1)*1000
  report['temporal']={'maxDifferenceInDisplacementMmPerNativeFrame':pack(velocity,ts[f[1:]]),'maxBaselineVertexStepMm':pack(speed0,ts[f[1:]]),'maxCandidateVertexStepMm':pack(speed1,ts[f[1:]])}
 q.difference.write_text(json.dumps(report,indent=2),encoding='utf8')
 print(json.dumps({k:report[k] for k in ('changedCapturedPoses','changedRuns','belt','contactChanges')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
