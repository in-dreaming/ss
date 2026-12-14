"""Verify that pre-existing ribbon contacts are unchanged on the independent holdout."""
from pathlib import Path
import argparse,sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'slit-repair/verification'));from delta import dat,sha,read
def main():
 p=argparse.ArgumentParser()
 for k in ('baseline','current','tested_old','tested_current','out'):p.add_argument(k,type=Path)
 q=p.parse_args();m,t,z,s=dat(q.baseline);n,u,zz,ss=dat(q.current);old=read(q.tested_old);new=read(q.tested_current)
 assert np.array_equal(t,u) and s==ss and old['sourceSha256']==m['manifest'] and new['sourceSha256']==n['manifest']
 assert all(m[k]==n[k] for k in ('base','j','w','i','parts','probes','bind','boneNames','jointNames','step'));assert np.array_equal(z[:,:s[1]],zz[:,:s[1]]) and sha(q.baseline/'belt.bin')==sha(q.current/'belt.bin')
 assert new['samples']==len(t)==len(new['rows']) and old['auditSha256']==new['auditSha256'] and old['coverage']==new['coverage']
 contact=lambda side:side['garmentEdges']+side['skinEdges'] or max(side['patchDepthMm'],side['vertexDepthMm'])>.01
 measured={row['t']:row for row in old['rows']};active=[]
 for row in new['rows']:
  if any(contact(v) for v in row['ribbon'].values()):
   assert row['t'] in measured and row['ribbon']==measured[row['t']]['ribbon'];active.append({'t':row['t'],'frame':row['frame'],'ribbon':row['ribbon']})
 report=dict(sourceSha256=n['manifest'],beforeSha256=m['manifest'],identicalRigAndRibbonPoses=len(t),beforeCaptureSha256=sha(q.baseline/'capture.bin'),afterCaptureSha256=sha(q.current/'capture.bin'),beforeReportSha256=sha(q.tested_old),currentReportSha256=sha(q.tested_current),method='Actual browser rig, ribbon vertices, topology, skinning and belt agree on every holdout pose. Each active ribbon-to-lower-limb row was independently recalculated from its original baseline capture; old and current measured values must exactly match.',preexistingContactRows=active)
 q.out.write_text(json.dumps(report,indent=2),encoding='utf8');print(len(t),[(r['t'], max(max(v['vertexDepthMm'],v['patchDepthMm']) for v in r['ribbon'].values())) for r in active])
if __name__=='__main__':main()
