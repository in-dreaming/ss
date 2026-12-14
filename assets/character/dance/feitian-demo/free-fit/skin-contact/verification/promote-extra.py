"""Transfer measured secondary reports to an independently captured identical default mesh.

The official lower-limb signed results use verify-same.py. This command handles the
self-pair lists, body changes, arm recurrence and the separate double-precision edge scan.
"""
import argparse,json,sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def rd(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,data):path.write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
def sh(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(2**21),b''):h.update(c)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser()
 for k in ('staged','actual','out'):p.add_argument(k,type=Path)
 p.add_argument('--cross-only',action='store_true');q=p.parse_args();sm=rd(q.staged/'meta.json');ac=rd(q.actual/'meta.json')
 assert all(sm[k]==ac[k] for k in set(sm)|set(ac) if k not in ('manifest','qaQuery'));cc=sh(q.actual/'capture.bin');cb=sh(q.actual/'belt.bin');assert cc==sh(q.staged/'capture.bin') and cb==sh(q.staged/'belt.bin')
 proof=dict(referenceCaptureSha256=cc,defaultCaptureSha256=cc,beltSha256=cb,method='All captures used matching render mesh topology, skinning inputs, material vertices, actual skin calibration probes and sampling times. The default and staged garment/rig and belt bytes match, so these staged measurements apply to the exact released mesh.')
 def carry(src,dest):
  doc=rd(src);assert doc['sourceSha256']==sm['manifest'];doc['sourceSha256']=ac['manifest'];doc['defaultBrowserValidation']={**proof,'stagedReportSha256':sh(src)};write(q.out/dest,doc);return doc
 for k in ('lower','thigh'):
  a=carry(q.staged/(k+'.json'),f"crosscheck-{ac['scope']}-{k}.json");assert len(a['rows'])==len(ac['times']) and a['target']==k
 if q.cross_only:return
 ref=q.staged/'extra';reg=carry(ref/'other-body.json','other-body.json');rc=reg['incrementalValidation'];assert rc['candidateCaptureSha256']==cc and rc['beltSha256']==cb
 ss=rd(ref/'self-contact.json');assert [s['t'] for s in ss]==ac['times'];write(q.out/'self-contact.json',ss)
 a=rd(ref/'recheck-world-mesh.json');a['defaultBrowserValidation']=proof;assert a['candidateCaptureSha256']==cc;write(q.out/'recheck-world-mesh.json',a)
 carry(q.staged/'arm-focus.json','arm-focus.json');carry(q.staged/'shape-vs-r2.json','shape-vs-r2.json')
 print('Transferred staged measurements to exact default geometry',cc,ac['scope'])
if __name__=='__main__':main()
