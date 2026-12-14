"""Refuse to reuse a shoulder test unless the final player emitted bit-identical body and ribbon samples.
Usage: python tools/carry-ribbon-evidence.py SOURCE_CAPTURE FINAL_CAPTURE SOURCE_RESULT OUT
"""
from pathlib import Path
import hashlib,json,sys,numpy as np
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def digest(d):
 m=read(d/'meta.json');h=hashlib.sha256()
 for k in ('times','jointNames','boneNames','base','w','j','i','bind','parts'):
  h.update(json.dumps(m[k],separators=(',',':'),sort_keys=True).encode('utf8'))
 assert [x['name'] for x in m['parts']]==['long-ribbon','split-skirt']
 step=16*len(m['boneNames'])+16+3*len(m['jointNames'])+3*sum(k['n'] for k in m['parts']);data=np.memmap(d/'capture.bin','<f4','r',shape=(len(m['times']),step))
 for row in data:h.update(memoryview(row[:step-3*m['parts'][1]['n']]).cast('B'))
 return h.hexdigest(),m
a,b,result,out=map(Path,sys.argv[1:]);x,original=digest(a);y,final=digest(b);q=read(result)
assert x==y and len(final['times'])==q['sampleCount'] and [r['t'] for r in q['frames']]==final['times'],'Rendered ribbon, pose matrices or geometry changed; rerun tools/ribbon-body.py on final capture'
assert q['sourceSha256']==original['manifest'],'Source result does not match captured source inputs'
q['provenance']={'bodyAndRibbonStateSha256':x,'frameTimes':len(final['times']),'note':'Exact bytes of the body bone palette, body transforms, arm landmarks, render-ribbon vertices, skinning metadata, geometry indices and sample times match the final player. The independent test was completed on these same inputs while skirt contact was tuned.','testedInputCacheSha256':next(v for k,v in original['manifest'].items() if k.replace(chr(92),'/')=='physics/positions.i16.bin')}
q['sourceSha256']=final['manifest'];out.write_text(json.dumps(q,ensure_ascii=False,separators=(',',':')),encoding='utf8');print('Final ribbon audit confirmed',len(q['frames']),y)
