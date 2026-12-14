"""Check the released material track and independent full/dense/anchor contact measurements."""
import json,hashlib,argparse,sys
from pathlib import Path
from compare import read,compare,active,depth
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def brief(z):
 return {part:{side:{k:v for k,v in stats.items() if k in ('previousContactPoses','contactPoses','newContactPoses','resolvedPoses','worstRemaining','worstIncreaseMm','remainingContactIntervals')} for side,stats in sides.items()} for part,sides in z['summary'].items()}
def verify(write,clear):
 names=['full','quarters','anchors'];sources=None;out={};files=[];shared={}
 for name,count in zip(names,[1513,2982,11]):
  oldp=HERE/('baseline-'+name+'.json');newp=HERE/('current-'+name+'.json');diffp=HERE/(name+'-comparison.json');files.extend([oldp,newp,diffp]);before,after,diff=map(read,[oldp,newp,diffp])
  assert before['samples']==after['samples']==count and after['auditSha256']==before['auditSha256']==sha(HERE/'absolute.py');assert before['coverage']==after['coverage'] and after['coverage']['sourceFaces']==18904 and after['coverage']['calibrationSha256']==sha(ROOT/'skin-contact/calibration/topology.json')
  assert compare(before,after)==diff
  if sources is None:sources=after['sourceSha256']
  assert after['sourceSha256']==sources;assert all(sha(ROOT/k)==v for k,v in sources.items())
  assert sources['physics/positions.i16.bin'].startswith('c9bc916') and sources['skin-contact/displacements.bin']==read(ROOT/'skin-contact/cache.json')['sha256']
  assert all(o['ribbon']==n['ribbon'] for o,n in zip(before['rows'],after['rows'])), 'Unanticipated ribbon change '+name
  if clear:assert all(not v['contactPoses'] for v in diff['summary']['skirt'].values()),'Remaining skirt contact '+name
  out[name]=brief(diff);shared[name]={r['t']:r for r in after['rows']}
 assert all(shared['quarters'].get(x)==v for x,v in shared['full'].items()) and all(shared['quarters'].get(x)==v for x,v in shared['anchors'].items())
 cp=HERE/'contact.json';cr=read(cp);assert cr['sourceSha256']==sources and len(cr['frames'])==1513;files.append(cp)
 for k,v in cr.get('auditSha256',{}).items():assert sha(ROOT/'verification'/k)==v
 if clear:assert all(not(r['skirtThigh'][s]['garmentEdges']+r['skirtThigh'][s]['skinEdges'] or max(r['skirtThigh'][s]['maxDepthMm'],r['skirtThigh'][s].get('patchDepthMm',0))>.01) for r in cr['frames'] for s in ('left','right'))
 mm=read(HERE/'motion.json');assert mm['sourceSha256']==sources and mm['beltIdentical'] and mm['identicalSkeletonAndBodyRows']==mm['identicalRibbonRows']==mm['samples'] and mm['maxTopSkirtDisplacementMm']['max']==0
 self=read(HERE/'self-contact.json');assert len(self)==2982
 sk=lambda r:r['excludingAdjacentSewnWaist'];sel=[r for r in self if sk(r)['introduced']]
 sr={'newPairPoses':len(sel),'anyPairsBefore':sum(sk(r)['oldPairs']>0 for r in self),'anyPairsAfter':sum(sk(r)['newPairs']>0 for r in self),'maxOriginal':max(sk(r)['oldPairs'] for r in self),'maxCurrent':max(sk(r)['newPairs'] for r in self),'higherCountPoses':sum(sk(r)['newPairs']>sk(r)['oldPairs'] for r in self)}
 if clear:assert sr['newPairPoses']==sr['higherCountPoses']==0,'New remote self-contact on a sampled pose'
 files.extend([HERE/'motion.json',HERE/'self-contact.json',ROOT/'skin-contact/calibration/topology.json',*[HERE/f for f in ('absolute.py','compare.py','gather.cjs','primary-grid.py','primary.py','motion.py','check.py','subset.py','check-changed.py','verify-same.py','other-body.py','body-locations.py','recheck-body-self.py','arm-regression.py','ribbon-proof.py','drape.py','cross-check.mjs')],*[ROOT/'verification'/f for f in ('audit.py','face_skin.py')],*[ROOT/'slit-repair/verification'/f for f in ('delta.py','other-skin.py','self-skin.py')]])
 more={}
 a=read(HERE/'current-thigh-anchors.json');assert a['sourceSha256']==sources and len(a['rows'])==11
 part=read(HERE/'body-locations.json');assert part['sourceSha256']==sources and part['samples']==2982;more['changedBodyIntervals']={k:{'newFromClean':v['newFromClean'],'increasedOverHalfMm':v['increasedOverHalfMm']} for k,v in part['regions'].items()}
 for scope,n in [('quarters',2982),('thirds',1489)]:
  for group in ['lower','thigh']:
   path=HERE/f'crosscheck-{scope}-{group}.json';doc=read(path);files.append(path)
   assert doc['sourceSha256']==sources and len(doc['rows'])==n and doc['target']==group
   total=sum(q['garmentEdges']+q['skinEdges'] for r in doc['rows'] for q in r['skirt'].values());more[f'{scope}-{group}-edge-crossings']=total
   if clear:assert total==0
 for pp in ('current-thigh-anchors.json','primary-difference.json','body-locations.json','baseline-thigh-quarters.json'):
  files.append(HERE/pp)
 for maybe in ('current-thirds.json','thirds-comparison.json','thigh-quarters.json','other-body.json','self-segments.json'):
  path=HERE/maybe
  if not path.is_file():continue
  doc=read(path);files.append(path)
  if maybe=='current-thirds.json':
   assert doc['sourceSha256']==sources and doc['samples']==1489 and doc['coverage']['calibrationSha256']==after['coverage']['calibrationSha256'];more['thirds']={k:{s:v['contactSamples'] for s,v in sides.items()} for k,sides in doc['summary'].items()}
   if clear:assert not any(more['thirds']['skirt'].values()),'Remaining skirt to limb contact on holdout'
   rp=read(HERE/'ribbon-holdout.json');assert rp['sourceSha256']==sources and rp['identicalRigAndRibbonPoses']==1489 and rp['currentReportSha256']==sha(path) and rp['beforeReportSha256']==sha(HERE/'baseline-third-ribbon.json')
   assert len(rp['preexistingContactRows'])==sum(v for v in more['thirds']['ribbon'].values());more['unchangedHoldoutRibbon']=rp['preexistingContactRows'];files.extend([HERE/'ribbon-holdout.json',HERE/'baseline-third-ribbon.json'])
  elif maybe=='thigh-quarters.json':
   assert doc['sourceSha256']==sources and len(doc['rows'])==2982
   more['thighQuarterContacts']={s:sum(r['skirtThigh'][s]['garmentEdges']+r['skirtThigh'][s]['skinEdges']>0 or max(r['skirtThigh'][s]['maxDepthMm'],r['skirtThigh'][s].get('patchDepthMm',0))>.01 for r in doc['rows']) for s in ('left','right')}
   if clear:assert not any(more['thighQuarterContacts'].values())
  elif maybe=='other-body.json':
   assert doc['sourceSha256']==sources;more['otherBody']=doc['summary']
   if clear:
    assert all(not val['newWhereClean'] and not val['changedPosesWorseByOver05mm'] for k,val in doc['summary'].items() if k in ('leftArm','rightArm','trunk','headAndNeck')), 'New or worsened contact in a nontarget body region'
 ga=read(HERE/'arm-focus.json');fold=read(HERE/'shape-vs-r2.json');qa=read(HERE/'recheck-world-mesh.json');assert ga['sourceSha256']==fold['sourceSha256']==sources and qa['candidateCaptureSha256']==mm['captureSha256']==fold['captureSha256']
 assert all(r['maxOffsetOnFacesMm']==0 and r['identicalVertices']==r['vertexCount'] for rr in ga['faceParityVsOriginal'].values() for r in rr)
 assert ga['referenceLocationSha256']==sha(HERE/'reference-arm-locations.json')
 more['formerArmRegressionSites']=ga['faceParityVsOriginal'];more['drapeVsInitialCorrection']={k:fold[k] for k in ('totalOccurrencesOver30deg','peakP99','worst')};more['incrementalFromR2']={'matched':qa['identicalPoses'],'remeasured':qa['changedPoses']}
 files.extend([HERE/k for k in ('arm-focus.json','shape-vs-r2.json','guard-history.json','reference-arm-locations.json','recheck-world-mesh.json','promote-extra.py')])
 receipt={'productionSha256':sources,'coverage':after['coverage'],'measurements':out,'primary':cr['summary'],'selfContact':sr,'additional':more,'fileSha256':{str(p.relative_to(ROOT)).replace(chr(92),'/'):sha(p) for p in files}}
 dest=HERE/'summary.json'
 if write:dest.write_text(json.dumps(receipt,indent=2),encoding='utf8')
 else:assert read(dest)==receipt
 print('Verified production sources, full and dense contact surfaces, exact anchors, skinning/waist/ribbon parity, and source topology.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--write-summary',action='store_true');p.add_argument('--require-clear',action='store_true');q=p.parse_args();verify(q.write_summary,q.require_clear)
