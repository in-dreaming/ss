"""Summarize the released high-kick geometry, including existing contacts and skirt folds."""
import json
from pathlib import Path
D=Path(__file__).resolve().parents[2];P=D/'slit-repair';V=P/'verification';E=P/'evidence'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def depth(r):return max(r.get('patchDepthMm',0),r['maxDepthMm'])
c=load(D/'physics/cache.json'); base=load(V/'baseline/exact.json')['rows']; exact=load(V/'exact-contact.json'); full=load(V/'full-comparison.json');kick=load(V/'kick-comparison.json'); contact=load(D/'verification/contact.json');shape=load(E/'shape.json');assert exact['sourceSha256']==contact['sourceSha256'] and c['sha256']==contact['sourceSha256']['physics/positions.i16.bin']
def val(rows,t):return next(x['skirtThigh']['right'] for x in rows if x['t']==t)
focus={}
for t in (14.599854,14.600000):
 o=val(base,t);r=val(exact['rows'],t);focus[str(t)]={'beforeMm':depth(o),'afterMm':depth(r),'closestGarmentVertexMm':r['minVertexClearanceMm']}
b=full['belt'];comp=full['contactChanges'];rb=comp['skirtThigh']['right'];wt=shape['summary']['focus']['rightOpeningWidthMm']['2']; w=load(V/'belt-gap.json')
f=focus['14.6']; message=f"14.600 秒高抬右腿，右大腿实测穿入从 {f['beforeMm']:.1f} 毫米降为 {f['afterMm']:.0f}。整段右大腿相交姿态从 {rb['previousContactSamples']} 个降为 {rb['candidateContactSamples']} 个。腰带的 {b['vertices']:,} 个显示顶点逐姿态保持原位。"
out={'cacheSha256':c['sha256'],'renderSha256':exact['sourceSha256']['garment/render.mjs'],'text':message,'exactRightThigh':focus,'primarySampleCount':full['sampleCount'],'kickSampleCountIncludingReference':kick['sampleCount'],'waistVertices':b['vertices'],'waistDisplacementMm':b['maxDisplacementMm']['max'],'rightOpeningAtProxyRow2Mm':wt}
shared=load(V/'self-contact.json')
assert len(shared)==full['sampleCount'] and 'excludingAdjacentSewnWaist' in shared[0]
rows=[(r['t'],r['excludingAdjacentSewnWaist']) for r in shared]
r95=[(t,k) for t,k in rows if k['newPairs']>k['oldPairs']]
highest=max(rows,key=lambda x:x[1]['newPairs']-x[1]['oldPairs'])
oldMax=max(k['oldPairs'] for _,k in rows);newMax=max(k['newPairs'] for _,k in rows)
out['selfIntersection']={'pairsIncreasedAtPoses':len(r95),'previouslyClearWithPair':sum(k['oldPairs']==0 and k['newPairs']>0 for _,k in rows),'maxBefore':oldMax,'maxAfter':newMax,'worstIncreasePose':highest[0],'pairsAtWorstIncrease':[highest[1]['oldPairs'],highest[1]['newPairs']]}
out['tradeoffs']=f"排除缝在同一腰口的相邻布片后，裙片自交在 {len(r95)} 个测点有所增加。{highest[0]:.3f} 秒从 {highest[1]['oldPairs']} 对三角面增至 {highest[1]['newPairs']} 对，全片单姿态峰值从 {oldMax} 对降至 {newMax} 对。另有少量裙布偏离腰带，全片上缘最远距离从 {w['previousPeakMm']:.2f} 增至 {w['peakMm']:.2f} 毫米。"
(E/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(message)
