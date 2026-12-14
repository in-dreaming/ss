"""Publish only readings measured on the delivered geometry; keep exact UI anchors distinct from nearby native frames."""
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parents[1];base=D.parent;V=D/'verification';E=D/'evidence'
def read(p):return json.loads(p.read_bytes())
def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dep(r):return max(r['vertexDepthMm'],r['patchDepthMm'])
def main():
 m=read(D/'cache.json');q=read(V/'current-full.json');a=read(V/'current-anchors.json');p=read(V/'contact.json');ap=read(V/'current-thigh-anchors.json')
 before=read(V/'baseline-anchors.json');qb=read(V/'baseline-full.json');quarters=read(V/'current-quarters.json')
 assert len(q['rows'])==1513 and len(quarters['rows'])>=2977
 for report in (q,a,p,ap,quarters):
  assert report['sourceSha256']['skin-contact/displacements.bin']==m['sha256'] and report['sourceSha256']['physics/positions.i16.bin']==m['baseSha256']
  assert all(sha(base/f)==h for f,h in report['sourceSha256'].items()),'stale report sources on disk'
 P={x['t']:x for x in [*p['frames'],*ap['rows']]};C={x['t']:x for x in [*q['rows'],*a['rows']]};assert P.keys()==C.keys()
 def nested(r,k,keep):return {s:{x:r[k][s].get(x,0)for x in keep}for s in ['left','right']}
 key=['maxDepthMm','patchDepthMm','windingDeg','garmentEdges','skinEdges']
 frames=[dict(t=t,ribbonArm=nested(P[t],'ribbonArm',key),skirtThigh=nested(P[t],'skirtThigh',key)) for t in sorted(P)]
 legs=[dict(t=t,skirt=nested(C[t],'skirt',['vertexDepthMm','patchDepthMm','garmentEdges','skinEdges']))for t in sorted(P)]
 def any_side(report):
  return sum(any(v['garmentEdges'] or v['skinEdges'] or dep(v)>.01 for v in r['skirt'].values()) for r in report['rows'])
 previous_quarters=read(V/'baseline-quarters.json')
 summary=(f"全段《飞天》按四分之一帧和指定时刻检查，共 {len(quarters['rows']):,} 个姿态。裙面与一侧或两侧膝至脚趾相交的姿态从 {any_side(previous_quarters)} 降到 {any_side(quarters)}。")
 dump(E/'readings.json',dict(trackSha256=m['sha256'],baseSha256=m['baseSha256'],summary=summary,frames=frames,calves=legs))
 po=lambda r,t:next(v for v in r['rows'] if v['t']==t)
 guard=[]
 for t in (3.17,11.77,14.6,19.266474):
  b,n=po(before,t),po(a,t);aa=P[t]
  guard.append(dict(t=t,skirtDepthBeforeMm={s:dep(b['skirt'][s])for s in ['left','right']},skirtDepthAfterMm={s:dep(n['skirt'][s])for s in ['left','right']},thighMm={s:max(aa['skirtThigh'][s]['maxDepthMm'],aa['skirtThigh'][s].get('patchDepthMm',0))for s in ['left','right']}))
 result=dict(summary=summary,trackSha256=m['sha256'],baseSha256=m['baseSha256'],anchors=guard,full=dict(poses=len(q['rows']),before=qb['summary']['skirt'],after=q['summary']['skirt']),quarters=dict(poses=len(quarters['rows']),after=quarters['summary']['skirt']))
 dump(E/'result.json',result);print(summary)
if __name__=='__main__':main()
