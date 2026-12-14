"""Summarize the released per-pose evidence without hand-transcribing counts."""
from pathlib import Path
import json
D=Path(__file__).resolve().parents[1]
def read(p):return json.loads((D/p).read_text(encoding='utf-8-sig'))
def put(p,v): (D/p).write_text(v,encoding='utf8')
j=read('verification/contact.json');s=j['summary'];h=s['turn'];r=h['ribbonArm'];k=h['skirtThigh'];tr=h['sampleCount']; n=len(j['frames']); full=s['full'];mid=s['midpoints']
message=f"转身区间 {tr} 个测点，披帛与双臂相交 {r['intersectionSamples']} 次，最大局部绕角 {r['maxWindingDeg']:.1f}°。裙面与大腿相交 {k['intersectionSamples']} 次。整段共实测 {n:,} 个姿态。"
worst=max(j['frames'],key=lambda x:max(max(v['maxDepthMm'],v.get('patchDepthMm',0)) for v in x['skirtThigh'].values()))
wm=max(max(v['maxDepthMm'],v.get('patchDepthMm',0)) for v in worst['skirtThigh'].values())
if wm>2:message+=f" 全段最大裙腿穿入约 {wm:.0f} mm，见 {worst['t']:.2f} 秒。"
slit='';trade=''
if (D/'slit-repair/evidence/summary.json').exists():
 v=read('slit-repair/evidence/summary.json');m=read('physics/cache.json');assert v['cacheSha256'] in (m['sha256'],m.get('calfRepair',{}).get('referenceSha256'));slit=v['text'];trade=v.get('tradeoffs','');message+=' '+slit
calf=''
if read('physics/cache.json').get('calfRepair'):
 cur=read('calf-repair/verification/current-full.json');assert cur['sourceSha256']==j['sourceSha256'];q=min(cur['rows'],key=lambda r:abs(r['frame']-578));assert q['frame']==578
 frommath=lambda v:max(v['vertexDepthMm'],v['patchDepthMm'])
 counts={s:sum(1 for r in cur['rows'] if r['skirt'][s]['skinEdges'] or r['skirt'][s]['garmentEdges'] or frommath(r['skirt'][s])>.01) for s in ['left','right']}
 calf=f"第 579 帧左、右小腿及脚的最大裙面穿入为 {frommath(q['skirt']['left']):.1f}、{frommath(q['skirt']['right']):.1f} 毫米。全段 {len(cur['rows']):,} 个姿态中，左侧仍有 {counts['left']} 个、右侧仍有 {counts['right']} 个姿态与裙面相交。"
 message=calf+' '+message
put('evidence/result.json',json.dumps(dict(text=message,calf=calf,slit=slit,slitTradeoffs=trade,report='./evidence/inspection.html'),ensure_ascii=False,indent=2)+'\n')
lines=['# 飞天衣裙的最终复测','',message,'','[并排慢放高抬腿](../slit-repair/evidence/kick-compare.mp4) · [右前裙片复测](../slit-repair/README.md) · [播放整段](../index.html) · [双视角转身录像](./turn-quarter.mp4) · [完整动作录像](./feitian-full.mp4) · [交互测量页](./inspection.html)','', '| 采样范围 | 姿态数 | 披帛与手臂相交 | 最大绕臂角 | 裙摆与大腿相交 | 裙面测得最大穿入 |','| --- | ---: | ---: | ---: | ---: | ---: |']
for label,obj in [('11.60–11.97 秒',h),('全段原生动作帧',full),('全段相邻帧的中点',mid)]:
 a=obj['ribbonArm'];b=obj['skirtThigh'];lines.append(f"| {label} | {obj['sampleCount']} | {a['intersectionSamples']} | {a['maxWindingDeg']:.2f}° | {b['intersectionSamples']} | {max(b['maxDepthMm'],b.get('maxPatchDepthMm',0)):.2f} mm |")
lines.extend(['','相交是渲染衣物与实际蒙皮三角面交叉。裙面穿入深度同时参考衣料顶点和相交三角面内部采样。绕角只统计披帛宽度中线在上臂、前臂或手的近距离邻域内连续绕行的角度，270° 触发预警。在不同骨段之间挂住、自交以及所有连续时刻的情况无法仅凭此值排除。',''])
for name in ['ribbonArm','skirtThigh']:
 hit=[r['t'] for r in j['frames'] if any(q['skinEdges'] or q['garmentEdges'] for q in r[name].values())]
 if hit:
  runs=[[hit[0]]]
  for t in hit[1:]:
   if t-runs[-1][-1]>.038:runs.append([])
   runs[-1].append(t)
  lines.append(('披帛与臂' if name=='ribbonArm' else '裙面与大腿')+'有相交的采样时刻分布在 '+ '、'.join((f'{seg[0]:.3f}–{seg[-1]:.3f} 秒' if len(seg)>1 else f'{seg[0]:.3f} 秒') for seg in runs)+'。')
data=D/'evidence/ribbon-body.json'
if data.exists():
 c=read('evidence/ribbon-body.json');mx=c['turn']['max'];lines.extend(['','另外使用身体和覆盖颈部的面部蒙皮合并检查披帛所有显示顶点。肩背区及其他身体部位也纳入此项。转身时最深 {:.2f} mm，全段最深 {:.2f} mm。以最近体表法线及三射线占据测量一致为进入身体，此项不等同连续碰撞检测。'.format(mx['deepestMm'],c['max']['deepestMm'])])
if trade:lines.extend(['',trade])
if calf:lines.extend(['','[第 579 帧同机位回放](../calf-repair/evidence/frame579-compare.mp4) · [绝对小腿接触报告](../calf-repair/verification/current-full.json) · [与官方示例的对照](../calf-repair/research/README.md)'])
lines.extend(['','[原始测量数据](../verification/contact.json) · [采样与阈值](../verification/README.md) · [WebGL 播放校验](./playback-test.json) · [发布文件一致性](./release-check.json)',''])
put('evidence/README.md','\n'.join(lines))
