"""Check rendered top of skirt to the visible belt triangle surface through the high kick."""
from pathlib import Path
import os,struct,json,argparse
import numpy as np,open3d as o3
from delta import dat,a,read,HERE,ROOT
def belt_tri():
 data=(ROOT.parent/'wardrobe-study/feitian-garments.glb').read_bytes();n=struct.unpack_from('<I',data,12)[0];g=json.loads(data[20:20+n]);bf=data[n+28:];m=next(z for z in g['meshes'] if z['name'].lower()=='belt');p=m['primitives'][0];q=g['accessors'][p['indices']];v=g['bufferViews'][q['bufferView']];d=np.frombuffer(bf,{5123:'<u2',5125:'<u4'}[q['componentType']],q['count'],v.get('byteOffset',0)+q.get('byteOffset',0));return d.reshape(-1,3)
def high_waist(transfer,maxrow=.2):
 q=read(ROOT/'garment/transfer.json')['split-skirt'];b=Path(transfer).read_bytes();ix=np.frombuffer(b,'<u2',q['n']*3,q['ind']).reshape(-1,3);w=np.frombuffer(b,'<f4',q['n']*3,q['w']).reshape(-1,3);row=(ix//33*w).sum(-1);return np.flatnonzero(row<=maxrow)
def run(d,transfer,window,maxrow=.2):
 m,t,z,s=dat(d); tri=belt_tri();n=m['beltVertexCount']; belt=np.memmap(d/'belt.bin','<f4','r',shape=(len(t),n,3));skirt=z[:,s[1]:].reshape(len(t),-1,3);ids=high_waist(transfer,maxrow);assert len(ids)>8
 out=[]
 for i in np.flatnonzero((t>=window[0])&(t<=window[1])):
  sc=a.make_scene(belt[i],tri); ds=sc.compute_distance(o3.core.Tensor(np.ascontiguousarray(skirt[i,ids])),nthreads=1).numpy()*1000
  out.append(dict(t=float(t[i]),median=round(float(np.median(ds)),3),p95=round(float(np.quantile(ds,.95)),3),max=round(float(ds.max()),3),maxVertex=int(ids[ds.argmax()])))
 return ids,out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('out',type=Path);p.add_argument('--transfer',type=Path,required=True);p.add_argument('--from-t',type=float,default=0);p.add_argument('--to-t',type=float,default=25);q=p.parse_args()
 i,o=run(q.old,HERE/'baseline/garment/transfer.bin',(q.from_t,q.to_t));j,n=run(q.new,q.transfer,(q.from_t,q.to_t));assert np.array_equal(i,j);print('waist verts',len(i),'matched poses',len(o))
 rr=[];mx=(0,None,None)
 for a0,b in zip(o,n):
  assert a0['t']==b['t'];rr.append(dict(t=b['t'],old=a0,new=b));d=b['max']-a0['max']
  if d>mx[0]:mx=(d,b['t'],(a0,b))
 out=dict(method='Nearest unsigned distance, in mm, from all actual skirt vertices within the upper 0.2 material rows of the waist to the actual rendered belt triangles, all matched poses. Waistband itself is checked separately vertex-by-vertex in delta.py. A larger distance can indicate the garment moving below the belt.',vertices=len(i),poses=len(n),worstIncreaseMm=mx[0],worstIncreaseTime=mx[1],previousPeakMm=max(x['max'] for x in o),peakMm=max(x['max'] for x in n),focus=min(rr,key=lambda x:abs(x['t']-14.6)),rows=rr)
 oi,ro=run(q.old,HERE/'baseline/garment/transfer.bin',(q.from_t,q.to_t),.00001);ni,rn=run(q.new,q.transfer,(q.from_t,q.to_t),.00001);assert np.array_equal(oi,ni)
 def details(oo,nn):
  peak=max(zip(oo,nn),key=lambda x:x[1]['max']-x[0]['max']);focus=min(zip(oo,nn),key=lambda x:abs(x[0]['t']-14.166525));return dict(previousPeakMm=max(x['max'] for x in oo),peakMm=max(x['max'] for x in nn),worstIncreaseMm=round(peak[1]['max']-peak[0]['max'],3),worst={'old':peak[0],'new':peak[1]},at14_166525={'old':focus[0],'new':focus[1]})
 out['at14_166525']=details(o,n)['at14_166525'];out['rowZero']=dict(vertices=len(oi),**details(ro,rn))
 out['sourceSha256']=dat(q.new)[0]['manifest'];out['baselineSourceSha256']=dat(q.old)[0]['manifest']
 q.out.write_text(json.dumps(out),encoding='utf8');print({k:v for k,v in out.items() if k not in ('method','rows')})
