"""Paired render-mesh measures for comparing feasible right-front releases. 
Cloth self-intersection is measured separately in verification/self-skin.py."""
from pathlib import Path
import json,base64,sys,os,argparse,numpy as np
D=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(d):
 m=read(d/'meta.json');n=m['parts'][1]['n'];a=np.memmap(d/'capture.bin','<f4','r').reshape(len(m['times']),-1);return np.asarray(m['times']),a[:,-3*n:].reshape(-1,n,3),np.frombuffer(base64.b64decode(m['parts'][1]['idx']),'<u4').reshape(-1,3)
def measured(p,f,edges):
 tri=p[f];areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
 return areas,np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1)
def main():
 p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);u=p.parse_args();t,old,fs=rows(u.original);T,new,FF=rows(u.candidate);assert np.array_equal(t,T) and np.array_equal(fs,FF)
 tm=read(D/'garment/transfer.json')['split-skirt'];buf=(D/'garment/transfer.bin').read_bytes();n=tm['n'];j=np.frombuffer(buf,'<u2',n*3,tm['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',n*3,tm['w']).reshape(-1,3);vv=np.c_[((j//33)*w).sum(1),((j%33)*w).sum(1)];vv[[183,185,332,334,449,450,454,455],1]=0
 uv=vv[fs].mean(1);active=(uv[:,1]>18)&(uv[:,0]<9);eds=np.unique(np.sort(np.concatenate([fs[active][:,[0,1]],fs[active][:,[1,2]],fs[active][:,[2,0]]]),axis=1),axis=0)
 dt=.033333;sel=np.flatnonzero((np.abs(t/dt-np.round(t/dt))<1e-5)&(t>13.35)&(t<16.2));out=[]
 previous=None
 for i in sel:
  X,Y=old[i],new[i];a,la=measured(X,fs,eds);b,lb=measured(Y,fs,eds)
  keep=la>.005;rat=lb[keep]/la[keep];out.append(dict(t=float(t[i]),areaRatio=float(b[active].sum()/a[active].sum()),edgeRatioP05=float(np.quantile(rat,.05)),edgeRatioP95=float(np.quantile(rat,.95)),minEdgeRatio=float(np.min(rat)),rightOpeningWidthMm={},maxVertexShiftMm=float(1000*np.linalg.norm(X-Y,axis=1).max())))
  for row in [0,2,5]:
   ld=(vv[:,0]-row)**2+vv[:,1]**2;ld[[183,185,332,334,449,450,454,455]]=np.inf;left=np.argsort(ld)[:3];right=np.argsort((vv[:,0]-row)**2+(vv[:,1]-32)**2)[:3]
   width=lambda v:round(float(1000*np.linalg.norm(v[left].mean(0)-v[right].mean(0))),1)
   out[-1]['rightOpeningWidthMm'][str(row)]=[width(X),width(Y)]
  if previous is not None:
   j=previous;out[-1].update(maxAdditionalChangePerFrameMm=float(1000*np.linalg.norm((Y-X)-(new[j]-old[j]),axis=1).max()))
  previous=i
 focus=min(out,key=lambda x:abs(x['t']-14.6));summary=dict(focus=focus,minAreaRatio=min(r['areaRatio'] for r in out),maxAdditionalChangePerFrameMm=max(r.get('maxAdditionalChangePerFrameMm',0) for r in out))
 u.out.write_text(json.dumps(dict(summary=summary,frames=out,notes='Before/after opening width uses distance between centroids of three render vertices nearest each material lip (eight rebound left seam vertices excluded in the before/after distance) at row 0, 2 or 5. Area uses the upper anatomical right sector of the displayed fabric. Edge length is a local deformation measure and includes intentional gathering. Excludes tiny edges <5 mm.'),indent=2),encoding='utf8');print(json.dumps(summary))
if __name__=='__main__':main()
