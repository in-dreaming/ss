"""Per-stage signed calf-capsule gap against all skirt vertices and entire triangles (metres -> mm)."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];T=Path(os.environ['TEMP']);P=R/'garment'
dot=lambda x,y:(x*y).sum(axis=-1)
def closest_point_segment(x,a,b):
 u=b-a;t=np.clip(dot(x-a,u)/np.maximum(dot(u,u),1.e-30),0,1);return np.linalg.norm(x-a-t[...,None]*u,axis=-1)
def closest_segment_segment(a,b,c,d):
 u=b-a;v=d-c;w=a-c;A=dot(u,u);B=dot(u,v);C=dot(v,v);D=dot(u,w);E=dot(v,w);det=A*C-B*B;good=det>1e-18;s=(B*E-C*D)/np.where(good,det,1.);t=(A*E-B*D)/np.where(good,det,1.);interior=good&(s>=0)&(s<=1)&(t>=0)&(t<=1);return np.minimum.reduce([closest_point_segment(a,c,d),closest_point_segment(b,c,d),closest_point_segment(c,a,b),closest_point_segment(d,a,b),np.where(interior,np.linalg.norm(w+s[...,None]*u-t[...,None]*v,axis=1),np.inf)])
def cap_gap(p,tri,c):
 a,b,r=np.array(c['a']),np.array(c['b']),c['radius'];u=b-a; x,y,z=p[tri].transpose(1,0,2);m=y-x;n=z-x;norm=np.cross(m,n);L=np.linalg.norm(norm,axis=1);N=norm/np.maximum(L[:,None],1.e-20);da=dot(a-x,N);db=dot(b-x,N)
 def inside(pts):
  return (dot(np.cross(y-x,pts-x),N)>=-1e-12)&(dot(np.cross(z-y,pts-y),N)>=-1e-12)&(dot(np.cross(x-z,pts-z),N)>=-1e-12)&(L>1e-16)
 s=da/np.where(abs(da-db)>1.e-20,da-db,1.);cross=(da*db<=0)&inside(a+s[:,None]*u);dist=np.minimum.reduce([np.where(inside(a),np.abs(da),np.inf),np.where(inside(b),np.abs(db),np.inf),closest_segment_segment(a,b,x,y),closest_segment_segment(a,b,y,z),closest_segment_segment(a,b,z,x)]);dist[cross]=0.;vg=closest_point_segment(p,a,b)-r;g=dist-r
 return dict(vertexMinMm=round(float(vg.min())*1000,3),surfaceMinMm=round(float(g.min())*1000,3),verticesInside=int((vg<0).sum()),trianglesInside=int((g<0).sum()),axisCutTriangles=int(cross.sum()),vertexId=int(vg.argmin()),faceId=int(g.argmin()))
def main():
 pa=argparse.ArgumentParser();pa.add_argument('input',type=Path);pa.add_argument('output',type=Path);pa.add_argument('--skin',action='store_true');pa.add_argument('--capture',type=Path,default=T/'ss-slit-final2-half');args=pa.parse_args();m=json.loads(args.input.read_text());from struct import unpack
 sys.path.insert(0,str(R/'slit-repair/verification'));from delta import dat
 meta,t,rows,off=dat(args.capture);mhi=next(x for x in meta['parts'] if x['name']=='split-skirt');import base64;hi=np.frombuffer(base64.b64decode(mhi['idx']),'<u4').reshape(-1,3);low=np.asarray(m['indices']).reshape(-1,3);low=low[(low<429).all(1)];tr=json.loads((P/'transfer.json').read_text())['split-skirt'];buf=(R/'calf-repair/baseline/garment/transfer.bin').read_bytes();ix=np.frombuffer(buf,'<u2',3*tr['n'],tr['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',3*tr['n'],tr['w']).reshape(-1,3);ds=np.frombuffer(buf,'<f4',tr['n'],tr['distance']);report={k:v for k,v in m.items() if k not in ('indices','stages')};report['skinCaptureSha']=meta['manifest']['physics/positions.i16.bin'];assert meta['manifest']['physics/positions.i16.bin']==m['releaseSha256'];report['method']='Signed distance in mm, positive outside; minimum of point-to-capsule or entire triangle-to-axis minus radius. Face interiors use segment-plane intersection, both endpoint projections and all edge-edge minima. Swept trajectory not measured. Render transfer uses actual captured four waist stitch vertices (their change does not affect calves).';report['rows']=[]
 if args.skin:
  sys.path.insert(0,str(R/'calf-repair/verification'));import absolute as skin;skin.init(args.capture)
 for s in m['stages']:
  f=s['f'];row=dict(f=f,t=f*m['frameTime'],parts={});browser=rows[np.argmin(abs(t-f*m['frameTime'])),off[1]:].reshape(-1,3)
  for k in ['guide','drive','postTransport','gpu','afterRadial','afterLengths','postCPU','packedBake','released']:
   if k not in s:continue
   p=np.asarray(s[k]).reshape(-1,3)[:429];u,v,z=p[ix].transpose(1,0,2);e=v-u;d=z-u;n=np.cross(e,d);hiPos=u+e*w[:,1,None]+d*w[:,2,None]+n*ds[:,None]/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-15);hiPos[[185,334,454,455]]=browser[[185,334,454,455]]
   row['parts'][k]={c['name']:{'proxy':cap_gap(p,low,c),'render':cap_gap(hiPos,hi,c)} for c in s['caps']}
   if args.skin and f in (564,578,579):
    i=np.argmin(abs(t-f*m['frameTime']));sample=rows[i].copy();sample[off[1]:]=hiPos.ravel();skin.rows=[sample];skin.times=[t[i]];row['parts'][k]['skin']=skin.run(0)['skirt']
   if k=='released':row['maxRenderDifferenceMm']=round(float(np.linalg.norm(hiPos-browser,axis=1).max()*1000),5)
  report['rows'].append(row)
  if f==578:print('\nraw 578: L proxy V / triangles, L render V / triangles, R proxy V / triangles, R render V / triangles (mm)');[print(k,[(v['vertexMinMm'],v['surfaceMinMm']) for h in (parts['l calf'],parts['r calf']) for v in h.values()])for k,parts in row['parts'].items()]
 args.output.write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()