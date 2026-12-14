"""Check actual scene invariants and garment shape/temporal change on matched poses."""
import argparse,sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'slit-repair/verification'))
from delta import dat,read,sha,a
def main():
 p=argparse.ArgumentParser();p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('out',type=Path);q=p.parse_args()
 m,t,x,s=dat(q.before);n,tt,y,ss=dat(q.after);assert np.array_equal(t,tt) and s==ss and m['parts']==n['parts']
 poses=len(t);xs=x[:,s[1]:].reshape(poses,-1,3);ys=y[:,s[1]:].reshape(poses,-1,3);ds=ys-xs;dl=np.linalg.norm(ds,axis=-1)*1000
 g=read(ROOT/'garment/transfer.json')['split-skirt'];buf=(ROOT/'garment/transfer.bin').read_bytes();ix=np.frombuffer(buf,'<u2',g['n']*3,g['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',g['n']*3,g['w']).reshape(-1,3);row=(ix//33*w).sum(-1);top=np.flatnonzero(row<=.2)
 tri=a.unpack(m['parts'][1]['idx'],'<u4',3);e=a.edges(tri)
 def worst(v,times=t):
  i=np.unravel_index(np.argmax(v),v.shape);return {'max':round(float(v[i]),4),'time':float(times[i[0]]),'index':int(i[1]) if len(i)>1 else None}
 native=np.flatnonzero(np.abs(t/m['step']-np.rint(t/m['step']))<1e-5)
 def norms(z,n=1):return np.linalg.norm(np.diff(z[native],n=n,axis=0),axis=-1)*1000
 def edge(z):return np.linalg.norm(z[e[:,0]]-z[e[:,1]],axis=1)*1000
 foc=[]
 for sec in (3.17,11.77,14.6,578*m['step']):
  i=int(np.argmin(abs(t-sec)));foc.append(dict(t=float(t[i]),maxCorrectionMm=round(float(dl[i].max()),4),changedVertices=int(np.count_nonzero(dl[i]>0))))
 shape=[];worstFactor={}
 for i in np.flatnonzero(dl.max(1)>0):
  eo=edge(xs[i]);en=edge(ys[i]);ok=eo>3;rat=en[ok]/eo[ok];j=np.flatnonzero(ok)[np.argmax(rat)]
  if not worstFactor or rat.max()>worstFactor['factor']:worstFactor=dict(factor=float(rat.max()),t=float(t[i]),verts=e[j].tolist(),baselineMm=round(float(eo[j]),3),currentMm=round(float(en[j]),3))
  shape.append((np.quantile(rat,.01),np.quantile(rat,.99),i))
 beltFile='belt.bin'; b0=sha(q.before/beltFile);b1=sha(q.after/beltFile);ma=worst(dl);shade={'worstSingleEdge':worstFactor}
 if shape:shade.update(minP01=min(shape)[0],maxP99=max(shape,key=lambda r:r[1])[1])
 rep={'sourceSha256':n['manifest'],'samples':poses,'captureSha256':sha(q.after/'capture.bin'),'baselineCaptureSha256':sha(q.before/'capture.bin'),'identicalSkeletonAndBodyRows':int(np.all(x[:,:s[0]]==y[:,:s[0]],axis=1).sum()),'identicalRibbonRows':int(np.all(x[:,s[0]:s[1]]==y[:,s[0]:s[1]],axis=1).sum()),'beltVertices':n['beltVertexCount'],'beltTotalVertexComparisons':poses*n['beltVertexCount'],'beltIdentical':b0==b1,'beltBaselineSha256':b0,'beltSha256':b1,'topSkirtVertices':len(top),'maxTopSkirtDisplacementMm':worst(dl[:,top]),'changedSkirtPoses':int(np.count_nonzero(dl.max(axis=1)>0)),'maxSkirtDisplacementMm':ma,'focalPoses':foc,'deformation':shade}
 if len(native)>2:rep['motion']={'method':'World-space distance per adjacent native-frame step (mm/frame) and magnitude of its second finite difference (mm/frame^2), maximum across rendered skirt vertices. Only full or dense, contiguous clips have meaningful motion statistics.','baselineMaxStep':worst(norms(xs),t[native[1:]]),'currentMaxStep':worst(norms(ys),t[native[1:]]),'correctionMaxStep':worst(norms(ds),t[native[1:]]),'baselineMaxSecondDiff':worst(norms(xs,2),t[native[2:]]),'currentMaxSecondDiff':worst(norms(ys,2),t[native[2:]]),'correctionMaxSecondDiff':worst(norms(ds,2),t[native[2:]])}
 q.out.write_text(json.dumps(rep,indent=2),encoding='utf8');print(rep['changedSkirtPoses'],rep['maxTopSkirtDisplacementMm'],rep['maxSkirtDisplacementMm'])
if __name__=='__main__':main()
