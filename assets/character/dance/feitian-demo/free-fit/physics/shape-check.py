from pathlib import Path
import numpy as np,json,tempfile,sys
D=Path(__file__).resolve().parent;p=json.loads((D/'../garment/proxy.json').read_text());out=(Path(tempfile.gettempdir())/('ss-freefit-'+sys.argv[1][8:])) if len(sys.argv)>1 and sys.argv[1].startswith('--stage=') else D;c=json.loads((out/'cache.json').read_text());z=np.fromfile(Path(tempfile.gettempdir())/'feitian-free-shape.bin','<f4').reshape(c['frameCount'],3,-1,3)
q=np.asarray(p['rest']).reshape(-1,3);fac=np.asarray(p['indices']).reshape(-1,3);edge=np.unique(np.sort(np.concatenate((fac[:,[0,1]],fac[:,[1,2]],fac[:,[0,2]])),axis=1),axis=0);report={}
def summarize(arr):
 a=np.asarray(arr)
 i=np.unravel_index(a.argmax(),a.shape)
 return dict(p50=round(float(np.quantile(a,.5)),4),p95=round(float(np.quantile(a,.95)),4),p99=round(float(np.quantile(a,.99)),4),p999=round(float(np.quantile(a,.999)),4),max=round(float(a[i]),4),worstFrame=int(i[0]),worstIndex=int(i[1]))
for name,[lo,n] in p['sections'].items():
 ids=np.arange(lo,lo+n);e=edge[(edge[:,0]>=lo)&(edge[:,0]<lo+n)];L=np.linalg.norm(q[e[:,0]]-q[e[:,1]],axis=-1)
 report[name]={}
 for j,piece in enumerate(('kinematic','contactGuide','final')):
  P=z[:,j];l=np.linalg.norm(P[:,e[:,0]]-P[:,e[:,1]],axis=-1);s=l/L
  d=report[name][piece]={'strain':summarize(s),'edge_m':summarize(l),'velocity_m_per_frame':summarize(np.linalg.norm(np.diff(P[:,ids],axis=0),axis=-1)),'offset_m':summarize(np.linalg.norm(P[:,ids]-z[:,0,ids],axis=-1))};d['worstEdge']=list(map(int,e[d['strain']['worstIndex']])); d['focusStrain']=summarize(s[348:361])
  if name=='skirt':
   ring=P[:,ids].reshape(len(P),13,33,3);length=np.linalg.norm(np.diff(ring,axis=2),axis=-1).sum(2);orig=np.linalg.norm(np.diff(q[ids].reshape(13,33,3),axis=1),axis=-1).sum(1);d['arcLengthRatio']=summarize(length/orig);d['focusArc']=summarize(length[348:361]/orig)
print(json.dumps(report,indent=1));(out/'shape-check.json').write_text(json.dumps(dict(cacheSha256=c['sha256'],metrics=report),indent=2)+'\n')
