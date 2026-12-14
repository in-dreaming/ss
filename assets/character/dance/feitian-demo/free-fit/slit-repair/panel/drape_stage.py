"""Keep the lower slit edge behind, or clear of, the shin during the same high kick."""
from calf import *
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
import hashlib
def main():
 src=T/'ss-freefit-slit-pleats';out=T/'ss-freefit-slit-drape';out.mkdir(exist_ok=True);delta=np.load(T/'ss-slit-pleats-delta.npy');bodyLabels=groups()
 f0,f1=405,480;N=f1-f0+1;grid=[];normal=[];base=[];es=[];left=[]
 for f in range(f0,f1+1):
  t=Support(f);q=t.x+delta[f,:429].reshape(13,33,3);a=1.85*ease(f)
  k=a*np.array([0,0,0,0,.15,.4,.65,.88,1,1,1,.98,.9]);q=refit(q,k);base.append(q);st=cat(t,bodyLabels,1);n=-t.fore;x,g,error=calf(t,q,n,.16);es.append((t,st));normal.append(n);grid.append(g)
  if error:left.append((f,error))
 G=np.array(grid); envelope=np.maximum(G,gaussian_filter1d(maximum_filter1d(G,5,axis=0),1.7,axis=0))*1.04;left2=[];v0=v1=0
 for j,f in enumerate(range(f0,f1+1)):
  t,st=es[j];q=clamp_layer(base[j],envelope[j],normal[j]);q=q.astype('f')
  old=render(t.x);new=render(q);a=t.test(old);b=t.test(new)
  if b:left2.append((f,'shin',a,b))
  v0+=a;v1+=b;t.surf,t.ed=st;c=t.test(new)
  if c:left2.append((f,'thigh',c))
  delta[f,:429]=(q-t.x).reshape(-1,3)
 print('unfiltered issues',left,'final issues',left2,'calf total crossed edges',v0,'to',v1,flush=True)
 cm=json.loads((src/'cache.json').read_text('utf8'));path=BASE/'physics/cache.json';rc=json.loads(path.read_text('utf8'));assert rc['sha256'].startswith('08d55215')
 data=np.fromfile(BASE/'physics'/rc['file'],dtype='<i2').astype('i4').reshape(745,588,3);v=(data+np.rint(delta/rc['metresPerUnit']).astype('i4')).astype('<i2').tobytes();(out/rc['file']).write_bytes(v);cm['sha256']=hashlib.sha256(v).hexdigest();cm['slitPanel'].update(maxDeltaMm=float(np.linalg.norm(delta,axis=2).max()*1000),calfGuard='Extra 1.85-column lower right slit release, plus one-sided support against actual skin of the right calf/foot during the kick.');(out/'cache.json').write_text(json.dumps(cm,ensure_ascii=False,indent=2),encoding='utf8');np.save(T/'ss-slit-drape-delta.npy',delta);print('output',out,'max delta',cm['slitPanel']['maxDeltaMm'],flush=True)
if __name__=='__main__':main()
