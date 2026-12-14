from lower import *
import hashlib
def make():
 src=T/'ss-freefit-slit-drape';out=T/'ss-freefit-slit-drape-smooth';out.mkdir(exist_ok=True);d=np.load(T/'ss-slit-drape-delta.npy');gg=groups();origin=d.copy()
 # Time envelope driven by the interval during which the high knee starts to approach the seam.
 # The calf may already graze the original skirt before or after this gesture; no discontinuous reset.
 arr=np.array([smooth((f-405)/10)*smooth((480-f)/8) for f in range(745)]);d*=arr[:,None,None]
 stats=[];newHits=[]
 for f in range(405,481):
  t=Tester(f);z=Zm[f];x=z+d[f,:429].reshape(13,33,3);p=render(x);a=t.test(t.s);b=t.test(p);st=cat(t,gg,1);oc=t.test(t.s);nc=t.test(p);stats.append([f,a,b,oc,nc])
  if b or nc>oc:newHits.append([f,a,b,oc,nc])
 print('new thigh contacts or more lower-leg crossed edges vs original',newHits,flush=True)
 print('transition metres',np.linalg.norm(d[405]-d[404],axis=1).max(),np.linalg.norm(d[480]-d[481],axis=1).max(),'sum calf old and new',sum(s[-2] for s in stats),sum(s[-1] for s in stats),flush=True)
 cm=json.loads((src/'cache.json').read_text('utf8'));base=json.loads((BASE/'physics/cache.json').read_text('utf8'));ori=np.fromfile(BASE/'physics'/base['file'],'<i2').astype('i4').reshape(745,588,3);v=(ori+np.rint(d/base['metresPerUnit']).astype('i4')).astype('<i2').tobytes();(out/cm['file']).write_bytes(v);cm['sha256']=hashlib.sha256(v).hexdigest();cm['slitPanel']['transition']='10 native frames to engage the complete local correction, 8 frames to release. Exact reference positions on both temporal boundaries.';(out/'cache.json').write_text(json.dumps(cm,ensure_ascii=False,indent=2),encoding='utf8');np.save(T/'ss-slit-drape-smooth-delta.npy',d);print('cache',cm['sha256'],flush=True)
if __name__=='__main__':make()
