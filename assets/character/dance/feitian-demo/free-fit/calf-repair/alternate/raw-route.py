"""Exploratory recovery of left panel movement from authentic pre-finish GPU results."""
from model import *
from functools import lru_cache
smo=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
def unit(x):return x/max(np.linalg.norm(x),1.e-12)
R,U=np.mgrid[:13,:33];mask=smo((R-1)/2)*smo((U-1)/3)*smo((18-U)/4)
def tests(s,p):
 y=F.render(p);return [s.hit(k,y)for k in range(4)]
x=json.loads((T/'ss-feitian-calf-bake-sub10.json').read_text());d0=json.loads((T/'ss-feitian-calf-bake-stages.json').read_text());ri={e['f']:e for e in x['stages']};r0={e['f']:e for e in d0['stages']}
def arr(v):return np.asarray(v,dtype='f').reshape(-1,3)[:429].reshape(13,33,3)
if __name__=='__main__':
 for f in (564,578,579):
  s=State(f);p=arr(ri[f]['released']);raw=arr(ri[f]['gpu']);baseRaw=arr(r0[f]['gpu']);r=ri[f];k=next(k for k in r['caps'] if k['name']=='l calf');a,b=np.array(k['a']),np.array(k['b']);print('frame',f,'base',tests(s,p),'guide',tests(s,arr(r['guide'])),'raw2',tests(s,baseRaw),'raw10',tests(s,raw),'L shin axis',unit(b-a).round(2),'radius',k['radius']);
  for tgt in (raw,arr(r['guide']),raw+.5*(raw-p)):
   for weight in (.5,.8,1.):
    mixed=p+mask[:,:,None]*(tgt-p)*weight;y=F.render(mixed);h,ids=s.hit(0,y,detail=True);center=mixed[6,9];cc=(a+b)/2;outward=unit((mixed[6,9]-(mixed[6,25]+mixed[6,9])/2));push=unit(center-cc);print('blend',round(weight,2),tests(s,mixed),'max displacement',round(1000*np.linalg.norm(mixed-p,axis=2).max()),'uv',np.round(uv[ids].mean(0),2) if h else '-', 'clothNormal',unit(np.cross(mixed[7,9]-mixed[5,9],mixed[6,10]-mixed[6,8])).round(2),'outward,local',outward.round(2),push.round(2))