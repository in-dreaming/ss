"""Probe whether small skin-normal support can make restoring a little of the raw left panel acceptable."""
from pathlib import Path
import runpy
m=runpy.run_path(str(Path(__file__).with_name('raw-route.py')));globals().update({k:v for k,v in m.items() if not k.startswith('__')}); rr,uu=np.mgrid[:13,:33]
def nearest_dir(s,p):
 x=F.render(p);n,vid=s.hit(0,x,detail=True);cross=cl[np.any(np.isin(cl,vid),axis=1)];coords=x[cross].mean(1);z=s.scene(0).compute_closest_points(o.core.Tensor(coords.astype('f')),nthreads=1);skin_n=z['primitive_normals'].numpy();G=F.ix[cross].reshape(-1,9);norms=np.zeros((429,3));weight=np.zeros(429)
 for j in range(9):np.add.at(norms,G[:,j],skin_n);np.add.at(weight,G[:,j],1.)
 norms=gaussian_filter(norms.reshape(13,33,3),(1.7,1.7,0));norms/=np.maximum(np.linalg.norm(norms,axis=2,keepdims=True),1.e-12);env=gaussian_filter((weight.reshape(13,33)>0).astype('f'),(1,1));return norms*env[:,:,None]*mask[:,:,None]
if __name__=='__main__':
 for f in [564,578,579]:
  s=State(f);p=arr(ri[f]['released']);raw=arr(ri[f]['gpu']);scores=[]
  for mix in [0,.15,.35,.65,1]:
   v=p+(raw-p)*mix*mask[:,:,None];g=nearest_dir(s,v); anchor=v[0,8];N=unit(np.cross(v[7,9]-v[5,9],v[6,10]-v[6,8]));xdir=unit(v[6,9]-v[6,25]);y=np.array([0.,1.,0.]);axis=next(x for x in ri[f]['caps'] if x['name']=='l calf');axis=unit(np.array(axis['b'])-axis['a']);zdir=unit(np.cross(axis,y));angles=[g,-g]+[unit(c)*mask[:,:,None] for c in (N,-N,xdir,-xdir,y,-y,zdir,-zdir,y+zdir,y-zdir)];
   for n,direction in enumerate(angles):
    for mm in [0,15,40,60]:
     q=v+.001*mm*direction;t=tests(s,q);scores.append([*t,np.linalg.norm(q-p,axis=2).max()*1000,mix,mm,n]);
  both=[z for z in scores if z[2]==0 and z[3]==0 and z[4]<=120];print(f,'tested',len(scores),'best lower contacts without new thighs and <=120mm',np.round(min(both,key=lambda v:v[0]),2),'min over all trials',np.round(min(scores,key=lambda v:v[0]),2),flush=True)