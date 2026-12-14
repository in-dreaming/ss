from lower import *
from scipy.ndimage import gaussian_filter
def clamp_layer(z,d,n):
 # Limit to lower material rows; avoid altering the hip, opposite panel, or top line.
 masks=np.outer(smooth((np.arange(13)-2)/1.6),smooth((np.arange(33)-13)/4))
 return z+d.reshape(13,33,1)*n*masks[:,:,None]
def calf(t,base,n,lim=.125):
 high=render(base);need=np.zeros(len(high));grid=np.zeros(429)
 b=np.array([(i/8,j/8,(8-i-j)/8)for i in range(9)for j in range(9-i)],dtype='f')
 for it in range(5):
  x=clamp_layer(base,grid,n);count,ids=t.test(render(x),True)
  if not count:break
  faces=qa.clothes[1][np.any(np.isin(qa.clothes[1],ids),axis=1)];pts=np.einsum('qi,tij->tqj',b,high[faces]);ray=pts.reshape(-1,3);rays=np.c_[ray+n*1.3,np.broadcast_to(-n,ray.shape)].astype('f')
  hit=t.surf.cast_rays(o.core.Tensor(rays),nthreads=1)['t_hit'].numpy().reshape(pts.shape[:2]);off=1.3-hit+.009;top=np.max(np.where((off>0)&(off<lim),np.einsum('tqj,j->tq',pts,n)+off,-10),axis=1);ds=np.clip(top[:,None]-np.einsum('tij,j->ti',high[faces],n),0,lim);ds*=(cu[faces]>13)&(ru[faces]>3);np.maximum.at(need,faces.ravel(),ds.ravel())
  for k in range(3):
   mask=w[:,k]>.01;np.maximum.at(grid,tri[mask,k],need[mask])
  g=grid.reshape(13,33);grid=np.maximum(g,gaussian_filter(g,(.9,1),mode='nearest')*1.1).ravel()
 x=clamp_layer(base,grid,n);return x,grid,t.test(render(x))
if __name__=='__main__':
 gg=groups();data=np.load(T/'ss-slit-pleats-delta.npy')
 for f in [420,423,428,438,445,453,461,470]:
  t=Support(f);q=t.x+data[f,:429].reshape(13,33,3);st=cat(t,gg,1);print(f,end=' ')
  for a in [-90,-60,0,60,90]:
   n=t.up*np.cos(np.radians(a))-t.fore*np.sin(np.radians(a));x,g,e=calf(t,q,n); print(a,e,round(np.max(g),3),end=' | ')
  print(flush=True)
