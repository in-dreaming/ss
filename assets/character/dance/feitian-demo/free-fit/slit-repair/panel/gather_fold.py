"""Smooth opening with a distributed gather under the waistband, leaving the NeDO hem free."""
from support import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from fix_seam import repair
import hashlib
prof=np.array([1,.86,.72,.60,.50,.40,.29,.17,.07,.02,0,0,0])
def ease(f):return smooth((f-405)/13)*smooth((480-f)/12)
def remap(z,top,lower,fold=True):
 R,U=np.mgrid[:13,:33];v=np.clip((U-12)/20,0,1);wgt=(v-.15*(1-np.exp(-v/.15)))/(1-.15*(1-np.exp(-1/.15)))
 am=np.maximum(top*prof,lower*np.array([1]*5+[.9,.7,.4,.13,0,0,0,0]));dest=U-am[:,None]*wgt;lo=dest.astype(int);hi=np.minimum(lo+1,32);mix=(dest-lo)[:,:,None];q=z[R,lo]*(1-mix)+z[R,hi]*mix
 if not fold:return q.astype('f')
 # Material accumulates below the waist as the open lip glides. Soft gathers grow below
 # the belt, run longitudinally to the free edge, and vanish before the unmodified hem.
 tc=np.gradient(q,axis=1);tr=np.gradient(q,axis=0);n=np.cross(tc,tr);n/=np.maximum(1e-7,np.linalg.norm(n,axis=2,keepdims=True));out=q-q.mean(1,keepdims=True);flip=np.sum(n*out,axis=2)<0;n[flip]*=-1
 width=np.linalg.norm(np.gradient(z,axis=1),axis=2);qwidth=np.linalg.norm(tc,axis=2);shortening=np.maximum(0.,width**2-np.minimum(width,qwidth)**2)**.5
 env=smooth(R/2)*smooth((10-R)/3)*smooth((U-12)/4);phase=(U-13.)*1.55+.22*np.sin(.6*R)
 wave=np.sin(phase);q+=n*(np.minimum(.023,.67*shortening)*(wave+.65)*env)[:,:,None]
 return q.astype('f')
def quality(x,q):
 ix=qa.clothes[1];a=np.linalg.norm(np.diff(q,axis=0),axis=2)[:8,14:]/np.linalg.norm(np.diff(x,axis=0),axis=2)[:8,14:];b=np.linalg.norm(np.diff(q,axis=1),axis=2)[:8,14:]/np.linalg.norm(np.diff(x,axis=1),axis=2)[:8,14:];return list(np.round([np.quantile(a,.95),np.quantile(b,.05),a.max(),b.min()],2))
def calc(top,lower,angle,f,fold=True):
 tt=Support(f);z=tt.x
 import support
 old=support.refit;support.refit=lambda *args:remap(z,top,lower,fold)
 try:out,errs,h,n=tt.solve(lower,angle,top=top)
 finally:support.refit=old
 return out,errs,h,n,tt
if __name__=='__main__':
 for f in [420,423,428,438,445,453,460,470]:
  print('frame',f,flush=True)
  for t in [4,6,8,10]:
   out,errs,h,n,tt=calc(t,2.5,70,f);print(t,errs,round(h,2),round(np.linalg.norm(out-tt.x,axis=2).max(),2),quality(tt.x,out),end=' | ')
  print(flush=True)
