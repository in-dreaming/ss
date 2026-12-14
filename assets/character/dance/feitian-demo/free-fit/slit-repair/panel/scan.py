from model import *
from scipy.ndimage import gaussian_filter1d
import open3d as o
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def refit(z,ampl,begin=13,extra=0):
 cols=np.tile(np.arange(33),(13,1));rows=np.tile(np.arange(13)[:,None],(1,33));factor=smooth((cols-begin)/(32-begin)); c=cols-np.broadcast_to(np.asarray(ampl).reshape(-1,1),cols.shape)*factor
 c=np.clip(c,0,32);lo=c.astype(int);hi=np.minimum(32,lo+1);u=(c-lo)[:,:,None];out=z[rows,lo]*(1-u)+z[rows,hi]*u
 return out.astype('f')
class Tester:
 def __init__(self,f):
  body,s,i=parts(f);self.body=body;self.s=s;self.i=i;self.surf=qa.make_scene(body,qa.faces[3]);self.ed=qa.bodyEdges[3];self.gEd=qa.edgesBy[1];self.ft=qa.clothes[1]
 def test(self,q,detail=False):
  q=np.ascontiguousarray(q,'<f4');u,h,fi=qa.cast_edges(qa.make_scene(q,self.ft),self.body,self.ed,True);cc,ch=qa.cast_edges(self.surf,q,self.gEd)
  return (len(u)+len(cc), np.unique(np.r_[self.ft[fi].ravel(),self.gEd[cc].ravel()])) if detail else len(u)+len(cc)
if __name__=='__main__':
 import time
 for f in [420,423,428,438,445,453,460,470]:
  tt=Tester(f);z=Zm[f];print('Frame',f)
  for a in range(0,16,2):
   dz=refit(z,np.array([a]*6+[a*.70,a*.4,0,0,0,0,0]));hits,vi=tt.test(render(dz),1);print(a,hits,np.round((ru[vi].min(),ru[vi].max(),cu[vi].min(),cu[vi].max()),1) if len(vi) else [],np.round(np.max(np.linalg.norm(dz-z,axis=2)),2),end='; ')
  print(flush=True)
