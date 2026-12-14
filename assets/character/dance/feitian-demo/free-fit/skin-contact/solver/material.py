"""Remove a hem/leg crossing by allowing the hem to slide upward along existing cloth material lines."""
from geometry import *
from scipy.spatial import Delaunay
# Collapse two layers in chart space only when constructing the displacement field.
uv0=np.round(uv,3);coo,ii=np.unique(uv0,axis=0,return_inverse=True);tot=np.bincount(ii);dtri=Delaunay(coo,qhull_options='Qbb Qc Qz Q12');tree=cKDTree(coo)
def chart(q,coords):
 avg=np.column_stack([np.bincount(ii,q[:,k])/tot for k in range(3)]);si=dtri.find_simplex(coords,tol=1.e-6);x=coords.copy();miss=si<0
 if miss.any():
  x[miss]=coo[tree.query(x[miss])[1]];si[miss]=dtri.find_simplex(x[miss],tol=1.e-5)
 mat=dtri.transform[si];b=np.einsum('ijk,ik->ij',mat[:,:2],x-mat[:,2]);w=np.c_[b,1-b.sum(1)];return np.einsum('ij,ijk->ik',w,avg[dtri.simplices[si]]).astype('f')
def prep(p,ff):
 vv=np.unique(ids[ff]);cc=c[vv];mr=r[vv].min();start=max(1.5,min(4.5,mr-2));mid=np.median(cc);width=max(2.6,(cc.max()-cc.min())*.6+1.6);cap=smooth((r-start)/(12-start));wt=np.exp(-.5*((c-mid)/width)**2);return (cap*wt,chart(p.sk,uv),start,mid,width)
def slid(p,pre,amt):
 env,orig,start,mid,width=pre;uv1=uv.copy();uv1[:,0]-=amt*env;return chart(p.sk,uv1)-orig
