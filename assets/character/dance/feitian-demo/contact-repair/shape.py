"""Relax garment edge lengths near a verified contact pose while certifying each accepted sweep."""
import numpy as np
from minify import minimize, counts, seam_mean, quantize
from solver import norm
def regularize(M,sc,p0,q0,nround=9):
    q=q0.copy();r=M.region
    tri=M.allTri if hasattr(M,'allTri')else M.tri
    e=np.unique(np.sort(np.r_[tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]]],axis=1),axis=0)
    a,b=e.T;l0=norm(p0[b]-p0[a]);ok=l0>.0003;a,b,l0=a[ok],b[ok],l0[ok]
    # Weighted stretch correction, with short edges favoured relative to long edges.
    w=np.clip(.008/l0,.5,3);degree=np.bincount(np.r_[a,b],weights=np.r_[w,w],minlength=len(q)).astype('f')[:,None]
    for it in range(nround):
        p=q.copy()
        for sweep in range(36):
            d=p[b]-p[a];l=norm(d);s=np.clip(1-l0/np.maximum(l,.00001),-.6,.8)
            delta=d*(w*s)[:,None]; dv=np.stack([np.bincount(a,weights=delta[:,j],minlength=len(p))-np.bincount(b,weights=delta[:,j],minlength=len(p)) for j in range(3)],axis=1).astype('f')
            # A tiny bending term discourages sharp ridges at triangle boundaries.
            resid=p-p0
            p+=.75*dv/np.maximum(degree,1)+.08*(M.A@resid-resid)
            if sweep%5==4:p=p0+seam_mean(M,p-p0)
        # Starting q is known to have no contacts. Only those smooth moves which stay
        # on its collision-free side survive the exact vertex and edge checks.
        p,info=minimize(M,sc,p,q,margin=.001)
        p=quantize(p0+seam_mean(M,p-p0),p0);c=counts(M,sc,p)
        if all(e==0 and mm==0 for e,mm in c):q=p
    return q
