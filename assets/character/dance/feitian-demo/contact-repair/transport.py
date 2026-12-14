"""Transport a contact-pose neighbourhood with the actual triangles touched by its cloth."""
import numpy as np
from solver import norm,T,unit,Collider
import minify

def body(f):
    M,raw,sp,out,meta,sets,tri,cut,poses,ids,thr,_=minify.state
    bb=np.split(poses[ids[f]],cut);jm=bb[0].reshape(meta['joints'],4,4);wo=bb[1].reshape(-1,4,4)
    v=np.ascontiguousarray(np.concatenate([(sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,jm[js[:,k]]) for k in range(4))@wo[z])[:,:3] for z,(h,w,js,_) in enumerate(sets)]))
    return v,tri
def basis(p):
    u=unit(p[:,1]-p[:,0]);n=unit(np.cross(u,p[:,2]-p[:,0]));v=np.cross(n,u);return np.stack([u,v,n],axis=1)
def binding(M,key,p,q):
    v,tri=body(key);sc=Collider(v,tri,1);c=sc.sc.compute_closest_points(T(q),nthreads=1);ti=tri[c['primitive_ids'].numpy()];uv=c['primitive_uvs'].numpy();w=np.c_[1-uv.sum(1),uv];closest=(v[ti]*w[:,:,None]).sum(1);rv=np.einsum('ij,ikj->ik',q-closest,basis(v[ti]));alpha=np.clip(norm(q-p)/.002,0,1)
    for i in range(8):alpha=np.maximum(alpha,.92*(M.A@alpha))
    return ti,w,rv,alpha
def warp(M,key,p,q,f,src):
    if not hasattr(M,'binds'):M.binds={}
    if key not in M.binds:M.binds[key]=binding(M,key,p,q)
    tri,w,rv,alpha=M.binds[key];v,_=body(f);tris=v[tri];target=(tris*w[:,:,None]).sum(1)+np.einsum('ik,ikj->ij',rv,basis(tris))
    d=target-src;d*=np.minimum(1,.19/np.maximum(norm(d),.00001))[:,None]
    return minify.seam_mean(M,d*alpha[:,None])

def project(M,sc,src,target,n=12,radius=.032,strict=False):
    p=target.copy();r=M.region;before=[(0,0.)]*3 if strict else minify.counts(M,sc,src)
    best=p.copy();keys=[(1e9,1e9,1e9)]*3
    for it in range(n+1):
        bad,g,nor,ee,t=M._classify(sc,p)
        for k in (1,2,3):
            ids=r[bad]==k;eds=r[ee[:,0]]==k;nc=int(eds.sum());mm=float(g[ids].max(initial=0)*1000)
            # Retain a compact movement to the target as soon as the existing pose's
            # penetration depth and edge counts are both met, instead of forcing all
            # distant contact fronts in a region to move.
            score=(max(0,mm-before[k-1][1]),max(0,nc-before[k-1][0]),float(np.sum((p[r==k]-target[r==k])**2)))
            if score<keys[k-1]:keys[k-1]=score;best[r==k]=p[r==k]
        if it==n or (not len(bad) and not len(ee)):break
        d=np.zeros_like(p);weights=np.zeros(len(p),'f')
        d[bad]=nor*(g+.0022)[:,None];weights[bad]=1
        if len(ee):
            a,b=ee.T;v=p[b]-p[a];L=norm(v);hit=p[a]+t[:,None]*v
            # The triangle normal at the crossing chooses the currently touched skin
            # side, even when both garment endpoints lie in different outside pockets.
            cps=sc.sc.compute_closest_points(T(np.ascontiguousarray(hit)),nthreads=sc.n);sn=cps['primitive_normals'].numpy()
            for ix in [a,b]:
                nn=np.einsum('ij,ij->i',p[ix]-hit,sn)
                amp=np.clip(.0019-nn,0,.018)
                for j in range(3):np.add.at(d[:,j],ix,sn[:,j]*amp)
                np.add.at(weights,ix,(amp>.00001)*1.)
        d/=np.maximum(weights[:,None],1.);d=M._spread(d,weights>0,3);d=minify.seam_mean(M,d)
        move=p+d-target;move*=np.minimum(1,radius/np.maximum(norm(move),.00001))[:,None];p=target+move
    return best

