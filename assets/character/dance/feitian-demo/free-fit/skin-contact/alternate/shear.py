"""Test a coherent shear around the waist plane; an affine transform retains all folds of a triangle mesh."""
from flare import *
def search(p):
 sk=p.sk;top=sk[R<.1];cen=top.mean(0);n=np.linalg.svd(top-cen,full_matrices=False)[2][-1];n=n*np.sign(n[1]);weight=-(sk-cen)@n;weight*=g.smooth((R-.2)/1.3);weight=np.maximum(0,weight);bb=[p.hits(sk,k,True)for k in regions[:2]];hit=[(k,v) for k,v in bb if k];
 if not hit:return []
 co=sk[np.unique(tri[np.unique(np.concatenate([v for k,v in hit]))])].mean(0);base=g.unit((co-cen)*[1,0,1]);side=np.cross(n,base);ans=[]
 for deg in (0,-25,25,-50,50,-80,80,120,-120,180):
  n=base*np.cos(np.radians(deg))+side*np.sin(np.radians(deg));d=weight[:,None]*n
  for z in (.06,.12,.20,.3,.4,.55,.7,.9,1.2):
   q=sk+z*d;k0,k1=p.hits(q,8),p.hits(q,9)
   if not k0 and not k1:
    h=[p.hits(q,k)for k in regions[2:]];ans.append((sum(h),max(h),round(z,2),deg,localself(q)-localself(sk),round(float(np.linalg.norm(q-sk,axis=1).max()*1000))));
    if not any(h):break
 return sorted(ans)
if __name__=='__main__':
 for f in [95,145,353]:
  p=g.Pose(g.ix2[int(f*2)]);print(f,search(p)[:5],flush=True)