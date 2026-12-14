from flare import *
for f in [95,145,353]:
 p=g.Pose(np.argmin(abs(g.tm-f*g.normstep)));base=localself(p.sk);options=[]
 for aw,vw in [(.08,.085),(.14,.14),(.23,.2),(.4,.35),(1.,.50),(99.,.50)]:
  for mode in [False,True]:
   best,scores=field(p,angular=aw,vertical=vw,multiplicative=mode);x,c,m,q=best;offs=q-p.sk;options.append((x,localself(q)-base,round(m*1000),round(float(np.linalg.norm(offs,axis=1).mean()*1000)),aw,vw,mode));
 print(f,sorted(options),flush=True)