from flare import *
cap=g.TEM/'ss-skin-c9bc-anchors';g.other.init(cap,cap);m,g.tm,g.snap,g.split=g.dat(cap)
for t in (3.17,11.77,14.6,19.266474):
 i=np.argmin(abs(g.tm-t));p=g.Pose(i);b,s=field(p,angular=.14,vertical=.14);z=b[-1];base=localself(p.sk);ans=[]
 for f in [0,.35,.5,.6,.7,.8,.9,1.]:
  now=p.sk+f*(z-p.sk);ans.append([f,[p.hits(now,k) for k in regions],localself(now)-base,round(float(np.linalg.norm(now-p.sk,axis=1).max())*1000)])
 print('requested',t,'actual',g.tm[i],ans,flush=True)