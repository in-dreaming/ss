"""Measure lengths of new triangle/triangle intersection segments at a zero-thickness skirt.
A crossing line has length. A pair count or line length does not measure visible depth.
"""
import argparse,json,struct
from pathlib import Path
import numpy as np
from delta import read,dat,a,ROOT
def segment(tria,trib,eps=1e-8):
    pts=[]
    for x,y in [(tria,trib),(trib,tria)]:
        u=y[1]-y[0];v=y[2]-y[0];n=np.cross(u,v);norm=np.linalg.norm(n)
        if norm<eps:continue
        n=n/norm;d=(x-y[0])@n
        for k in range(3):
            j=(k+1)%3
            if d[k]*d[j]>eps**2 or abs(d[k]-d[j])<eps:continue
            tau=d[k]/(d[k]-d[j])
            if tau< -eps or tau>1+eps:continue
            p=x[k]+tau*(x[j]-x[k]);rel=p-y[0]
            b=np.cross(rel,v)@n/norm;c=np.cross(u,rel)@n/norm
            if b>=-eps and c>=-eps and b+c<=1+eps:pts.append(p)
    if len(pts)<2:return None
    return 1000*max(np.linalg.norm(i-j) for i in pts for j in pts)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);p.add_argument('pairs',type=Path);p.add_argument('output',type=Path);q=p.parse_args()
    m,t,z,off=dat(q.capture);tri=a.unpack(m['parts'][1]['idx'],'<u4',3)
    groups={'outsideKick':[],'duringKick':[]};rows=read(q.pairs)
    for i,r in enumerate(rows):
        assert t[i]==r['t']
        if not r['newFaces']:continue
        v=z[i,off[1]:].reshape(-1,3).astype('f8')
        for x,y in r['newFaces']:
            le=segment(v[tri[x]],v[tri[y]])
            groups['duringKick' if 13.5165315<=t[i]<=15.9831735 else 'outsideKick'].append((x,y,float(t[i]),le))
    out={'method':'Non-coplanar crossing-segment length in mm for newly intersecting triangle pairs after applying the same material chart. This is not a penetration depth. Excludes shared/adjacent sheet boundaries under the common chart; retains the stitched waist in the conservative count.','sourceSha256':m['manifest']}
    for k,v in groups.items():
        values=[(x,y,t,d) for x,y,t,d in v if d is not None]
        bypair={}
        for x,y in sorted({p[:2] for p in v}):
            samples=[(t,d) for xx,yy,t,d in values if (xx,yy)==(x,y)]
            bypair[str((x,y))]=dict(samples=len(samples),maxLengthMm=round(max((d for t,d in samples),default=0),3),at=max(samples,key=lambda s:s[1],default=[None,None])[0])
        out[k]=dict(pairsAtSamples=len(v),distinctPairs=len(bypair),segmentsResolved=len(values),maxLengthMm=round(max((d for x,y,t,d in values),default=0),3),byPair=bypair)
    q.output.write_text(json.dumps(out,indent=2),encoding='utf8')
    print([(k,v['distinctPairs'],v['maxLengthMm']) for k,v in out.items() if k in groups])
if __name__=='__main__':main()