"""Quantify the lengths and material locations of newly intersecting non-neighbor skirt faces."""
import argparse,importlib.util,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];verify=ROOT/'slit-repair/verification';sys.path.insert(0,str(verify))
from delta import a,read,dat
sp=importlib.util.spec_from_file_location('resolved_segments',verify/'self-details.py');seg=importlib.util.module_from_spec(sp);sp.loader.exec_module(seg)
def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('contacts',type=Path);p.add_argument('out',type=Path);q=p.parse_args();m,t,z,off=dat(q.capture);tri=a.unpack(m['parts'][1]['idx'],'<u4',3);rows=read(q.contacts)
    g=read(ROOT/'garment/transfer.json')['split-skirt'];buf=(ROOT/'garment/transfer.bin').read_bytes()
    ix=np.frombuffer(buf,'<u2',g['n']*3,g['ind']).reshape(-1,3);w=np.frombuffer(buf,'<f4',g['n']*3,g['w']).reshape(-1,3);offsign=np.frombuffer(buf,'<f4',g['n'],g['distance']);uv=np.stack(((ix//33*w).sum(-1),(ix%33*w).sum(-1)),1)[tri];mn=uv.min(1);mx=uv.max(1)
    out=[]
    for i,r in enumerate(rows):
        assert t[i]==r['t']
        clot=z[i,off[1]:].reshape(-1,3).astype('f8');rr=[]
        for x,y in r['newFaces']:
            gap=np.maximum(mn[x],mn[y])-np.minimum(mx[x],mx[y]);wrap=32+min(mn[x,1],mn[y,1])-max(mx[x,1],mx[y,1])
            if max(mn[x,0],mn[y,0])<=1 and gap[0]<=1.05 and gap[1]>1.05 and wrap<=1.05:continue
            d=seg.segment(clot[tri[x]],clot[tri[y]])
            if d is not None:rr.append((d,x,y))
        if rr:
            d,x,y=max(rr);layers={}
            for length,tx,ty in rr:
                key='-'.join(sorted('lining' if offsign[tri[h]].mean()>0 else 'outer' for h in (tx,ty)));item=layers.setdefault(key,dict(count=0,peakMm=0));item['count']+=1;item['peakMm']=max(item['peakMm'],round(length,3))
            out.append(dict(layers=layers,t=float(t[i]),frame=round(float(t[i]/m['step']),7),newPairs=len(rr),peakNewCrossingLengthMm=round(d,3),faces=[x,y],materials=np.stack((uv[x].mean(0),uv[y].mean(0))).round(2).tolist()))
    rep=dict(sourceSha256=m['manifest'],method='Length of new non-coplanar intersection segment across non-neighbor material regions. Neighboring portions at the sewn waist are excluded. This is not a measure of penetration depth.',samples=len(t),peak=max(out,key=lambda r:r['peakNewCrossingLengthMm'],default=None),rows=out)
    q.out.write_text(json.dumps(rep),encoding='utf8');print(rep['peak'])
if __name__=='__main__':main()