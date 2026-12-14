"""Check nonadjacent source triangle pairs in corresponding, actual rendered skirt meshes.
The same topology-correct material chart filters both poses, irrespective of their binding.
Direct raw intersections on a double-layered UV-mapped skirt include coincident seams.
"""
from pathlib import Path
import os,argparse,json
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np,open3d as o
from delta import dat,read,a,ROOT
def run(folder,chart,indices):
    m,t,z,off=dat(folder);tri=a.unpack(m['parts'][1]['idx'],'<u4',3).astype('i4')
    mesh=o.geometry.TriangleMesh();mesh.triangles=o.utility.Vector3iVector(tri)
    q=read(ROOT/'garment/transfer.json')['split-skirt'];b=chart.read_bytes()
    cols=read(ROOT/'garment/proxy.json')['layout']['skirt']['columns'];n=q['n']
    ix=np.frombuffer(b,'<u2',n*3,q['ind']).reshape(-1,3);w=np.frombuffer(b,'<f4',n*3,q['w']).reshape(-1,3)
    uv=np.stack(((ix//cols*w).sum(-1),(ix%cols*w).sum(-1)),1)[tri];mn=uv.min(1);mx=uv.max(1)
    for i in indices:
        mesh.vertices=o.utility.Vector3dVector(z[i,off[1]:].reshape(-1,3).astype('f8'))
        pairs=np.array(mesh.get_self_intersecting_triangles(),dtype='i4').reshape(-1,2)
        x,y=pairs.T;gap=np.maximum(mn[x],mn[y])-np.minimum(mx[x],mx[y]);far=np.any(gap>1.05,axis=1)
        # An optional second count excludes near-neighbor upper faces that meet around the
        # sewn waist ring. The main, more conservative count keeps those intersections.
        seamDistance=cols-1+np.minimum(mn[x,1],mn[y,1])-np.maximum(mx[x,1],mx[y,1])
        atWaist=(np.maximum(mn[x,0],mn[y,0])<=1)&(gap[:,0]<=1.05)&(gap[:,1]>1.05)&(seamDistance<=1.05)
        ps=lambda hits:{tuple(sorted(map(int,v))) for v in hits}
        yield len(pairs),ps(pairs[far]),ps(pairs[far&~atWaist])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('out',type=Path);p.add_argument('--chart',type=Path,default=ROOT/'garment/transfer.bin');p.add_argument('--step',type=float,default=0);p.add_argument('--from-t',type=float,default=0);p.add_argument('--to-t',type=float,default=25);q=p.parse_args()
    mo,t,_,_=dat(q.old);mn,tn,_,_=dat(q.new);assert np.array_equal(t,tn) and mo['parts']==mn['parts']
    sel=np.flatnonzero((t>=q.from_t)&(t<=q.to_t));assert len(sel),'Empty sample interval';ids=[sel[0]]
    for i in sel[1:]:
        if t[i]>=t[ids[-1]]+q.step:ids.append(i)
    rows=[]
    for i,(rawO,ob,obNoWaist),(rawN,nb,nbNoWaist) in zip(ids,run(q.old,q.chart,ids),run(q.new,q.chart,ids)):
        rows.append(dict(t=float(t[i]),oldPairs=len(ob),newPairs=len(nb),introduced=len(nb-ob),resolved=len(ob-nb),newFaces=sorted(nb-ob),oldRaw=rawO,newRaw=rawN,excludingAdjacentSewnWaist=dict(oldPairs=len(obNoWaist),newPairs=len(nbNoWaist),introduced=len(nbNoWaist-obNoWaist),resolved=len(obNoWaist-nbNoWaist))))
    q.out.write_text(json.dumps(rows),encoding='utf8')
    print('Poses',len(rows),'new where clear',sum(x['newPairs']>0 and x['oldPairs']==0 for x in rows),'count increased',sum(x['newPairs']>x['oldPairs'] for x in rows))
if __name__=='__main__':main()