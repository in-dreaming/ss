from lower import *
from fix_seam import repair
gg=groups();data=np.load(T/'ss-slit-drape-delta.npy')
origtri=np.frombuffer((BASE/'garment/transfer.bin').read_bytes(),'<u2',m['n']*3,m['ind']).reshape(-1,3).copy();origw=np.frombuffer((BASE/'garment/transfer.bin').read_bytes(),'<f4',m['n']*3,m['w']).reshape(-1,3).copy()
stats=[];vel=np.linalg.norm(data[1:,:429]-data[:-1,:429],axis=2).max(1);print('delta velocities (m per frame)',[(int(f),round(vel[f],3)) for f in np.argsort(vel)[-8:]],'seam entry',vel[404],vel[480],flush=True)
for f in range(405,481):
 t=Tester(f);new=render(Zm[f]+data[f,:429].reshape(13,33,3));old=t.s;k=2;st=cat(t,gg,k);oe=t.test(old);ne=t.test(new)
 scene=qa.make_scene(t.body,qa.bodyTri);s=[]
 for p in [old,new]:
  points=o.core.Tensor(p.astype('f'));cp=scene.compute_closest_points(points,nthreads=1);d=p-cp['points'].numpy();nn=cp['primitive_normals'].numpy();tag=gg[cp['primitive_ids'].numpy()];inw=(np.sum(d*nn,axis=1)<-.00001)&(tag==2);idx=np.flatnonzero(inw)
  if len(idx):idx=idx[scene.compute_occupancy(o.core.Tensor(p[idx].astype('f')),nthreads=1,nsamples=3).numpy()>.5]
  s.append((1000*np.linalg.norm(d[idx],axis=1).max(),int(idx[np.linalg.norm(d[idx],axis=1).argmax()])) if len(idx) else (0.,None))
 stats.append([f,oe,ne,s[0][0],s[1][0],s[1][1]])
print('outliers',sorted(stats,key=lambda r:-(r[4]-r[3]))[:8],flush=True);print('depth old max new max',max(x[3] for x in stats),max(x[4] for x in stats));print('new-only edge frames',[r for r in stats if r[1]==0 and r[2]>0]);(T/'ss-slit-drape-pelvis-probe.json').write_text(json.dumps(stats,default=float))
