"""Bake the repaired visible garment. Input is captured from the actual Three.js scene.

py -3.12 run.py input-directory posed-skin-directory --workers 6 --threads 2
Use --frames 348,359 for a pilot. Same inputs and solver may resume with the same progress file.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_v]='1'
import argparse,concurrent.futures,hashlib,json,multiprocessing,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from measure import load

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,separators=(',',':')),encoding='utf8');tmp.replace(path)
def init(root,bodydir,total,threads):
    from solver import RepairTopology
    global state
    d=Path(root);top=np.load(d/'topology.npz');rest=top['rest'];tri=top['triangles'];region=top['region'];n=len(rest)
    shape=(total,n,3);raw=np.memmap(d/'cloth.f32',dtype='<f4',mode='r',shape=shape);result=np.memmap(d/'repaired.f32',dtype='<f4',mode='r+',shape=shape)
    meta,frames,sets,bodytri,sizes,poses=load(Path(bodydir))
    state=(RepairTopology(rest,tri,region),raw,result,meta,sets,bodytri,np.cumsum(sizes)[:-1],poses,{f:i for i,f in enumerate(frames)},threads)
def bake(frame):
    top,raw,result,meta,sets,bodytri,cut,poses,ids,threads=state
    row=poses[ids[frame]];b=np.split(row,cut);joint=b[0].reshape(meta['joints'],4,4);world=b[1].reshape(-1,4,4);vs=[]
    for i,(h,w,js,_) in enumerate(sets):
        v=sum(w[:,k,None]*np.einsum('ij,ijk->ik',h,joint[js[:,k]],optimize=False) for k in range(4))
        vs.append((v@world[i])[:,:3])
    skin=np.ascontiguousarray(np.concatenate(vs),dtype=np.float32);cloth=np.array(raw[frame],copy=True)
    new=top.solve(skin,bodytri,cloth,frame=frame,threads=threads)
    if isinstance(new,tuple):new=new[0]
    new=np.asarray(new,dtype=np.float32)
    if new.shape!=cloth.shape or not np.isfinite(new).all():raise ValueError(f'Non-finite or wrong shape at frame {frame}')
    delta=np.linalg.norm(new-raw[frame],axis=1);result[frame]=new
    return frame,{**{k:v for k,v in top.stats.items() if k in ('beforeEdges','afterEdges','beforeMm','afterMm','iterations')},'movedOver1mm':int((delta>.001).sum()),'peakMm':round(1e3*float(delta.max()),3),'rmsMm':round(1e3*float(np.sqrt(np.mean(delta**2))),3)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);ap.add_argument('bodydir',type=Path);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--frames');ap.add_argument('--force',action='store_true')
    a=ap.parse_args();d=a.directory.absolute();bd=a.bodydir.absolute();n=len(np.load(d/'topology.npz')['rest'])
    total=(d/'cloth.f32').stat().st_size//(12*n)
    if total!=745:raise ValueError(f'Expected all 745 frame slots, got {total}')
    pres=list(range(total)) if not a.frames else sorted(set(int(x) for x in a.frames.split(',')))
    if not pres or min(pres)<0 or max(pres)>=total:raise ValueError('Frame outside clip')
    progress=d/'solve-progress.json';file=d/'repaired.f32';inputs={'solver':sha(Path(__file__).with_name('solver.py')),'topology':sha(d/'topology.npz'),'poses':sha(bd/'snapshots.bin'),'cloth':sha(d/'cloth.f32')}
    rec={'inputs':inputs,'frames':{}}
    if progress.exists():
        pre=json.loads(progress.read_text());rec=pre if pre.get('inputs')==inputs and file.exists() else rec
    if not file.exists() or file.stat().st_size!=total*n*12:
        with file.open('wb') as fp:fp.truncate(total*n*12)
        rec['frames']={}
    todo=[i for i in pres if str(i) not in rec['frames'] or a.force];now=time.perf_counter()
    if not todo:return
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(d),str(bd),total,a.threads)) as ex:
        futures={ex.submit(bake,f):f for f in todo}
        for j,v in enumerate(concurrent.futures.as_completed(futures),1):
            f,row=v.result();rec['frames'][str(f)]=row
            if j%12==0 or j==len(todo):
                save_json(progress,rec);print(f'{j}/{len(todo)} | {len(rec["frames"])} saved | {time.perf_counter()-now:.0f}s',flush=True)
    if len(rec['frames'])==total:print('All frames solved.',flush=True)
if __name__=='__main__':
    multiprocessing.freeze_support();main()
