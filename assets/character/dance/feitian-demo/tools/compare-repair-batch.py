"""Parallel, deterministic exact equivalent of compare-repair-measure.py.
Use temporary workspace for intermediate batch reports; writes a complete 745-frame result.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,concurrent.futures,importlib.util,json,multiprocessing,subprocess,sys,time
from pathlib import Path
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,separators=(',',':')),encoding='utf8');tmp.replace(p)
def init():
    global mod
    p=Path(__file__).with_name('compare-repair-measure.py');spec=importlib.util.spec_from_file_location('repair_measure',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def worker(item):
    d,w,lo,hi,threads,ui,reuse=item
    dest=w/str(lo);dest.mkdir(exist_ok=True,parents=True)
    mod.run(d,dest/'dense.json',{195,297,342,348,359,400},threads,set(range(lo,hi)),dest if ui else None,reuse)
    return dest
def fresh_worker(item):
    d,w,lo,hi,threads,ui,reuse=item
    dest=w/str(lo);dest.mkdir(exist_ok=True,parents=True)
    cmd=[sys.executable,'-B',str(Path(__file__).with_name('compare-repair-measure.py')),str(d),str(dest/'dense.json'),'--threads',str(threads),'--only',','.join(map(str,range(lo,hi)))]
    if ui:cmd+=['--ui',str(dest)]
    if reuse:cmd+=['--reuse-identical',*map(str,reuse)]
    subprocess.run(cmd,check=True);return dest
def run(d,out,ui,w,workers,threads,merge_only=False,chunk=32,fresh=False,reuse=None):
    allf=read(d/'frames.json')
    if allf!=list(range(745)):raise ValueError('Expected complete chronologically ordered clip')
    jobs=[(d,w,lo,min(lo+chunk,len(allf)),threads,bool(ui),reuse) for lo in range(0,len(allf),chunk)];dirs=[];now=time.perf_counter()
    if merge_only:
        dirs=[w/str(item[2]) for item in jobs]
        if not all((p/'dense.json').is_file() for p in dirs):raise ValueError('Missing one or more batches')
    else:
      pool=concurrent.futures.ThreadPoolExecutor(max_workers=workers) if fresh else concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=init)
      with pool as ex:
        futs=[ex.submit(fresh_worker if fresh else worker,x) for x in jobs]
        for n,f in enumerate(concurrent.futures.as_completed(futs),1):
            dirs.append(f.result());print(f'{n}/{len(jobs)} batches, {time.perf_counter()-now:.1f}s',flush=True)
    dirs.sort(key=lambda p:int(p.name));rows=[read(s/'dense.json') for s in dirs];full={**rows[0],'frames':sum([s['frames'] for s in rows],[]),'probeMaxErrorM':max(k['probeMaxErrorM'] for k in rows)}
    if [a['f'] for a in full['frames']]!=allf:raise RuntimeError('Lost or duplicate capture')
    if any(r['inputs']!=full['inputs'] or r['mode']!=full['mode'] or r['topologySha256']!=full['topologySha256'] for r in rows):raise RuntimeError('Mixed captures')
    if reuse:full['bitIdenticalToFinishedFrames']=sum([s['bitIdenticalToFinishedFrames'] for s in rows],[])
    save(out,full)
    if ui:
        contacts=[read(s/'contact.json')for s in dirs];edges=[read(s/'edges.json')for s in dirs]
        frames=sum([k['frames'] for k in contacts],[]);regions={}
        for r,v in contacts[0]['regions'].items():
            hi=max(frames,key=lambda f:f['regions'][r]['maxMm']);regions[r]={**v,'maxMm':hi['regions'][r]['maxMm'],'frame':hi['f'],'framesOver2mm':sum(f['regions'][r]['maxMm']>2 for f in frames),'framesOver10mm':sum(f['regions'][r]['maxMm']>10 for f in frames)}
        save(ui/'contact.json',{**contacts[0],'threeProbeMaxErrorM':full['probeMaxErrorM'],'regions':regions,'frames':frames});save(ui/'edges.json',{**edges[0],'frames':{f:v for q in edges for f,v in q['frames'].items()}})
if __name__=='__main__':
    multiprocessing.freeze_support();p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);p.add_argument('scratch',type=Path);p.add_argument('--ui',type=Path);p.add_argument('--merge-only',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=1);p.add_argument('--chunk',type=int,default=32);p.add_argument('--fresh',action='store_true',help='Release Open3D, Embree and all frame data between batches');p.add_argument('--reuse-identical',nargs=3,type=Path,metavar=('CAPTURE','DENSE','UI'));a=p.parse_args();run(a.directory,a.output,a.ui,a.scratch,a.workers,a.threads,a.merge_only,a.chunk,a.fresh,a.reuse_identical)
