"""Pack solved world positions as sparse, independently gzip-compressed blocks of displacements.
Run: py -3.12 pack.py INPUT_DIR --candidate CANDIDATE.f32 [--out OUTPUT_DIR]. Requires NumPy.
"""
from pathlib import Path
import argparse,gzip,json,hashlib
import numpy as np

def pack(d,out,unit=.000025,block=20,verify=True,candidate=None,knots=None):
    m=json.loads((d/'meta.json').read_text(encoding='utf8'));num=m['frameCount'];n=m['N']
    progress=d/'solve-progress.json'
    if progress.exists():
        checked={int(k) for k in json.loads(progress.read_text())['frames']}
        if checked!=set(range(num)):raise ValueError(f'Only {len(checked)}/{num} solved frames; refusing to publish')
    if n>65535 or n!=sum(len(p['vertices']) for p in m['nodes']):raise ValueError('Invalid vertex map')
    shape=(num,n,3)
    def read(name):
        f=d/name
        if f.stat().st_size!=np.prod(shape)*4:raise ValueError('Incomplete capture '+str(name))
        return np.memmap(f,dtype='<f4',mode='r',shape=shape)
    src=read('cloth.f32');dst=read(candidate if candidate else 'repaired.f32');bytes_out=bytearray()
    def encode(length,delta_at):
      blocks=[];count=0;maxerr=0.;peak=0.
      for lo in range(0,length,block):
        counts=[0];rec=[]
        for f in range(lo,min(lo+block,length)):
            delta=delta_at(f).astype(np.float64);q=np.rint(delta/unit)
            if not np.isfinite(delta).all() or np.max(np.abs(q))>32767:raise ValueError('Correction out of finite int16 range at frame '+str(f))
            ids=np.flatnonzero(np.any(q!=0,axis=1));w=np.zeros((len(ids),4),'<u2')
            if len(ids):
                w[:,0]=np.diff(ids,prepend=0);w[:,1:]=q[ids].astype('<i2').view('<u2')
            counts.append(counts[-1]+len(ids));count+=len(ids);rec.append(w)
            maxerr=max(maxerr,float(np.linalg.norm(q*unit-delta,axis=1).max()));peak=max(peak,float(np.linalg.norm(delta,axis=1).max()))
        words=np.vstack(rec);buf=np.ascontiguousarray(words.T).tobytes();z=gzip.compress(buf,compresslevel=7,mtime=0)
        if verify:
            decoded=np.frombuffer(gzip.decompress(z),dtype='<u2').reshape(4,-1).T;assert np.array_equal(decoded,words)
            for j,f in enumerate(range(lo,min(lo+block,length))):
                part=decoded[counts[j]:counts[j+1]];ix=np.cumsum(part[:,0],dtype=np.int64);actual=np.zeros((n,3),np.float32)
                if len(ix):actual[ix]=part[:,1:].view('<i2').astype(np.float32)*np.float32(unit)
                if np.abs(actual-delta_at(f)).max()>unit*.51:raise ValueError('Failed displacement check at '+str(f))
        blocks.append(dict(start=lo,frameOffsets=counts,offset=len(bytes_out),size=len(z)));bytes_out.extend(z)
      return blocks,count,peak,maxerr
    blocks,count,peak,maxerr=encode(num,lambda f:dst[f]-src[f]);extra=None
    if knots:
        with np.load(knots,allow_pickle=False) as bundle:
            t=np.asarray(bundle['frames'],dtype=np.float64);v=bundle['offsets']
        if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or np.any(t<=0) or np.any(t>=num-1) or np.any(np.abs(t-np.rint(t))<1e-7):raise ValueError('Expected sorted unique fractional frame indices strictly within the clip')
        if v.shape!=(len(t),n,3):raise ValueError('Expected offsets [K,N,3] in rendered vertex order')
        before=len(bytes_out);bs,c,p,e=encode(len(t),lambda f:v[f])
        with Path(knots).open('rb') as source:digestKnots=hashlib.file_digest(source,'sha256').hexdigest()
        extra=dict(frames=t.tolist(),blocks=bs,sourceSha256=digestKnots,nonzeroVertexSamples=c,peakResidualM=p,maxQuantizationErrorM=e,compressedBytes=len(bytes_out)-before)
    out.mkdir(exist_ok=True,parents=True);fname='offsets.bin';digest=hashlib.sha256(bytes_out).hexdigest()
    manifest=dict(schema='feitian-render-contact/1',file=fname,sha256=digest,frameCount=num,frameTime=m['frameTime'],vertexCount=n,nodes=m['nodes'],unit=unit,blockFrames=block,blocks=blocks,inputs=m['inputs'],
                  statistics={'geometryVertexFrames':num*n,'nonzeroVertexFrames':count,'peakWorldDeltaM':peak,'maxQuantizationErrorM':maxerr,'compressedBytes':len(bytes_out),'decodedRecordBytes':count*8},
                  description='Add to NeDO plus the original contact-finish geometry in fitted world metres. No changes to skin, topology or UVs.')
    with (d/(candidate if candidate else 'repaired.f32')).open('rb') as ff:manifest['solvedSha256']=hashlib.file_digest(ff,'sha256').hexdigest()
    if extra:
        manifest['fractional']=extra
        manifest['statistics']['integerCompressedBytes']=len(bytes_out)-extra['compressedBytes']
        manifest['statistics']['decodedRecordBytes']+=extra['nonzeroVertexSamples']*8
    if progress.exists():manifest['solveInputs']=json.loads(progress.read_text())['inputs']
    p=out/(fname+'.next');p.write_bytes(bytes_out);p.replace(out/fname);p=out/'cache.json.next';p.write_text(json.dumps(manifest,separators=(',',':')),encoding='utf8');p.replace(out/'cache.json')
    print(json.dumps(manifest['statistics']),digest)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a.add_argument('--unit',type=float,default=.000025);a.add_argument('--candidate',type=Path,required=True,help='Solved full-size position array to package');a.add_argument('--knots',type=Path,help='NPZ with noninteger indices frames[K] and additional world displacements offsets[K,N,3]');args=a.parse_args();pack(args.input,args.out,args.unit,candidate=args.candidate,knots=args.knots)
