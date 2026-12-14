// Independent browser readback of optional fractional correction keys, interval endpoints and midpoints.
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),{execFileSync}=require('node:child_process');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [work,cacheDir,source,knots,base='http://127.0.0.1:5237']=process.argv.slice(2);
if(!knots)throw Error('Expected WORK CACHE_DIR SOLVED.f32 KNOTS.npz [BASE_URL]');
const synth=`
import numpy as np,sys,json
from pathlib import Path
w,source,knots,tmp=map(Path,sys.argv[1:]);m=json.loads((w/'meta.json').read_text());n=m['N'];F=m['frameCount']
base=np.memmap(w/'cloth.f32',dtype='<f4',mode='r',shape=(F,n,3));end=np.memmap(source,dtype='<f4',mode='r',shape=base.shape)
npz=np.load(knots);times=npz['frames'];d=npz['offsets'];by={};zero=np.zeros((n,3),np.float32)
for idx,t in enumerate(times):by.setdefault(int(t),[]).append((float(t),idx))
all_samples=set()
for l,ks in by.items():
    ticks=[l]+[a for a,b in ks]+[l+1];all_samples.update(ticks);all_samples.update((x+y)/2 for x,y in zip(ticks,ticks[1:]))
samples=sorted(all_samples);file=(tmp/'expected.f32').open('wb')
for t in samples:
    l=int(t);r=min(F-1,l+1);u=t-l;corr=(1-u)*(end[l]-base[l])+u*(end[r]-base[r])
    if u:
        span=[(l,None)]+by[l]+[(r,None)]
        for (ta,a),(tb,b) in zip(span,span[1:]):
            if ta<=t<=tb:
                f=(t-ta)/(tb-ta);corr=corr+(1-f)*(d[a] if a is not None else zero)+f*(d[b] if b is not None else zero);break
    file.write(corr.astype('<f4').tobytes())
file.close();print(json.dumps(samples))
`;
(async()=>{const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'feitian-verify-knots-'));let b,fd;try{
 const frames=JSON.parse(execFileSync('py',['-3.12','-c',synth,work,source,knots,tmp],{encoding:'utf8'}));
 const m=JSON.parse(fs.readFileSync(path.join(cacheDir,'cache.json')));if(!m.fractional)throw Error('Missing fractional data in cache under test');
 b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});const p=await b.newPage();
 for(const f of ['cache.json',m.file])await p.route('**/knot-validation/'+f,r=>r.fulfill({path:path.join(cacheDir,f),contentType:f.endsWith('.json')?'application/json':'application/octet-stream'}));
 await p.goto(base+'/assets/character/dance/feitian-demo/contact-repair/extract.html');
 await p.evaluate(async()=>{const x=await(await import('./extract.mjs')).setup(),fix=await(await import('./playback.mjs')).loadContactRepair(x.g,new URL('./knot-validation/',location.href));
  window.testKnot=f=>{const seconds=f*x.meta.frameTime;x.applyBase(seconds);const prev=x.positions();fix.apply(seconds);return [prev,x.positions()];};
 });let max=0,worst;const n=m.vertexCount,sz=n*12,ref=Buffer.alloc(sz),expected=new Float32Array(ref.buffer,ref.byteOffset,n*3);
 fd=fs.openSync(path.join(tmp,'expected.f32'),'r');
 for(const [i,f] of frames.entries()){
  const [before,after]=(await p.evaluate(f=>window.testKnot(f),f)).map(s=>{const b=Buffer.from(s,'base64');return new Float32Array(b.buffer,b.byteOffset,n*3);});
  if(fs.readSync(fd,ref,0,sz,sz*i)!==sz)throw Error('Incomplete fractional reference');
  for(let k=0;k<n*3;k+=3){const e=j=>after[k+j]-before[k+j]-expected[k+j],err=Math.hypot(e(0),e(1),e(2));if(err>max){max=err;worst={frame:f,vertex:k/3};}}
 }
 const report={sha256:m.sha256,knotCount:m.fractional.frames.length,probes:frames,maxWorldDeltaErrorM:max,worst,limitM:Math.sqrt(3)*m.unit*1.02};
 if(max>report.limitM)throw Error('Fractional interpolation mismatch '+JSON.stringify(report));fs.writeFileSync(path.join(cacheDir,'fractional-playback-check.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
 }finally{if(fd!=null)fs.closeSync(fd);if(b)await b.close();const ref=path.join(tmp,'expected.f32');if(fs.existsSync(ref))fs.unlinkSync(ref);fs.rmdirSync(tmp);}
})().catch(e=>{console.error(e);process.exitCode=1;});
