// Usage: node extract.cjs WORK_DIRECTORY [previewBase]. Use extract.mjs's immutable input stack
// rather than the viewer's default mode, so rebaking never accidentally feeds back this repair.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),{spawnSync}=require('node:child_process');
const root=path.resolve(__dirname,'../../../../..'),{chromium}=require(path.join(root,'node_modules/playwright-core'));
const [out,base='http://127.0.0.1:5237']=process.argv.slice(2);if(!out)throw Error('Expected working directory');
(async()=>{fs.mkdirSync(out,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-timer-throttling']});
 try{const page=await b.newPage();await page.goto(base+'/assets/character/dance/feitian-demo/contact-repair/extract.html');
  const {meta,staticData}=await page.evaluate(async()=>{window.cap=await(await import('./extract.mjs')).setup();return {meta:cap.meta,staticData:cap.staticData};});
  const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'..',f))).digest('hex');
  const deps=['motion/feitian.bin','garment/garment.mjs','garment/proxy.json','garment/transfer.bin','physics/positions.i16.bin','contact-finish/contact.mjs'];
  meta.inputs=Object.fromEntries(deps.map(u=>[u,hash(u)]));for(const [k,v] of Object.entries(staticData))fs.writeFileSync(path.join(out,k+'.bin'),Buffer.from(v,'base64'));
  fs.writeFileSync(path.join(out,'meta.json'),JSON.stringify(meta));const np=spawnSync('py',['-3.12','-c',"import numpy as n,sys;from pathlib import Path; d=Path(sys.argv[1]);n.savez(d/'topology.npz',rest=n.fromfile(d/'rest.bin','<f4').reshape(-1,3),region=n.fromfile(d/'region.bin','u1'),distance=n.fromfile(d/'distance.bin','u1'),triangles=n.fromfile(d/'triangles.bin','<u4').reshape(-1,3))",out],{stdio:'inherit'});if(np.status)throw Error('Could not create NPZ');
  const block=meta.N*12,fd=fs.openSync(path.join(out,'cloth.f32'),'w+');fs.ftruncateSync(fd,meta.frameCount*block);const order=[348,359,342,400,195,297,...Array.from({length:meta.frameCount},(_,i)=>i)],done=new Set();const progress=fs.openSync(path.join(out,'captured-frames.txt'),'w');
  try{for(const f of order){if(done.has(f))continue;const bytes=Buffer.from(await page.evaluate(i=>cap.get(i),f),'base64');if(bytes.length!==block)throw Error('Unexpected frame size');fs.writeSync(fd,bytes,0,bytes.length,f*block);fs.writeSync(progress,f+'\n');done.add(f);if(done.size<=2||done.size%100===0)console.log('frame '+f+' ready '+done.size+'/'+meta.frameCount);}}
  finally{fs.closeSync(fd);fs.closeSync(progress);}
  console.log(JSON.stringify({N:meta.N,frames:done.size,elapsedEnd:new Date().toISOString()}));
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
