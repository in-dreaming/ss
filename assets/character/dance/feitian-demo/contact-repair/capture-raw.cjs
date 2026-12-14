// Capture the fitted, NeDO-driven render mesh before the legacy contact finish; indexed like cloth.f32.
const fs=require('node:fs'),path=require('node:path'),{chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [d,base='http://127.0.0.1:5237']=process.argv.slice(2);
(async()=>{let fd;const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{const p=await b.newPage();await p.goto(base+'/assets/character/dance/feitian-demo/contact-repair/extract.html');
 const [F,N]=await p.evaluate(async()=>{const x=await(await import('./extract.mjs')).setup();window.raw=f=>{x.applyRaw(f*x.meta.frameTime);return x.positions();};return [x.meta.frameCount,x.meta.N];});
 const sz=N*3*4;fd=fs.openSync(path.join(d,'raw-cloth.f32'),'w+');fs.ftruncateSync(fd,F*sz);
 const ids=[...new Set([...Array.from({length:38},(_,i)=>336+i),...Array.from({length:F},(_,i)=>i)])],done=[];
 for(let i=0;i<F;i+=8){const s=ids.slice(i,i+8),a=await p.evaluate(ns=>ns.map(window.raw),s);for(const [j,v] of a.entries()){const buf=Buffer.from(v,'base64');if(buf.byteLength!==sz)throw Error('Wrong sample size');fs.writeSync(fd,buf,0,sz,s[j]*sz);done.push(s[j]);}
   fs.writeFileSync(path.join(d,'raw-cloth-frames.json'),JSON.stringify(done));if(i===32||i%120===0)console.log(done.length,'written');}
}finally{if(fd!=null)fs.closeSync(fd);await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
