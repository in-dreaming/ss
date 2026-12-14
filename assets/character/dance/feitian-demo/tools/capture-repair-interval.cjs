/* Capture the actual previous finish and the posed skin between BVH samples.
   The two independent pages share a clock value only. Never sample the new cache. */
const fs=require('node:fs'),path=require('node:path');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [dir,base='http://127.0.0.1:5237']=process.argv.slice(2);if(!dir)throw Error('supply a working directory');
(async()=>{fs.mkdirSync(dir,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{const x=await b.newPage(),p=await b.newPage(),demo=base+'/assets/character/dance/feitian-demo/';
await Promise.all([x.goto(demo+'contact-repair/extract.html'),p.goto(demo+'index.html?qa&gather&mode=finished')]);
await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
const [step,surf]=await Promise.all([x.evaluate(async()=>{window.cap=await(await import('./extract.mjs')).setup();return cap.meta.frameTime;}),p.evaluate(async()=>{const a=window.feitian;if(!a)throw Error(window.feitianError);a.mode('finished');window.probes=(await import('./tools/contact-gather.js')).mount(a);return probes.staticData();})]);
const frames=[...new Set([...Array.from({length:149},(_,i)=>336+i/4),11.60/step,11.97/step])].sort((a,b)=>a-b);
fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify(frames));fs.writeFileSync(path.join(dir,'surface.json'),JSON.stringify(surf));
const s=fs.openSync(path.join(dir,'snapshots.bin'),'w'),c=fs.openSync(path.join(dir,'cloth.f32'),'w');
try{for(let i=0;i<frames.length;i+=8){const subset=frames.slice(i,i+8);
 const [pos,sk]=await Promise.all([x.evaluate(fs=>fs.map(f=>cap.get(f)),subset),p.evaluate(fs=>probes.batch(fs),subset)]);
 for(const a of pos)fs.writeSync(c,Buffer.from(a,'base64'));fs.writeSync(s,Buffer.from(sk,'base64'));
}}finally{fs.closeSync(s);fs.closeSync(c);}
console.log(frames.length+' independent fractional geometry captures');
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
