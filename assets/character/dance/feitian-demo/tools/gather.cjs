const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../../../../..'),{chromium}=require(path.join(root,'node_modules/playwright-core'));
const [dir,base='http://127.0.0.1:5237',stride='1',mode='sim']=process.argv.slice(2);
if(!dir)throw Error('usage: node gather.cjs outdir [preview base] [sample every N frames] [sim|guide]');
(async()=>{fs.mkdirSync(dir,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-timer-throttling']});
 try{const p=await b.newPage({viewport:{width:800,height:650}});await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa&gather'+(mode==='finished'?'&finish=1':''));await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
  const info=await p.evaluate(async(mode)=>{if(window.feitianError)throw Error(window.feitianError);const app=window.feitian;app.mode(mode==='finished'?'finished':mode!=='guide');const u=await import('./tools/contact-gather.js');window.gather=u.mount(app);return window.gather.staticData();},mode);
  const dh=require('node:crypto');info.inputs={};for(const rel of ['motion/feitian.bin','garment/proxy.json','garment/garment.mjs','garment/transfer.bin','physics/positions.i16.bin','contact-finish/contact.mjs']){const file=path.join(__dirname,'..',rel);if((!rel.includes('contact-finish')||mode==='finished')&&fs.existsSync(file))info.inputs[rel]=dh.createHash('sha256').update(fs.readFileSync(file)).digest('hex');}info.mode=mode;
  fs.writeFileSync(path.join(dir,'surface.json'),JSON.stringify(info));
  const frames=await p.evaluate(async stride=>{const events=(await(await fetch('./motion/events.json')).json()).events;const s=new Set(events.map(e=>e.frame));for(let i=0;i<window.feitian.frames;i+=stride)s.add(i);s.add(window.feitian.frames-1);return [...s].sort((a,b)=>a-b);},Number(stride));
  fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify(frames));
  const fd=fs.openSync(path.join(dir,'snapshots.bin'),'w');try{for(let i=0;i<frames.length;i+=10){const s=await p.evaluate(f=>window.gather.batch(f),frames.slice(i,i+10));fs.writeSync(fd,Buffer.from(s,'base64'));if(i%100===0)console.log(i+'/'+frames.length);}}finally{fs.closeSync(fd);}
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

