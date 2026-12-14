const fs=require('node:fs'),path=require('node:path'), crypto=require('node:crypto'), {chromium}=require(path.join(__dirname,'../../../../../node_modules/playwright-core'));
const out=process.argv[2]||path.join(require('node:os').tmpdir(),'feitian-contact-finish'),base=process.argv[3]||'http://127.0.0.1:5237';fs.mkdirSync(out,{recursive:true});
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-timer-throttling','--use-angle=swiftshader','--enable-unsafe-swiftshader'],headless:true});
 try{const p=await b.newPage({viewport:{width:1050,height:786}});await p.route('**/demo.js',async r=>{const a=await r.fetch();let s=await a.text();const marker='scene.add(garment.group);';if(!s.includes(marker))throw Error('Demo init changed');s=s.replace(marker,marker+`
 const {createContactFinish:makeFinish}=await import('./contact-finish/contact.mjs');
 window.fin=await makeFinish(T,actor,garment);window.useFinish=false;window.measured=[];const garBase=garment.apply;
 garment.apply=(...args)=>{garBase(...args);if(window.useFinish){const s=window.fin.apply();window.measured.push({...s});}};`);await r.fulfill({response:a,body:s});});
 await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa&gather');await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});const err=await p.evaluate(()=>window.feitianError);if(err)throw Error(err);
 const inputs={};for(const f of ['../garment/transfer.bin','../garment/garment.mjs','../physics/positions.i16.bin','contact.mjs'])inputs[f]=crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,f))).digest('hex');
 const frames=process.env.FRAMES?process.env.FRAMES.split(',').map(Number):[0,50,100,150,195,200,250,297,300,348,350,400,450,500,550,600,650,700,744];for(const enabled of [false,true]){
  const dir=path.join(out,enabled?'on':'off');fs.mkdirSync(dir,{recursive:true});
  const info=await p.evaluate(async enabled=>{const a=window.feitian;a.mode(true);window.useFinish=enabled;let x=await import('./tools/contact-gather.js');window.gather=x.mount(a);return window.gather.staticData();},enabled);info.inputs=inputs;fs.writeFileSync(path.join(dir,'surface.json'),JSON.stringify(info));fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify(frames));const fd=fs.openSync(path.join(dir,'snapshots.bin'),'w');
  try{for(let i=0;i<frames.length;i+=12){const arr=await p.evaluate(f=>window.gather.batch(f),frames.slice(i,i+12));fs.writeSync(fd,Buffer.from(arr,'base64'));}}finally{fs.closeSync(fd);}
  for(const frame of [0,195,297,348]){await p.evaluate(f=>{const a=window.feitian;a.seek(f*a.step);a.setShot('full',true);a.render();},frame);await p.locator('canvas').screenshot({path:path.join(dir,'frame-'+frame+'.png')});}
 }
 const m=await p.evaluate(()=>window.measured);fs.writeFileSync(path.join(out,'cost.json'),JSON.stringify({inputs,samples:m},null,2));console.log(m.at(-1));
 }finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
