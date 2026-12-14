// Check the two literal timestamps as well as neighboring half frames. Motion is continuous
// in the player: the displayed 11.97 s is slightly after integer BVH frame 359.
const fs=require('node:fs'),path=require('node:path');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [dir,mode='repaired',base='http://127.0.0.1:5237']=process.argv.slice(2);
if(!dir)throw Error('Usage: node repair-focus.cjs dir repaired|finished|raw [baseURL]');
(async()=>{fs.mkdirSync(dir,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{const p=await b.newPage({viewport:{width:1240,height:900}});await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa&gather&mode='+mode);
 await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
 const meta=await p.evaluate(async mode=>{
   if(window.feitianError)throw Error(window.feitianError);const a=window.feitian;a.mode(mode==='raw'?true:mode);
   const [map,buffer,x]=await Promise.all([fetch('./garment/transfer.json').then(r=>r.json()),fetch('./garment/transfer.bin').then(r=>r.arrayBuffer()),import('./tools/contact-gather.js')]);
   const edges=[[],[],[]];for(const m of a.garment.group.children){const meta=map[m.name],cat=new Uint8Array(buffer,meta.audit,meta.n),ids=m.geometry.index.array,g=m.geometry.attributes.position;const seen=new Set();
     for(let i=0;i<ids.length;i+=3)for(const [u,v] of [[ids[i],ids[i+1]],[ids[i+1],ids[i+2]],[ids[i+2],ids[i]]]){if(!cat[u]||cat[u]!==cat[v])continue;const k=Math.min(u,v)*meta.n+Math.max(u,v);if(seen.has(k))continue;seen.add(k);edges[cat[u]-1].push([g,u,v]);}}
   window.edgeData=f=>{a.apply(f*a.step,false);const buf=new Float32Array(edges.reduce((n,v)=>n+v.length*6,0));let off=0;for(const arr of edges)for(const [g,u,v] of arr)for(const i of [u,v]){buf[off++]=g.getX(i);buf[off++]=g.getY(i);buf[off++]=g.getZ(i);}
     const bytes=new Uint8Array(buf.buffer);let s='';for(let i=0;i<bytes.length;i+=24000)s+=String.fromCharCode(...bytes.subarray(i,i+24000));return btoa(s);};
   window.sampleGather=x.mount(a);
   return {surface:window.sampleGather.staticData(),frames:[347.5,348,11.60/a.step,348.5,358.5,359,11.97/a.step,359.5],counts:edges.map(a=>a.length)};
 },mode);
 fs.writeFileSync(path.join(dir,'surface.json'),JSON.stringify(meta.surface));fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify(meta.frames));
 fs.writeFileSync(path.join(dir,'edges.json'),JSON.stringify({frameIds:meta.frames,counts:meta.counts}));
 fs.writeFileSync(path.join(dir,'snapshots.bin'),Buffer.from(await p.evaluate(f=>window.sampleGather.batch(f),meta.frames),'base64'));
 for(const f of meta.frames)fs.writeFileSync(path.join(dir,'edges-'+f+'.bin'),Buffer.from(await p.evaluate(f=>window.edgeData(f),f),'base64'));
 for(const [key,t] of [['band',11.60],['sleeve',11.97]]){await p.evaluate(([k,t])=>{const a=window.feitian;a.focusCase(k,t);a.render();},[key,t]);await p.locator('.stage').screenshot({path:path.join(dir,key+'.png')});}
 console.log(JSON.stringify({mode,frames:meta.frames,counts:meta.counts}));
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
