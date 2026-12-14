// Gather every high-resolution edge whose endpoints belong to the same inspected garment region.
// The edge test also sees crossings between audited vertices.
const fs=require('node:fs'),path=require('node:path'),{chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [dir,base='http://127.0.0.1:5237',mode='raw']=process.argv.slice(2);
(async()=>{fs.mkdirSync(dir,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});try{
 const p=await b.newPage();await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa'+(mode==='finished'?'&finish=1':''));await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:100000});
 const scan=await p.evaluate(async mode=>{
  if(window.feitianError)throw Error(window.feitianError);const a=window.feitian, [regions,buf,aud,events]=await Promise.all([fetch('./garment/transfer.json').then(r=>r.json()),fetch('./garment/transfer.bin').then(r=>r.arrayBuffer()),fetch('./verification/'+(mode==='finished'?'finished-contact':'contact')+'.json').then(r=>r.json()),fetch('./motion/events.json').then(r=>r.json())]);
  const edges=[[],[],[]];for(const m of a.garment.group.children){const meta=regions[m.name],cat=new Uint8Array(buf,meta.audit,meta.n),ids=m.geometry.index.array;
    const seen=new Set();for(let i=0;i<ids.length;i+=3){for(const [u,v] of [[ids[i],ids[i+1]],[ids[i+1],ids[i+2]],[ids[i+2],ids[i]]]){if(!cat[u]||cat[u]!==cat[v])continue;
      const lo=Math.min(u,v),hi=Math.max(u,v),k=lo*meta.n+hi;if(seen.has(k))continue;seen.add(k);edges[cat[u]-1].push([m.geometry.attributes.position,lo,hi]);}}}
  const frames=[...new Set([...events.events.map(e=>e.frame),...Object.values(aud.regions).map(e=>e.frame)])];
  window.getEdges=f=>{a.seek(f*a.step);const out=new Float32Array(edges.reduce((n,x)=>n+x.length*6,0));let k=0;
    for(const items of edges)for(const [attr,u,v] of items)for(const j of [u,v]){out[k++]=attr.getX(j);out[k++]=attr.getY(j);out[k++]=attr.getZ(j);}
    const bytes=new Uint8Array(out.buffer);let s='';for(let i=0;i<bytes.length;i+=24000)s+=String.fromCharCode(...bytes.subarray(i,i+24000));return btoa(s);};
  return {frameIds:frames,counts:edges.map(a=>a.length)};
 },mode);fs.writeFileSync(path.join(dir,'edges.json'),JSON.stringify(scan));
 for(const f of scan.frameIds){fs.writeFileSync(path.join(dir,'edges-'+f+'.bin'),Buffer.from(await p.evaluate(f=>window.getEdges(f),f),'base64'));}
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
