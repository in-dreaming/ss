// Sample the actual playback mesh in every mode, without masking the actor. Raw binaries are
// short-lived working files; only the compact per-frame measurements belong in verification/.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [out,mode,base='http://127.0.0.1:5237']=process.argv.slice(2);
if(!out||!['raw','finished','repaired'].includes(mode))throw Error('Usage: node compare-repair-gather.cjs outputDir raw|finished|repaired [base]');
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
(async()=>{fs.mkdirSync(out,{recursive:true});const root=path.resolve(__dirname,'..');const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{const p=await b.newPage({viewport:{width:760,height:490}});await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa&gather&mode='+mode);await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:150000});
 const info=await p.evaluate(async mode=>{
  if(window.feitianError)throw Error(window.feitianError);
  const a=window.feitian; a.mode(mode==='raw'?true:mode);
  if(a.modeName !== undefined && a.modeName !== mode)throw Error('Unexpected live mode '+a.modeName+', requested '+mode);
  a.seek(0);
  const [map,buff,g]=await Promise.all([fetch('./garment/transfer.json').then(r=>r.json()),fetch('./garment/transfer.bin').then(r=>r.arrayBuffer()),import('./tools/contact-gather.js')]);
  const body=g.mount(a),staticData=body.staticData(),packed=[];
  const e=[[],[],[]],verts=[],triangles=[[],[],[]],regsets=[new Set(),new Set(),new Set()];let totalVerts=0;
  for(const m of a.garment.group.children){
    const info=map[m.name],idx=m.geometry.index.array,cat=new Uint8Array(buff,info.audit,info.n);
    const remap=new Int32Array(info.n).fill(-1),seen=new Set(),ids=[];
    function id(i){if(remap[i]<0){remap[i]=totalVerts++;ids.push(i);}return remap[i];}
    for(let i=0;i<idx.length;i+=3){
      const t=[idx[i],idx[i+1],idx[i+2]];if(cat[t[0]]&&cat[t[0]]===cat[t[1]]&&cat[t[0]]===cat[t[2]])triangles[cat[t[0]]-1].push(...t.map(id));
      for(const [u,v] of [[t[0],t[1]],[t[1],t[2]],[t[2],t[0]]]){
        if(!cat[u]||cat[u]!==cat[v])continue;
        const lo=Math.min(u,v),hi=Math.max(u,v),key=lo*info.n+hi;if(seen.has(key))continue;seen.add(key);
        const r=cat[u]-1,x=id(lo),y=id(hi);e[r].push(x,y);regsets[r].add(x);regsets[r].add(y);
      }
    }
    verts.push({attr:m.geometry.attributes.position,ids});
  }
  function b64(u){let t='';for(let i=0;i<u.length;i+=24000)t+=String.fromCharCode(...u.subarray(i,i+24000));return btoa(t);}
  window.captureBatch=frames=>{
    // Preserve the reference 682/1000/1000 audit sample order and all dense mesh vertices.
    const points=[],bones=[];for(const f of frames){
      bones.push(body.batch([f]));const p=new Float32Array(totalVerts*3);let ti=0;
      for(const {attr,ids} of verts)for(const id of ids){p[ti++]=attr.getX(id);p[ti++]=attr.getY(id);p[ti++]=attr.getZ(id);}
      points.push(b64(new Uint8Array(p.buffer)));
    }return {points,bones};
  };
  return {staticData,frameCount:a.frames,denseVertices:totalVerts,vertexIds:regsets.map(s=>Array.from(s)),edgeOffsets:e.map(x=>x.length/2),edges:e,triangles,step:a.step,mode,appMode:document.querySelector('#mode')?.textContent};
 },mode);
 const inputs={};const sources=['motion/feitian.bin','garment/transfer.bin','garment/garment.mjs','physics/positions.i16.bin','contact-finish/contact.mjs','demo.js'];if(mode==='repaired'){const settings=JSON.parse(fs.readFileSync(path.join(root,'contact-repair/cache.json')));sources.push('contact-repair/playback.mjs','contact-repair/cache.json','contact-repair/'+settings.file);if(settings.sha256!==hash(path.join(root,'contact-repair',settings.file)))throw Error('Unverified repair cache');}for(const rel of sources)inputs[rel]=hash(path.join(root,rel));
 info.staticData.inputs=inputs;info.staticData.mode=mode;
 fs.writeFileSync(path.join(out,'surface.json'),JSON.stringify(info.staticData));delete info.staticData;
 const faces=new Uint32Array(info.triangles.flat()),top=new Uint32Array(info.edges.flat());
 fs.writeFileSync(path.join(out,'triangles.bin'),Buffer.from(faces.buffer));fs.writeFileSync(path.join(out,'topology.bin'),Buffer.from(top.buffer));
 info.faceCounts=info.triangles.map(a=>a.length/3);delete info.triangles;delete info.edges;info.inputs=inputs;
 fs.writeFileSync(path.join(out,'dense.json'),JSON.stringify(info));const frames=Array.from({length:info.frameCount},(_,i)=>i);
 fs.writeFileSync(path.join(out,'frames.json'),JSON.stringify(frames));const fb=fs.openSync(path.join(out,'snapshots.bin'),'w'),fd=fs.openSync(path.join(out,'dense.bin'),'w');try{
 for(let i=0;i<frames.length;i+=8){
   const f=frames.slice(i,i+8),s=await p.evaluate(xs=>window.captureBatch(xs),f);
   for(let j=0;j<f.length;j++){fs.writeSync(fd,Buffer.from(s.points[j],'base64'));fs.writeSync(fb,Buffer.from(s.bones[j],'base64'));}
   if(i%160===0)console.log(mode,i+'/'+frames.length);
 }
 }finally{fs.closeSync(fd);fs.closeSync(fb);}
 for(const rel of sources)if(hash(path.join(root,rel))!==inputs[rel])throw Error('Source changed during capture: '+rel);
 console.log(JSON.stringify({mode,vertices:info.denseVertices,edges:info.edgeOffsets,frames:info.frameCount,appMode:info.appMode}));
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
