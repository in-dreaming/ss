// Freeze the real continuous Three.js animation, finish pass and cache interpolation near the
// requested turn. Writes sparse local audit inputs for check-half.py (outside the ss repo).
const fs=require('node:fs'),path=require('node:path'),{chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [out,cacheDir=__dirname,base='http://127.0.0.1:5237',scope='focus']=process.argv.slice(2);
(async()=>{fs.mkdirSync(out,{recursive:true});const m=JSON.parse(fs.readFileSync(path.join(cacheDir,'cache.json')));const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});try{
 const p=await b.newPage();for(const name of ['cache.json',m.file])await p.route('**/half-cache/'+name,r=>r.fulfill({path:path.join(cacheDir,name),contentType:name.endsWith('json')?'application/json':'application/octet-stream'}));
 await p.goto(base+'/assets/character/dance/feitian-demo/contact-repair/extract.html');
 const stat=await p.evaluate(async()=>{const x=await(await import('./extract.mjs')).setup(),fix=await(await import('./playback.mjs')).loadContactRepair(x.g,new URL('./half-cache/',location.href)),{T}=x,skins=[];
  x.scene.traverse(o=>{if(o.isSkinnedMesh&&['Body skin','Face skin'].includes(o.material?.name))skins.push(o);});
  if(skins.length!==2)throw Error('Both body and face skin meshes are required');
  const tri=[];let off=0;for(const s of skins){for(const i of s.geometry.index.array)tri.push(i+off);off+=s.geometry.attributes.position.count;}
  function enc(a){const u=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);let s='';for(let i=0;i<u.length;i+=24e3)s+=String.fromCharCode(...u.subarray(i,i+24e3));return btoa(s);}
  const skin=new Float32Array(off*3),v=new T.Vector3();
  window.half=f=>{const t=f*x.meta.frameTime;x.applyBase(t);const previous=x.positions();fix.apply(t);const candidate=x.positions();if(previous===candidate)return null;
   let k=0;for(const m of skins)for(let i=0;i<m.geometry.attributes.position.count;i++){m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld);skin[k++]=v.x;skin[k++]=v.y;skin[k++]=v.z;}return {previous,candidate,skin:enc(skin)};};
  return {tri:enc(new Uint32Array(tri)),skinnedVertices:off};
 });fs.writeFileSync(path.join(out,'skin-tri.bin'),Buffer.from(stat.tri,'base64'));const tested=scope==='all'?Array.from({length:m.frameCount-1},(_,i)=>i+.5):[346.5,347.5,348,348.5,349.5,357.5,358.5,359,359.5,360.5],frames=[],identical=[];
 for(let i=0;i<tested.length;i+=7){const ii=tested.slice(i,i+7),rows=await p.evaluate(ff=>ff.map(f=>half(f)),ii);
   for(const [j,a] of rows.entries()){const f=ii[j];if(!a){identical.push(f);continue;}frames.push(f);for(const k of ['previous','candidate','skin'])fs.writeFileSync(path.join(out,k+'-'+f+'.bin'),Buffer.from(a[k],'base64'));}
 }
 fs.writeFileSync(path.join(out,'frames.json'),JSON.stringify({frames,tested,identical,frameTime:m.frameTime,sha:m.sha256,vertexCount:m.vertexCount}));console.log(JSON.stringify({tested:tested.length,identical:identical.length,changed:frames.length}));
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
