const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../..'),repo=path.resolve(root,'../../../../..'),{chromium}=require(path.join(repo,'node_modules/playwright-core'));
function hash(p){return crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');}
const [out,scope='full',mode='nedo',origin='http://127.0.0.1:5237']=process.argv.slice(2);
if(!out||!['turn','full','half','smoke','survey','exact','kick','calf','calffocus','anchors','quarters','thirds'].includes(scope)||!['nedo','guide'].includes(mode))throw Error('node gather.cjs OUTPUT full|turn|half|smoke nedo|guide [origin]');
(async()=>{fs.mkdirSync(out,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-swiftshader']});try{
const p=await b.newPage({viewport:{width:450,height:300}});const override=process.env.CACHE_OVERRIDE;
const frozen=process.env.SKIN_BASELINE==='1'?path.join(__dirname,'../baseline'):null;
const backup=path.join(__dirname,'baseline');
const sourcesFile=process.env.SKIN_SOURCES||process.env.SLIT_SOURCES;const extras=sourcesFile?JSON.parse(fs.readFileSync(sourcesFile,'utf8').replace(/^\uFEFF/,'')):{};
if(process.env.TRANSFER_OVERRIDE)extras["garment/transfer.bin"]=path.resolve(process.env.TRANSFER_OVERRIDE);
const oldCache=frozen&&path.join(frozen,'physics/cache.json');const defs=JSON.parse(fs.readFileSync(override?path.join(override,'cache.json'):(oldCache&&fs.existsSync(oldCache)?oldCache:path.join(root,'physics/cache.json')),'utf8').replace(/^\uFEFF/,''));
const aux=defs.beltGuide?(typeof defs.beltGuide==='string'?defs.beltGuide:defs.beltGuide.file):null;const beltFile=aux?path.posix.normalize('physics/'+aux):null;if(aux&&override&&fs.existsSync(path.join(override,aux)))extras[beltFile]=path.join(override,aux);
if(frozen&&beltFile&&fs.existsSync(path.join(backup,beltFile)))extras[beltFile]=path.join(backup,beltFile);
const sourcePath=f=>extras[f]?path.resolve(extras[f]):frozen&&!f.startsWith('..')&&fs.existsSync(path.join(frozen,f))?path.join(frozen,f):frozen&&!f.startsWith('..')&&fs.existsSync(path.join(backup,f))?path.join(backup,f):override&&/^physics[\\/](cache.json|positions.i16.bin)$/.test(f)?path.join(override,path.basename(f)):path.join(root,f);
for(const f of new Set([...Object.keys(extras),...(frozen?['garment/transfer.bin','garment/transfer.json','garment/render.mjs','garment/garment.mjs','garment/proxy.json','player.mjs','physics/playback.js','physics/positions.i16.bin','physics/cache.json']:[])])){const file=sourcePath(f);const mime=f.endsWith('.mjs')||f.endsWith('.js')?'text/javascript':f.endsWith('.json')?'application/json':'application/octet-stream';await p.route('**/free-fit/'+f,route=>route.fulfill({path:file,contentType:mime}));}
if(override)for(const f of ['cache.json','positions.i16.bin'])await p.route('**/free-fit/physics/'+f,r=>r.fulfill({path:path.join(override,f),contentType:f.endsWith('.json')?'application/json':'application/octet-stream'}));
await p.goto(origin+'/assets/character/dance/feitian-demo/free-fit/index.html?qa&gather'+(process.env.SKIN_QUERY?'&'+process.env.SKIN_QUERY:''));await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:130000});
const meta=await p.evaluate(mode=>{
 if(window.feitianError)throw Error(window.feitianError);const app=window.feitian,{T,actor,garment}=app;app.mode(mode==='guide'?false:true);app.apply(0,false);
 const m=[];actor.traverse(o=>{if(o.isSkinnedMesh&&o.material?.name==='Body skin')m.push(o)});if(m.length!==1)throw Error('Expected one exposed Aera Body skin');const body=m[0],sk=body.skeleton;
 const to64=u=>{let s='';for(let i=0;i<u.byteLength;i+=24576)s+=String.fromCharCode(...u.subarray(i,i+24576));return btoa(s);};
 const pack=a=>to64(new Uint8Array(a.buffer,a.byteOffset,a.byteLength));
 const geo=body.geometry, attr=(k,n,Ty)=>{const a=geo.attributes[k],v=new Ty(a.count*n);for(let i=0;i<a.count;i++)for(let j=0;j<n;j++)v[n*i+j]=a.getComponent(i,j);return pack(v)};
 const ix=m=>Uint32Array.from(m.geometry.index?.array||Array.from({length:m.geometry.attributes.position.count},(_,i)=>i));
 const belt=garment.group.getObjectByName('belt');if(!belt?.isMesh)throw Error('Rendered belt not found');
 window.beltCapture=ts=>{const n=belt.geometry.attributes.position.count,v=new T.Vector3(),arr=new Float32Array(n*3*ts.length);for(let k=0;k<ts.length;k++){app.apply(ts[k],false);belt.updateWorldMatrix(true,false);for(let i=0;i<n;i++)belt.getVertexPosition(i,v).applyMatrix4(belt.matrixWorld).toArray(arr,(n*k+i)*3);}return pack(arr)};
 const names=['long-ribbon','split-skirt'],parts=names.map(k=>garment.group.getObjectByName(k));if(parts.some(p=>!p?.isMesh))throw Error('Missing clothing');
 const jointNames=['upperarm_l','lowerarm_l','hand_l','middle_01_l','upperarm_r','lowerarm_r','hand_r','middle_01_r'];const joints=jointNames.map(k=>app.bones.get(k));if(joints.some(n=>!n))throw Error('Arm landmark unavailable');
 const probes=[0,12,3000,11555,17820,24823,30000].map(i=>[i,...body.getVertexPosition(i,new T.Vector3()).applyMatrix4(body.matrixWorld).toArray()]);
 window.wardrobeCapture=ts=>{const rows=[];for(const t of ts){app.apply(t,false);sk.update();const bmat=new T.Matrix4().multiplyMatrices(body.matrixWorld,body.bindMatrixInverse),v=new T.Vector3(),row=new Float32Array(16*sk.bones.length+16+3*joints.length+parts.reduce((n,x)=>n+3*x.geometry.attributes.position.count,0));let off=0;
 row.set(sk.boneMatrices.subarray(0,sk.bones.length*16),off);off+=sk.bones.length*16;row.set(bmat.elements,off);off+=16;for(const j of joints){j.getWorldPosition(v).toArray(row,off);off+=3;}
 for(const g of parts){g.updateWorldMatrix(true,false);const a=g.geometry.attributes.position;for(let i=0;i<a.count;i++){g.getVertexPosition(i,v).applyMatrix4(g.matrixWorld).toArray(row,off);off+=3;}}
 if(off!==row.length)throw Error('Bad row length');rows.push(pack(row))}return rows};
 return {beltVertexCount:belt.geometry.attributes.position.count,frames:app.frames,step:app.step,jointNames,boneNames:sk.bones.map(x=>x.name),base:attr('position',3,Float32Array),w:attr('skinWeight',4,Float32Array),j:attr('skinIndex',4,Uint16Array),i:pack(ix(body)),bind:body.bindMatrix.elements,probes,parts:parts.map(g=>({name:g.name,n:g.geometry.attributes.position.count,idx:pack(ix(g))}))};
},mode);
const dt=meta.step,ts=new Set();if(scope==='full'||scope==='half')for(let i=0;i<meta.frames;i+=scope==='half'?.5:1)if(i<=meta.frames-1)ts.add(+((i*dt).toFixed(9)));
if(scope==='survey'){for(let i=0;i<meta.frames;i+=8)ts.add(+((i*dt).toFixed(9)));for(const i of [180,182.5,245.25,265,273.5,281.5,426,435,441.5,466,467.5,571,585])ts.add(+((i*dt).toFixed(9)));}
if(scope!=='smoke')for(let i=Math.ceil(11.6/dt*4);i/4*dt<=11.97+1e-11;i++)ts.add(+((i/4*dt).toFixed(9)));
for(const x of [0,11.60,11.97])ts.add(x);if(scope==='exact'||scope==='kick'){ts.clear();ts.add(0);ts.add(14.60);ts.add(+(438*dt).toFixed(9));if(scope==='kick')for(let i=13.8/dt|0;i<15.9/dt;i+=.25)ts.add(+(i*dt).toFixed(9));}if(scope==='calf'||scope==='calffocus'){ts.clear();ts.add(0);const [lo,hi]=scope==='calf'?[544,634]:[572,585];for(let f=lo;f<=hi;f+=.25)ts.add(+(f*dt).toFixed(9));}if(scope==='anchors'||scope==='quarters'){ts.clear();ts.add(0);if(scope==='quarters')for(let q=0;q<=(meta.frames-1)*4;q++)ts.add(+(q*.25*dt).toFixed(9));for(const f of [95,353,438,578,579])ts.add(+(f*dt).toFixed(9));for(const s of [3.17,11.60,11.77,11.97,14.60])ts.add(s);}if(scope==='thirds'){ts.clear();ts.add(0);for(let f=0;f<meta.frames-1;f++)for(const k of [1,2])ts.add(+((f+k/3)*dt).toFixed(9));}const times=[...ts].sort((a,b)=>a-b);
const sources=['garment/ribbon-path.json','garment/proxy.json','physics/cache.json','physics/positions.i16.bin','../motion/clip.json','../motion/feitian.bin','../wardrobe-study/feitian-garments.glb','../../../body/metahuman_hanfu/hanfu-dancer.glb'];
sources.push('garment/garment.mjs','garment/render.mjs','garment/transfer.bin','garment/transfer.json','physics/playback.js','../physics/playback.js','../motion/player.js','player.mjs');
const overlayFiles=['skin-contact/playback.mjs','skin-contact/cache.json','skin-contact/displacements.bin'];
if(process.env.SKIN_TRACK==='1'||fs.readFileSync(sourcePath('player.mjs'),'utf8').includes('skin-contact/playback.mjs'))sources.push(...overlayFiles);
if(beltFile)sources.push(beltFile);sources.push(...Object.keys(extras)); const manifest={};for(const f of new Set(sources)){const q=sourcePath(f);if(!fs.existsSync(q))throw Error('Missing capture source: '+q);manifest[f]=hash(q);}
fs.writeFileSync(path.join(out,'meta.json'),JSON.stringify({...meta,times,scope,mode,manifest,qaQuery:process.env.SKIN_QUERY||''}));const fd=fs.openSync(path.join(out,'capture.bin'),'w'),belt=fs.openSync(path.join(out,'belt.bin'),'w');try{
 for(let i=0;i<times.length;i+=10){const slice=times.slice(i,i+10),rows=await p.evaluate(x=>window.wardrobeCapture(x),slice);for(const r of rows)fs.writeSync(fd,Buffer.from(r,'base64'));fs.writeSync(belt,Buffer.from(await p.evaluate(t=>window.beltCapture(t),slice),'base64'));if(i%160===0)console.log(i+'/'+times.length);}
}finally{fs.closeSync(fd);fs.closeSync(belt)}for(const [f,sha] of Object.entries(manifest))if(hash(sourcePath(f))!==sha)throw Error('Source changed: '+f);console.log(JSON.stringify({capture:scope,count:times.length,step:dt,parts:meta.parts.map(p=>[p.name,p.n])}));
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1});
