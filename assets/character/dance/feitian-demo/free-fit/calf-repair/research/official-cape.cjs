/* Instrument only the output of the upstream Three.js example; use its own rig,
   inputs, time step and shaders. Usage: node official-cape.cjs GIT_TREE THREE_0.174.0_PACKAGE OUTPUT.json */
const P=require('node:path'),fs=require('node:fs'),{execFileSync}=require('node:child_process'),crypto=require('node:crypto');
const {chromium}=require(P.resolve(__dirname,'../../../../../../../node_modules/playwright-core'));
const [up,three,out]=process.argv.slice(2);const total=180;
const sha=execFileSync('git',['-C',up,'rev-parse','HEAD'],{encoding:'utf8'}).trim();if(sha!=='d191873e9884e951caafde9fc64914d63d9a00c0')throw Error('Check the release/version before running');
let html=fs.readFileSync(P.join(up,'examples/three/index.html'),'utf8'),htmlSha=crypto.createHash('sha256').update(html).digest('hex');
html=html.replace('function animate() {','let auditN=0;window.auditCloth=[];window.auditIx=Array.from(capeGeo.index.array);async function animate() {').replace('requestAnimationFrame(animate);','/* Schedule the next unmodified fixed step after reading the current state. */').replace('        frames++;',`
        const dev=cloth.solver.device,size=cloth.solver.numVerts*16,b=dev.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const enc=dev.createCommandEncoder();enc.copyBufferToBuffer(cloth.solver.posCurrBuf,0,b,0,size);dev.queue.submit([enc.finish()]);await b.mapAsync(GPUMapMode.READ);
        const v=new Float32Array(b.getMappedRange());let bytes=new Uint8Array(v.buffer),txt='';for(let i=0;i<bytes.length;i+=4000)txt+=String.fromCharCode(...bytes.subarray(i,i+4000));window.auditCloth.push({step:++auditN,capsules,positions:btoa(txt)});b.unmap();b.destroy();
        if(auditN<${total})requestAnimationFrame(()=>animate().catch(e=>showErr(String(e.stack||e))));
        frames++;`);
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--enable-unsafe-webgpu','--disable-background-timer-throttling']});try{const p=await b.newPage({viewport:{width:720,height:480}});p.on('pageerror',e=>console.error('error',e));await p.route('**/*',async r=>{const u=new URL(r.request().url());let file;if(u.hostname==='cdn.jsdelivr.net'&&u.pathname.startsWith('/npm/three@0.174.0/'))file=P.join(three,decodeURIComponent(u.pathname.slice('/npm/three@0.174.0/'.length)));else if(u.hostname==='127.0.0.1'&&u.pathname.startsWith('/official/')){file=P.join(up,decodeURIComponent(u.pathname.slice(10)));if(u.pathname.endsWith('/examples/three/index.html'))return r.fulfill({contentType:'text/html',body:html});}else return r.continue();if(!fs.existsSync(file))return r.fulfill({status:404,body:u.pathname});return r.fulfill({path:file,headers:{'access-control-allow-origin':'*','content-type':file.endsWith('.js')?'text/javascript':file.endsWith('.wgsl')?'text/plain':file.endsWith('.json')?'application/json':'application/octet-stream'}});});
 await p.goto('http://127.0.0.1:5237/official/examples/three/index.html');
 await p.waitForFunction(n=>window.auditCloth?.length===n||!!document.querySelector('#err')?.textContent,total,{timeout:170000});
 const q=await p.evaluate(()=>({error:document.querySelector('#err').textContent,frames:window.auditCloth,ix:window.auditIx}));if(q.error)throw Error(q.error);fs.writeFileSync(out,JSON.stringify({...q,commit:sha,htmlSha,three:'0.174.0',dt:1/60}));console.log('completed',q.frames.length,q.ix.length/3);
 }finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1});
