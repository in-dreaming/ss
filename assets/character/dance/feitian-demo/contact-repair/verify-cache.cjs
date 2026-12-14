// Compare sparse playback on the same live Three.js geometry the demo uses to the offline solve.
// At the two requested poses, also read each repaired position attribute back from WebGL2.
const fs=require('node:fs'),path=require('node:path'),{chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [work,cacheDir=__dirname,base='http://127.0.0.1:5237',check='all',candidateFile]=process.argv.slice(2);
if(!work)throw Error('Expected extraction work directory');
(async()=>{const meta=JSON.parse(fs.readFileSync(path.join(cacheDir,'cache.json'))),n=meta.vertexCount,sz=n*3*4;
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 try{const p=await browser.newPage();for(const fname of ['cache.json',meta.file])await p.route('**/repair-under-test/'+fname,r=>r.fulfill({path:path.join(cacheDir,fname),contentType:fname.endsWith('.json')?'application/json':'application/octet-stream'}));
  await p.goto(base+'/assets/character/dance/feitian-demo/contact-repair/extract.html');
  await p.evaluate(async()=>{const raw=await(await import('./extract.mjs')).setup(),{loadContactRepair}=await import('./playback.mjs'),repair=await loadContactRepair(raw.g,new URL('./repair-under-test/',location.href));
   const {T,scene,g}=raw,renderer=new T.WebGLRenderer({antialias:false}),camera=new T.PerspectiveCamera(42,1,.03,20);renderer.setSize(160,160);camera.position.set(0,1.1,3);camera.lookAt(0,1,0);scene.overrideMaterial=new T.MeshBasicMaterial({side:T.DoubleSide});
   const expectedNames=new Set(raw.meta.nodes.map(p=>p.name)),stats=[];let gpu=false;
   g.group.traverse(m=>{if(!expectedNames.has(m.name))return;m.onAfterRender=()=>{if(!gpu)return;
    const gl=renderer.getContext(),program=gl.getParameter(gl.CURRENT_PROGRAM),attr=gl.getAttribLocation(program,'position'),binding=gl.getVertexAttrib(attr,gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING);
    if(!binding)throw Error('WebGL2 did not bind the repaired position attribute');
    const ref=m.geometry.attributes.position.array,out=new Float32Array(ref.length),prev=gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    gl.bindBuffer(gl.ARRAY_BUFFER,binding);gl.getBufferSubData(gl.ARRAY_BUFFER,0,out);gl.bindBuffer(gl.ARRAY_BUFFER,prev);let err=0;
    for(let i=0;i<out.length;i++)err=Math.max(err,Math.abs(out[i]-ref[i]));stats.push({mesh:m.name,maxGpuVsLiveAttributeM:err});
   };});
   window.test=(f,wantGPU)=>{const t=f*raw.meta.frameTime;raw.applyBase(t);const start=performance.now();const active=repair.apply(t),ms=performance.now()-start;gpu=wantGPU;stats.length=0;if(gpu)renderer.render(scene,camera);gpu=false;
    return {xyz:raw.positions(),active,ms,readbacks:stats.slice()};};
  });
  const fd=fs.openSync(candidateFile||path.join(work,'repaired.f32'),'r'),old=fs.openSync(path.join(work,'cloth.f32'),'r'),ref=Buffer.alloc(sz),src=Buffer.alloc(sz),v=new Float32Array(ref.buffer,ref.byteOffset,n*3),s=new Float32Array(src.buffer,src.byteOffset,n*3);
  let max=0,gpuMax=0,worst={},noChange=0,changed=0;const milliseconds=[],readbacks={};
  const frames=check==='all'?Array.from({length:meta.frameCount},(_,f)=>f):[0,7,54,195,297,342,348,359,400,498,744,348,359];
  try{for(const f of frames){
    const want=f===348||f===359,res=await p.evaluate(([f,g])=>window.test(f,g),[f,want]),buf=Buffer.from(res.xyz,'base64'),live=new Float32Array(buf.buffer,buf.byteOffset,n*3);fs.readSync(fd,ref,0,sz,sz*f);fs.readSync(old,src,0,sz,sz*f);
    for(let i=0;i<n;i++){const j=i*3,err=Math.hypot(live[j]-v[j],live[j+1]-v[j+1],live[j+2]-v[j+2]);if(err>max){max=err;worst={frame:f,index:i};}if(v[j]===s[j]&&v[j+1]===s[j+1]&&v[j+2]===s[j+2]){if(live[j]!==s[j]||live[j+1]!==s[j+1]||live[j+2]!==s[j+2])throw Error('Unaffected position changed');noChange++;}else changed++;}
    if(want){if(res.readbacks.length!==meta.nodes.length)throw Error('Missing repaired mesh GPU readback');readbacks[f]=res.readbacks;for(const r of res.readbacks)gpuMax=Math.max(gpuMax,r.maxGpuVsLiveAttributeM);}
    milliseconds.push(res.ms);if(f%200===0)console.log('verified',f);
  }}finally{fs.closeSync(fd);fs.closeSync(old);}
  milliseconds.sort((a,b)=>a-b);
  const report={framesTested:frames.length,regionAndSeamVertices:n,changedVertexFrameCount:changed,unchangedVertexFrameCount:noChange,maxRenderedAttributeVsSolveM:max,worst,gpuPositionBufferMaxErrorM:gpuMax,gpuChecks:readbacks,quantizationMetres:meta.unit,cpuApplyMilliseconds:{median:milliseconds[Math.floor(frames.length*.5)],p95:milliseconds[Math.floor(frames.length*.95)]},cacheSha256:meta.sha256};
  if(max>Math.sqrt(3)*meta.unit*.51||gpuMax>1e-7)throw Error('Position reconstruction failure '+JSON.stringify(report));fs.writeFileSync(path.join(cacheDir,'playback-check.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
