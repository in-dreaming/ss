// Verify provenance and region-wise genuine neural deformation in the full fitted dancer bake.
// Run after rebake.cjs. A partial bake or a cache for another costume fails this check.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const get=p=>fs.readFileSync(path.resolve(__dirname,p)),json=p=>JSON.parse(get(p)),hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const m=json('cache.json'),p=json('../garment/proxy.json'),clip=json('../../motion/clip.json'),buf=get(m.file);
assert.equal(m.fixture,false);assert.equal(m.frameCount,clip.frames);assert.equal(m.frameCount,745);assert.equal(m.vertexCount,p.rest.length/3);assert.equal(m.v3Active,true);assert.equal(m.model,'tiny_nedo_v3_w32');
assert.equal(buf.length,m.vertexCount*6*m.frameCount);assert.equal(hash(buf),m.sha256);assert.equal(hash(new Float32Array(p.rest)),m.restSha256);assert.equal(hash(new Uint32Array(p.indices)),m.indicesSha256);
for(const [file,digest] of Object.entries(m.inputs)){assert.equal(hash(get(file)),digest,'Input changed after bake: '+file);}
if(m.surfaceFinish){const sf=m.surfaceFinish;assert.equal(hash(get('surface-finish.py')),sf.correctionSourcesSha256);for(const [file,digest] of Object.entries(sf.snapshotManifest))assert.equal(hash(get((m.slitRelease&&file.replaceAll('\\','/')==='garment/transfer.bin'?m.slitRelease.baseline+'/':'../')+file)),digest,'Surface inputs changed: '+file);assert.ok(sf.maxAdditionalOffsetMm<=120.2);}
const predecessor=m.calfRepair?get(m.calfRepair.reference+'/'+m.file):buf;
if(m.calfRepair){
 const a=m.calfRepair;assert.equal(hash(predecessor),a.referenceSha256);const n=m.vertexCount,sk=p.sections.skirt[1],bands=p.layout.skirt.columns;
 for(const [name,digest] of Object.entries(a.sources))assert.equal(hash(get('../'+name)),digest,'Calf repair source changed '+name);
 let changed=0;for(let f=0;f<m.frameCount;f++){const o=f*n*6,next=(f+1)*n*6;
 if(!predecessor.subarray(o,next).equals(buf.subarray(o,next))){changed++;assert.ok(f>=a.activeNativeFrames[0]&&f<=a.activeNativeFrames[1],'Calf change outside reported interval');}
 assert.ok(predecessor.subarray(o+sk*6,next).equals(buf.subarray(o+sk*6,next)),'Calf repair changed ribbon');assert.ok(predecessor.subarray(o,o+bands*6).equals(buf.subarray(o,o+bands*6)),'Calf repair moved skirt waistband');}
 assert.equal(changed,a.changedNativeFrames);
}
if(m.slitRelease){const r=m.slitRelease,bg=m.beltGuide,base=get(r.baseline+'/physics/'+m.file),belt=get(bg.file),cols=p.layout.skirt.columns*2,N=m.vertexCount;
 assert.equal(hash(base),r.baseCacheSha256);assert.equal(hash(belt),bg.sha256);assert.equal(bg.source,r.baseCacheSha256);assert.equal(hash(get('../garment/transfer.bin')),r.transferSha256);assert.equal(belt.length,cols*6*m.frameCount);
 if(r.waistAttachment)assert.equal(hash(get('../'+r.waistAttachment.renderer)),r.waistAttachment.sha256,'Sewn waist corners changed');
 for(const [file,digest] of Object.entries(r.implementationHashes||{}))assert.equal(hash(get('../'+file)),digest,'Release source changed '+file);
 for(let f=0;f<m.frameCount;f++){const o=f*N*6,lo=r.activeNativeFrames[0],hi=r.activeNativeFrames[1];
  assert.ok(belt.subarray(f*cols*6,(f+1)*cols*6).equals(base.subarray(o,o+cols*6)),'Waistband supports differ');
  assert.ok(buf.subarray(o+p.sections.ribbon[0]*6,o+N*6).equals(base.subarray(o+p.sections.ribbon[0]*6,o+N*6)),'Ribbon changed');
  if(f<lo||f>hi)assert.ok(base.subarray(o,o+N*6).equals(predecessor.subarray(o,o+N*6)),'Outside slit window changed');}
}
assert.deepEqual(m.regions,['skirt','ribbon']);const result={frames:m.frameCount,duration:m.duration,step:m.frameTime,vertexCount:m.vertexCount,triangles:m.triangles,model:m.model,precision:m.precision,sha256:m.sha256,bodySkinSamples:m.bodyContourSampleVertices,validatedInputCount:Object.keys(m.inputs).length,pieces:{}};
const b=new Int16Array(buf.buffer,buf.byteOffset,buf.byteLength/2),v=m.vertexCount,scale=m.metresPerUnit;
for(const [part,[lo,n]] of Object.entries(p.sections)){
  const s=m.stats[part],pins=p.pins.slice(lo,lo+n).reduce((a,x)=>a+x),r=result.pieces[part]={vertices:n,pins,free:n-pins,triangles:0,framesMoving:0,framesWithResidualOver1mm:0,maxPinnedOffsetMM:0,freeSolverRmsMM:1000*s.rawSolverRms*Math.sqrt(n/(n-pins)),freeAfterContactRmsMM:1000*s.solverResidualRms*Math.sqrt(n/(n-pins))};
  let sum=0,count=0;
  for(let i=0;i<p.indices.length;i+=3){const ri=p.indices.slice(i,i+3).map(x=>p.regions[x]);assert.ok(ri.every(x=>x===ri[0]),'A triangle joins the skirt to the ribbon');if(ri[0]===part)r.triangles++;}
  for(let f=0;f<m.frameCount;f++){
    let max=0,delta=0;
    for(let j=lo;j<lo+n;j++){
      const k=3*(f*v+j),d=Math.hypot(b[k],b[k+1],b[k+2])*scale;
      if(p.pins[j]){r.maxPinnedOffsetMM=Math.max(r.maxPinnedOffsetMM,1000*d);continue;}
      sum+=d*d;count++;max=Math.max(max,d);
      if(f)delta=Math.max(delta,Math.hypot(b[k]-b[k-v*3],b[k+1]-b[k-v*3+1],b[k+2]-b[k-v*3+2])*scale);
    }
    if(max>.001)r.framesWithResidualOver1mm++;if(delta>.001)r.framesMoving++;
  }
  r.freeTotalRmsMM=1000*Math.sqrt(sum/count);
  assert.ok(r.pins&&r.free&&r.triangles);assert.ok(s.pinMaxError<.00015,'A pin drifted from its driven skin target');if(part==='skirt'&&!m.slitRelease)assert.ok(r.maxPinnedOffsetMM<(m.surfaceFinish?50.3:.15),'Waist contact exceeded its allowed 50 mm');if(part==='skirt'&&m.slitRelease){r.maxReleasedSeamResidualMM=r.maxPinnedOffsetMM;delete r.maxPinnedOffsetMM;r.beltSupportMatchesOriginal=true;}r.maxPinErrorRelativeToDrivenSkinMM=1000*s.pinMaxError;assert.ok(r.freeSolverRmsMM>2&&r.freeAfterContactRmsMM>2);assert.ok(r.framesMoving>.90*(m.frameCount-1));assert.ok(r.framesWithResidualOver1mm>.90*m.frameCount);
}
fs.writeFileSync(path.join(__dirname,'verification.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result,null,2));

