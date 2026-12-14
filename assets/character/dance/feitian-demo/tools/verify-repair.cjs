// End-to-end UI check and matched screenshots. Does not edit the motion, skin, or physical cache.
const path=require('node:path'),fs=require('node:fs');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [out=path.join(__dirname,'../verification/repair'),base='http://127.0.0.1:5237']=process.argv.slice(2);
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});try{
 const p=await b.newPage({viewport:{width:1220,height:900},deviceScaleFactor:1});const errors=[];p.on('pageerror',e=>errors.push(String(e)));fs.mkdirSync(out,{recursive:true});
 if(process.env.FEITIAN_TEST_PACKET){for(const name of ['cache.json','offsets.bin'])await p.route('**/contact-repair/'+name,route=>route.fulfill({status:200,path:path.join(process.env.FEITIAN_TEST_PACKET,name),contentType:name.endsWith('.json')?'application/json':'application/octet-stream'}));}
 await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa');await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});if(await p.evaluate(()=>window.feitianError))throw Error(await p.evaluate(()=>window.feitianError));
 if(await p.evaluate(()=>window.feitian.modeName)!=='repaired')throw Error('Default view is not the repaired garment.');
 for(const [key,t] of [['band',11.60],['sleeve',11.97]]){
   for(const [mode,button] of [['raw','yes'],['finished','finish'],['repaired','repair']]){
     await p.locator('[data-sim='+button+']').click();
     await p.evaluate(([key,t])=>{const a=window.feitian;a.focusCase(key,t);a.render();},[key,t]);
     await p.locator('.stage').screenshot({path:path.join(out,key+'-'+mode+'.png')});
   }
 }
 const data=await p.evaluate(()=>{
   const a=window.feitian,s=a.garment.getAuditSamples(),body=[];a.actor.traverse(m=>{if(m.isSkinnedMesh)body.push(m);});
   function getMeshData(){return [Object.values(a.garment.getAuditSamples()).map(v=>v.slice()),body.map(m=>m.getVertexPosition(6,new a.T.Vector3()).applyMatrix4(m.matrixWorld).toArray())];}
   function diff(x,y){let max=0;for(let i=0;i<x.length;i++)for(let j=0;j<x[i].length;j++)max=Math.max(max,Math.abs(x[i][j]-y[i][j]));return max;}
   a.mode('repaired');a.seek(11.97);const first=getMeshData();a.seek(4.5);a.seek(24.7997);a.seek(11.97);const repeat=getMeshData();a.mode('finished');const old=getMeshData();
   const jump=diff(first[0],repeat[0]),bodyChange=diff(first[1],old[1]),meshChange=diff(first[0],old[0]);if(jump>1e-6||bodyChange>1e-7||meshChange<.001)throw Error('Unexpected seek/skin/garment comparison.');
   a.mode('repaired');const ticks=[];for(let i=0;i<60;i++){const t=performance.now();a.apply((318+i)*a.step,false);ticks.push(performance.now()-t);}ticks.sort((x,y)=>x-y);a.seek(11.97);
   return {randomSeekMaxMetres:jump,skinProbeModeChangeM:bodyChange,sleeveMomentModeChangeM:meshChange,cpuPoseAndGarmentMs:{median:ticks[30],p95:ticks[56],samples:ticks.length},meshCount:a.garment.group.children.length,frames:a.frames,mode:a.modeName,displayed:document.querySelector('#framecontact').textContent};
 });
 const before=await p.evaluate(()=>window.feitian.time);await p.locator('#play').click();await p.waitForTimeout(750);await p.locator('#play').click();const after=await p.evaluate(()=>window.feitian.time);if(after<=before)throw Error('Playback did not advance.');
 data.playAdvancedS=after-before;data.pageErrors=errors;if(errors.length)throw Error(errors.join('\n'));
 fs.writeFileSync(path.join(out,'playback-check.json'),JSON.stringify(data,null,2));console.log(JSON.stringify(data));
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
