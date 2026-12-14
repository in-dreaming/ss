const fs=require('node:fs'),path=require('node:path');const root=path.resolve(__dirname,'../../../../..');
const {chromium}=require(path.join(root,'node_modules/playwright-core'));
const [out=path.join(__dirname,'../verification'),base='http://127.0.0.1:5237']=process.argv.slice(2);
(async()=>{fs.mkdirSync(out,{recursive:true});const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-timer-throttling']});
try{const page=await b.newPage({viewport:{width:1240,height:900},deviceScaleFactor:1});const errors=[];page.on('pageerror',e=>errors.push(String(e)));const url=base+'/assets/character/dance/feitian-demo/index.html';
 await page.goto(url+'?qa');await page.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:90000});if(await page.evaluate(()=>window.feitianError))throw Error(await page.evaluate(()=>window.feitianError));
 const report=await page.evaluate(async()=>{const a=window.feitian,m=(await(await fetch('./motion/events.json')).json()).events;const q=(f,mode)=>{a.mode(mode);a.seek(f*a.step);return [...a.garment.getAuditSamples().leftSleeve];};
   const u=q(195,true),v=q(195,false),again=q(195,true);let d=0,r=0;for(let i=0;i<u.length;i+=3){d=Math.max(d,Math.hypot(u[i]-v[i],u[i+1]-v[i+1],u[i+2]-v[i+2]));r=Math.max(r,Math.abs(u[i]-again[i]));}
   if(r>1e-6||d<.0001)throw Error('Invalid cloth mode switch or random access.');
   const times=[];a.mode(true);for(let f=0;f<60;f++){const t=performance.now();a.apply((190+f)*a.step,false);times.push(performance.now()-t);}times.sort((a,b)=>a-b);
   return {cpuUpdateMs:{n:60,median:times[30],p95:times[56],note:'Motion, garment CPU updates only. Excludes GPU drawing and UI.'},userAgent:navigator.userAgent,events:m,frames:a.frames,duration:a.motion.duration,cacheVertices:a.cache.vertexCount,cacheV3:a.cache.v3Active,actorJoints:a.bones.size,clothMeshes:a.garment.group.children.length,leftSleeveABMaxMetres:d,repeatErrorMetres:r};
 });for(let i=0;i<report.events.length;i++){const e=report.events[i];await page.locator('#events button').nth(i).click();await page.waitForTimeout(80);const t=await page.evaluate(()=>window.feitian.time);
  if(Math.abs(t-e.time)>.04)throw Error('Event seek failed');await page.screenshot({path:path.join(out,e.id+'.png')});}
 const start=await page.evaluate(()=>window.feitian.time);await page.locator('#play').click();await page.waitForTimeout(1100);await page.locator('#play').click();const end=await page.evaluate(()=>window.feitian.time);if(end<=start)throw Error('Playback did not advance');
 await page.locator('#next').click();const stepped=await page.evaluate(()=>window.feitian.time);await page.locator('#prev').click();const prev=await page.evaluate(()=>window.feitian.time);if(Math.abs(stepped-prev-report.duration/(report.frames-1))>.0001)throw Error('Frame stepping failed');
 await page.locator('[data-sim=finish]').click();await page.locator('#events button').first().click();await page.waitForTimeout(100);
 if(await page.locator('[data-sim=finish]').getAttribute('aria-pressed')!=='true'||!(await page.locator('#mode').textContent()).includes('防穿修正'))throw Error('Contact finish toggle failed');
 report.finishedPanel=await page.locator('#framecontact').textContent();if(!report.finishedPanel.includes('本帧最大深度'))throw Error('Missing audit for optional mode');
 await page.screenshot({path:path.join(out,'leftRaise-finished.png')});
 await page.locator('[data-sim=yes]').click();
 if(await page.locator('#rows button').count()===3){await page.locator('#rows button').first().click();await page.waitForTimeout(100);await page.screenshot({path:path.join(out,'band-contact.png')});}
 report.playAdvancedSeconds=end-start;report.stepSeconds=stepped-prev;report.pageErrors=errors;fs.writeFileSync(path.join(out,'playback-test.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report));if(errors.length)throw Error('Browser errors');
 }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
