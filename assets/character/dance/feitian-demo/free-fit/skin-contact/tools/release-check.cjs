/* Test the installed release through the same HTML entrypoint that serves the interactive demo. */
const fs=require('node:fs'),p=require('node:path'),{execFileSync}=require('node:child_process'),{createHash}=require('node:crypto');
const D=p.resolve(__dirname,'../..'),C=p.join(D,'skin-contact'),{chromium}=require(p.resolve(D,'../../../../../node_modules/playwright-core'));
const url=(process.env.SS_URL||'http://127.0.0.1:5237')+'/assets/character/dance/feitian-demo/free-fit/';
const read=f=>JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,'')),dig=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const assert=(v,msg)=>{if(!v)throw Error(msg)};
async function run(){
 const track=read(p.join(C,'cache.json')),base=read(p.join(D,'physics/cache.json')),proof=read(p.join(C,'evidence/result.json')),shots=read(p.join(C,'evidence/stills-capture.json')),film=read(p.join(C,'evidence/full-capture.json'));
 assert(track.sha256===dig(p.join(C,track.file))&&track.baseSha256===base.sha256&&proof.trackSha256===shots.current.track&&track.sha256===film.current.track&&track.sha256===proof.trackSha256,'Release source mismatch');
 for(const [k,v]of Object.entries({...shots.assets,...film.assets}))assert(dig(p.join(C,'evidence',k))===v,'Stale '+k);
 const raw=JSON.parse(execFileSync('ffprobe',['-v','error','-show_entries','stream=codec_name,nb_frames,width,height:format=duration','-of','json',p.join(C,'evidence/feitian.mp4')],{encoding:'utf8'}));
 assert(raw.streams[0].codec_name==='h264'&&+raw.streams[0].nb_frames===base.frameCount,'Missing full recording');
 const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});const errors=[];
 try{
  const page=await b.newPage();page.on('pageerror',e=>errors.push(String(e)));await page.goto(url+'index.html?qa&t=3.17&shot=rightShin');await page.waitForFunction(()=>window.feitian&&document.querySelector('#measured').textContent.includes('3.170 s'),null,{timeout:120000});
  const anchors=await page.evaluate(guards=>{const a=window.feitian,out=[];for(const t of guards){a.seek(t);const text=document.querySelector('#measured').textContent;if(!text.includes(t.toFixed(3)+' s')||!text.includes('裙与小腿及脚'))throw Error('Incorrect measured pose '+t);out.push({time:t,text});}return out;},proof.anchors.map(x=>x.t));
  const playback=await page.evaluate(()=>{const a=window.feitian,s=a.garment.group.getObjectByName('split-skirt').geometry;const snap=()=>s.attributes.position.array.slice();a.seek(11.77);const n=snap();a.mode('guide');const g=snap();a.mode('nedo');a.seek(0);a.seek(11.77);const b=snap();if(n.some((v,i)=>v!==b[i])||!n.some((v,i)=>Math.abs(v-g[i])>.001))throw Error('Nonrepeatable seek or missing garment mode');for(let i=0;i<a.frames;i++){a.apply(i*a.step,false);if(!s.attributes.position.array.every(Number.isFinite))throw Error('Nonfinite rendered garment');}return {frames:a.frames,track:a.contact.sha256,repeatError:0};});
  // Exercise the public player controls as well as deterministic frame capture.
  await page.locator('[data-time="11.77"]').click();await page.waitForFunction(()=>Math.abs(window.feitian.time-11.77)<1e-7);
  await page.locator('#whole').click();await page.waitForFunction(()=>window.feitian.playing&&window.feitian.time>0.02&&window.feitian.time<5,null,{timeout:30000});
  await page.locator('#play').click();assert(!(await page.evaluate(()=>window.feitian.playing)),'Pause failed');
  await page.goto(url+'skin-contact/evidence/index.html');await page.waitForFunction(()=>document.querySelectorAll('#table tr').length===4);const media=await page.evaluate(async()=>{const v=document.querySelector('video');v.load();if(!v.videoWidth)await new Promise((ok,no)=>{v.onloadedmetadata=ok;v.onerror=()=>no(Error('Cannot load video'));setTimeout(()=>no(Error('Video load timeout')),20000);});return [v.videoWidth,v.videoHeight,v.duration]});
  assert(!errors.length&&playback.track===track.sha256,'Playback failed');const result={trackSha256:track.sha256,inputs:proof.baseSha256,anchors,playback,video:raw.streams[0],decodedVideo:media,pageErrors:errors};fs.writeFileSync(p.join(C,'evidence/release-check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({frames:playback.frames,verifiedAnchors:anchors.length,video:media,errors}));
 }finally{await b.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1});
