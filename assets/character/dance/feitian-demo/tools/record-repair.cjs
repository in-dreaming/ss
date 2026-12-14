/* Deterministic quarter-speed capture from both actual WebGL modes. */
const path=require('node:path'),fs=require('node:fs'),{spawn}=require('node:child_process');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [file,base='http://127.0.0.1:5237']=process.argv.slice(2);if(!file)throw Error('Provide an output mp4');
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});try{
const p=await b.newPage({viewport:{width:1250,height:900}});await p.goto(base+'/assets/character/dance/feitian-demo/index.html?qa&mode=repaired');await p.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
if(await p.evaluate(()=>window.feitianError))throw Error(await p.evaluate(()=>window.feitianError));
await p.evaluate(()=>{const c=document.createElement('canvas');c.width=1080;c.height=440;const ctx=c.getContext('2d',{alpha:false});const src=document.querySelector('.stage canvas');window.drawComparison=([key,t,overlay])=>{
const a=window.feitian;a.seek(t);ctx.fillStyle='#202920';ctx.fillRect(0,0,c.width,c.height);
const modes=['finished','repaired'];for(let i=0;i<2;i++){a.mode(modes[i]);a.render();let w=src.width,h=src.height,sw=Math.min(w,h*540/395);ctx.drawImage(src,(w-sw)/2,0,sw,h,540*i,45,540,395);}
ctx.fillStyle='#eef3ed';ctx.font='bold 19px "Microsoft YaHei",sans-serif';ctx.fillText('旧防穿修正',15,30);ctx.fillText('接触修复',555,30);
ctx.font='16px "Microsoft YaHei",sans-serif';const title=(key==='band'?'胸带与右上臂':'左袖与左大腿')+(overlay?'（透视着色）':'')+'   '+t.toFixed(3)+' s   ·   ¼×';
ctx.textAlign='right';ctx.fillText(title,1065,29);ctx.textAlign='left';return c.toDataURL('image/jpeg',.94).split(',')[1];};});
fs.mkdirSync(path.dirname(file),{recursive:true});
const cp=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-framerate','30','-i','pipe:0','-c:v','libx264','-crf','19','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',file],{windowsHide:true,stdio:['pipe','ignore','inherit']});
const done=new Promise((resolve,reject)=>{cp.on('error',reject);cp.on('close',n=>n?reject(Error('ffmpeg '+n)):resolve());});
try{for(const [key,target,overlay] of [['band',11.60,false],['band',11.60,true],['sleeve',11.97,false],['sleeve',11.97,true]]){
await p.evaluate(async([k,t,v])=>{window.feitian.focusCase(k,t);await window.feitian.regionOverlay(v);},[key,target,overlay]);
for(let i=-24;i<=24;i++){const t=target+i/120;const buf=Buffer.from(await p.evaluate(x=>window.drawComparison(x),[key,t,overlay]),'base64');for(let n=0;n<(i===0?13:1);n++)if(!cp.stdin.write(buf))await new Promise(r=>cp.stdin.once('drain',r));}}}finally{cp.stdin.end();}await done;
}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
