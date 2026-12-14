/* Render identical camera views from the actual web player, plus one frame per original BVH sample. */
const fs=require('node:fs'),p=require('node:path'),{once}=require('node:events'),{spawn}=require('node:child_process'),{createHash}=require('node:crypto');
const root=p.resolve(__dirname,'../..'),{chromium}=require(p.resolve(root,'../../../../../node_modules/playwright-core')),origin=(process.env.SS_URL||'http://127.0.0.1:5237')+'/assets/character/dance/feitian-demo/free-fit/';
const [mode='stills',dest=p.resolve(root,'skin-contact/evidence'),routes]=process.argv.slice(2);fs.mkdirSync(dest,{recursive:true});const hash=x=>createHash('sha256').update(fs.readFileSync(x)).digest('hex');
const viewpoints=process.env.SKIN_VIEWS_JSON?JSON.parse(fs.readFileSync(process.env.SKIN_VIEWS_JSON,'utf8').replace(/^\uFEFF/,'')):[[3.17,'rightShin','右下腿和脚踝','right-3.17'],[11.77,'leftShin','左下腿和脚踝','left-11.77'],[14.6,'legs','高抬右腿','kick-14.60'],[19.266474,'calf','第 579 帧','frame579']];
async function make(b,prev){
 const page=await b.newPage({viewport:{width:1160,height:850},deviceScaleFactor:1});if(routes){const files=JSON.parse(fs.readFileSync(routes,'utf8'));for(const [k,file]of Object.entries(files))await page.route('**/free-fit/'+k,r=>r.fulfill({path:file,contentType:k.endsWith('.bin')?'application/octet-stream':k.endsWith('.json')?'application/json':'text/javascript'}));}
 const errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.goto(origin+'index.html?qa&gather&t=0'+(prev?'&contact=previous':''));await page.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});const err=await page.evaluate(()=>window.feitianError);if(err)throw Error(err);
 const meta=await page.evaluate(()=>({track:window.feitian.contact?.sha256||null,base:window.feitian.cache.sha256,frames:window.feitian.frames,step:window.feitian.step}));if(Boolean(meta.track)===prev)throw Error('Incorrect contact mode');return {page,meta,errors};}
function snap([time,view,full]){
 const a=window.feitian;a.seek(time);if(!full||!window.movieReady){a.setShot(view);window.movieReady=true;}a.render();
 const can=document.createElement('canvas'),stage=a.renderer.domElement,w=can.width=full?720:490,h=can.height=full?580:425,c=can.getContext('2d'),z=Math.min(stage.width/w,stage.height/h),sw=w*z,sh=h*z;c.drawImage(stage,(stage.width-sw)/2,(stage.height-sh)/2,sw,sh,0,0,w,h);
 return can.toDataURL('image/jpeg',.92);
}
async function compose(page,images,label,full){
 return Buffer.from(await page.evaluate(async({images,label,full})=>{
 const pics=await Promise.all(images.map(src=>new Promise((yes,no)=>{const i=new Image();i.onload=()=>yes(i);i.onerror=no;i.src=src})));
 const c=document.createElement('canvas'),h=full?580:425,w=full?720:490,cx=c.getContext('2d');c.width=pics.length*w;c.height=h+39;
 cx.fillStyle='#263b35';cx.fillRect(0,0,c.width,c.height);cx.fillStyle='#faf7ee';cx.font='bold 16px Microsoft YaHei,sans-serif';for(let i=0;i<pics.length;i++){cx.drawImage(pics[i],i*w,39,w,h);cx.fillText((full?'飞天 · 蒙皮接触　':i?'真实蒙皮修正后　':'上一版　')+label,i*w+13,25);}
 return c.toDataURL('image/jpeg',.93).split(',')[1];
 },{images,label,full}),'base64');}
async function main(){
 const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-renderer-backgrounding','--disable-background-timer-throttling']});
 try{const curr=await make(b,false),prev=mode==='stills'?await make(b,true):null;
 if(mode==='stills'){for(const [t,view,label,file]of viewpoints){const pics=await Promise.all([prev,curr].map(o=>o.page.evaluate(snap,[t,view,false])));fs.writeFileSync(p.join(dest,file+'.jpg'),await compose(curr.page,pics,label+' · '+t.toFixed(3)+' 秒',false));}}
 else if(mode==='full'){const file=p.join(dest,'feitian.mp4'),proc=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-crf','20','-preset','fast','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-movflags','+faststart',file],{windowsHide:true,stdio:['pipe','ignore','inherit']});const done=once(proc,'close');proc.stdin.on('error',()=>{});
 try{for(let i=0;i<curr.meta.frames;i++){const t=i*curr.meta.step,img=await curr.page.evaluate(snap,[t,'full',true]);if(!proc.stdin.write(await compose(curr.page,[img],(i+1)+' / '+curr.meta.frames+'　'+t.toFixed(2)+' s',true)))await once(proc.stdin,'drain');}}finally{proc.stdin.end();if((await done)[0])throw Error('ffmpeg failed');}
 }else throw Error('Expected full or stills');
 if(curr.errors.length||prev?.errors.length)throw Error('Browser errors');const files=mode==='full'?['feitian.mp4']:viewpoints.map(x=>x[3]+'.jpg');
 const result={mode,current:curr.meta,previous:prev?.meta,views:mode==='stills'?viewpoints:null,renderedFrames:mode==='full'?curr.meta.frames:viewpoints.length,assets:Object.fromEntries(files.map(n=>[n,hash(p.join(dest,n))]))};
 fs.writeFileSync(p.join(dest,mode+'-capture.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(curr.meta));}finally{await b.close();}}
main().catch(e=>{console.error(e);process.exitCode=1});
