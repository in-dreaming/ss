// Deterministic render of the actual player, encoded with the locally installed ffmpeg.
const fs=require('node:fs'),path=require('node:path'),{spawn}=require('node:child_process');
const {chromium}=require(path.join(path.resolve(__dirname,'../../../../..'),'node_modules/playwright-core'));
const [file,base='http://127.0.0.1:5237']=process.argv.slice(2);
(async()=>{if(!file)throw Error('Expected MP4 path');const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-timer-throttling']});
 try{const page=await browser.newPage({viewport:{width:1152,height:850}});await page.goto(base+'/assets/character/dance/feitian-demo/index.html?qa');await page.waitForFunction(()=>window.feitian||window.feitianError,null,{timeout:120000});
  if(await page.evaluate(()=>window.feitianError))throw Error(await page.evaluate(()=>window.feitianError));
  await page.locator('#events button').first().click();await page.evaluate(()=>window.feitian.seek(5.70));
  const box=await page.locator('.theater').boundingBox();const clip={x:Math.ceil(box.x),y:Math.ceil(box.y),width:2*Math.floor(box.width/2),height:2*Math.floor(box.height/2)};
  fs.mkdirSync(path.dirname(file),{recursive:true});const child=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate','24','-i','pipe:0','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',file],{windowsHide:true,stdio:['pipe','ignore','inherit']});
  const closed=new Promise((resolve,reject)=>{child.on('error',reject);child.on('close',c=>c===0?resolve():reject(Error('ffmpeg '+c)));});
  try{for(let f=0;f<160;f++){await page.evaluate(t=>{const a=window.feitian;a.seek(t);a.render();},5.7+f/24);const jpg=await page.screenshot({clip,type:'jpeg',quality:92});
   if(!child.stdin.write(jpg))await new Promise(r=>child.stdin.once('drain',r));}
  }finally{child.stdin.end();}await closed;
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
