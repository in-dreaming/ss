/* Real WebGL costume QA. Run node tools/fullsheet.cjs with the ss preview server on
   port 5237 (or BASE_URL supplied). The default full-body camera follows the pelvis. */
const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../../../../../..'),{chromium}=require(path.join(root,'node_modules/playwright-core'));
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});try{
 const p=await b.newPage({viewport:{width:1260,height:900},deviceScaleFactor:1});const base=process.env.BASE_URL||'http://127.0.0.1:5237';await p.goto(base+'/assets/character/dance/feitian-demo/free-fit/index.html?qa=1&gather=1&t=0');
 await p.waitForFunction(()=>window.feitian||window.feitianError,{},{timeout:60000});
 const result=await p.evaluate(async()=>{
  if(window.feitianError)throw Error(window.feitianError);const f=window.feitian,src=f.renderer.domElement;f.mode('nedo');f.play(false);if(f.modeName!=='nedo')throw Error('Expected NeDO');
  const meta=await fetch('./physics/cache.json').then(r=>r.json());const poses=Array.from({length:Math.floor(f.motion.duration)+1},(_,t)=>({t}));poses.push({t:f.motion.duration});poses.push({t:11.60,tag:'正面'}, {t:11.60,tag:'背面'}, {t:11.97,tag:'正面'}, {t:11.97,tag:'背面'});
  const W=320,H=Math.round(W*src.height/src.width),B=28,G=3,COLS=6,ROWS=Math.ceil(poses.length/COLS);
  const sheet=document.createElement('canvas');sheet.width=COLS*W+(COLS-1)*G;sheet.height=92+ROWS*(H+B+G)+36;const ctx=sheet.getContext('2d');
  ctx.fillStyle='#18322f';ctx.fillRect(0,0,sheet.width,sheet.height);ctx.fillStyle='#f6edda';ctx.font='bold 31px "Microsoft YaHei", sans-serif';ctx.fillText('《飞天》  /  全段试装',22,43);ctx.font='16px "Microsoft YaHei", sans-serif';ctx.fillStyle='#d1e1d8';ctx.fillText('Aera   ·   30 fps   ·   逐秒全身实拍，含末帧   ·   最后四格为转身正反面',24,73);
  const meshes=f.garment.group.children;const stats=[];let ratio=0;
  const sk=[];f.actor.traverse(o=>{if(o.isSkinnedMesh)sk.push(o);});const temp=new f.T.Vector3();
  for(const [i,o] of poses.entries()){f.seek(o.t);if(i===poses.length-4)f.setShot('full',true);if(o.tag==='背面')document.querySelector('#reverse').click();if(o.tag==='正面'&&i===poses.length-2)document.querySelector('#reverse').click();if(o.tag==='正面')f.setShot('full',true);f.render();
   if((Math.abs(f.time-o.t)>1e-6)||meshes.some(m=>!m.visible))throw Error('Hidden clothing or bad sample '+o.t);
   const x=(i%COLS)*(W+G),y=92+Math.floor(i/COLS)*(H+B+G);ctx.drawImage(src,x,y,W,H);ctx.fillStyle=o.tag?'#394f4b':'#f0eee7';ctx.fillRect(x,y+H,W,B);ctx.fillStyle=o.tag?'#ffedcb':'#283f38';ctx.font='bold 14px "Microsoft YaHei", sans-serif';const frame=Math.round(o.t/f.step)+1;
   ctx.fillText((o.tag?o.tag+'  ':'')+o.t.toFixed(o.tag||frame===f.frames?2:0)+' s',x+10,y+H+19);ctx.textAlign='right';ctx.font='13px "Microsoft YaHei", sans-serif';ctx.fillText(frame+' / '+f.frames,x+W-10,y+H+19);ctx.textAlign='left';
   // Check the projected costume and actual deformed skin, including all extremities.
   if(!o.tag){let minX=1,minY=1,maxX=-1,maxY=-1;
    const add=v=>{v.project(f.camera);minX=Math.min(minX,v.x);minY=Math.min(minY,v.y);maxX=Math.max(maxX,v.x);maxY=Math.max(maxY,v.y);};
    for(const m of meshes)for(let j=0;j<m.geometry.attributes.position.count;j++){temp.fromBufferAttribute(m.geometry.attributes.position,j).applyMatrix4(m.matrixWorld);add(temp);}
    for(const m of sk)for(let j=0;j<m.geometry.attributes.position.count;j++){m.getVertexPosition(j,temp).applyMatrix4(m.matrixWorld);add(temp);}
    stats.push({time:o.t,minX,minY,maxX,maxY});ratio=Math.max(ratio,maxX-minX,maxY-minY);
   }
  }
  ctx.fillStyle='#d1e1d8';ctx.font='14px "Microsoft YaHei", sans-serif';ctx.fillText('ss / WebGL    ·    NeDO V3    ·    缓存 '+meta.sha256.slice(0,16)+'    ·    样衣据 nick2046《Feitian》改制，CC BY 4.0',18,sheet.height-13);
  return {jpg:sheet.toDataURL('image/jpeg',.91).split(',')[1],stats,count:poses.length,sha:meta.sha256,src:[src.width,src.height]};
 });
 const out=path.resolve(__dirname,'../evidence/contact-sheet.jpg');fs.writeFileSync(out,Buffer.from(result.jpg,'base64'));const rows=result.stats.map(v=>[v.time,100*Math.min(1+v.minX,1+v.minY,1-v.maxX,1-v.maxY)/2]);console.log(JSON.stringify({output:out,cells:result.count,cache:result.sha,nativeCanvas:result.src,framingWorst:rows.sort((a,b)=>a[1]-b[1])[0],clipped:rows.filter(v=>v[1]<0)},null,2));
 }finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1});
