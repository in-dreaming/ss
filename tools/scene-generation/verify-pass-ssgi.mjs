import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

// Run after the sky-only / morning / reversed-sun registration and shadow checks.
const output=path.resolve(process.argv[2] ?? fileURLToPath(new URL('../../reports/meadow-dance/relight/ssgi/',import.meta.url)));
const url=new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
url.searchParams.set('qa','1');
url.searchParams.set('frame','422');
url.searchParams.set('light','morning');
await mkdir(output,{recursive:true});
const browser=await chromium.launch({channel:process.env.CHROME_PATH?undefined:'chrome',
  executablePath:process.env.CHROME_PATH,args:['--enable-webgl','--ignore-gpu-blocklist']});
const report={thresholdRGB8:2,checks:[],errors:[],frames:[]};
const round=x=>Number(x.toFixed(4));
function check(name,ok){report.checks.push({name,passed:Boolean(ok)}); console.log((ok?'PASS ':'FAIL ')+name);}
try {
  const page=await browser.newPage({viewport:{width:1480,height:960},deviceScaleFactor:1});
  page.on('pageerror',e=>report.errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error') report.errors.push(m.text());});
  await page.goto(url.href);
  await page.waitForFunction(()=>window.meadowDance?.gi && window.meadowDance?.dancer,null,{timeout:150000});
  await page.evaluate(()=>{
    const q=window.meadowDance;
    document.querySelector('#tod-morning').click();
    q.play(false);
    const wind=document.querySelector('#pause');
    if(wind.getAttribute('aria-pressed')!=='true')wind.click();
    q.renderer.setDrawingBufferSize(1280,720,1);
  });
  report.url=url.href;
  report.browser=browser.version();
  report.skirtMetalness=await page.evaluate(()=>{
    const material=window.meadowDance.dancer.skirt.material,texture=material.metalnessMap;
    if(!texture) return {factor:material.metalness};
    const image=texture.image,c=document.createElement('canvas');
    c.width=image.width;c.height=image.height;
    const ctx=c.getContext('2d',{willReadFrequently:true});
    ctx.drawImage(image,0,0);
    const pixels=ctx.getImageData(0,0,c.width,c.height).data,histogram=new Uint32Array(256);
    let sum=0;
    for(let i=2;i<pixels.length;i+=4){histogram[pixels[i]]++;sum+=pixels[i];}
    return {factor:material.metalness,size:[c.width,c.height],uvChannel:texture.channel,
      zeroBlueTexels:histogram[0],maximumBlueTexels:histogram[255],averageBlue:sum/(c.width*c.height),
      definition:'glTF mesh diffuse reflectance uses baseColor × (1 - metallicFactor × ORM.blue), sampled after the metallic texture\'s UV transform. Counts describe the full texture atlas.'};
  });
  const proximity=await page.evaluate(async()=>{
    const {surface,dancer,THREE:T}=window.meadowDance;
    const {outline,referenceSize:[w,h]}=await (await fetch('/scenes/meadow_dance/perception/cairn-region.json')).json();
    const ctx=document.createElement('canvas').getContext('2d'),poly=new Path2D();
    for(const [i,[x,y]] of outline.entries()) if(i)poly.lineTo(x,y);else poly.moveTo(x,y);
    poly.closePath();
    const stone=[];
    for(let y=0;y<h;y+=9)for(let x=0;x<w;x+=9){
      if(!ctx.isPointInPath(poly,x,y))continue;
      const p=surface.pointAt(x/w,y/h);
      if(p)stone.push(p);
    }
    const skirt=dancer.skirt,positions=skirt.geometry.attributes.position;
    const stride=Math.max(1,Math.floor(positions.count/150)),p=new T.Vector3(),distances=[];
    for(let f=0;f<dancer.frameCount;++f){
      dancer.apply(f*dancer.frameTime);
      let nearest=Infinity;
      for(let i=0;i<positions.count;i+=stride){
        p.fromBufferAttribute(positions,i).applyMatrix4(skirt.matrixWorld);
        for(const q of stone)nearest=Math.min(nearest,p.distanceToSquared(q));
      }
      distances.push(Math.sqrt(nearest));
    }
    return {stoneSamples:stone.length,skirtSamples:Math.ceil(positions.count/stride),distances};
  });
  const nearestFrame=proximity.distances.indexOf(Math.min(...proximity.distances))+1;
  report.proximity={definition:'Minimum distance between uniformly strided posed skirt vertices and a 9-pixel grid of valid reconstructed stone samples; an estimate, not an exact mesh distance.',
    checkedFrames:proximity.distances.length,stoneSamples:proximity.stoneSamples,skirtSamples:proximity.skirtSamples,nearestFrame,
    minSampleDistanceMetres:round(proximity.distances[nearestFrame-1])};
  for(const frame of new Set([422,648,nearestFrame])){
    const data=await page.evaluate(async frame=>{
      const q=window.meadowDance,{THREE:T,scene,camera,renderer,gi,dancer}=q;
      const checked=document.querySelector('#ssgi');
      function setGI(value){
        if(checked.checked!==value) checked.click();
        if(gi.enabled!==value) throw Error('SSGI checkbox did not control the running pass');
      }
      setGI(false);
      q.renderAt((frame-1)*dancer.frameTime);
      const size=renderer.getDrawingBufferSize(new T.Vector2());
      const w=size.x,h=size.y;
      const cropToCamera=await (await fetch('/scenes/meadow_dance/perception/cairn-region.json')).json();

      // Depth-test the deformed skirt and the same terrain triangles against
      // the actual scene at this pose and wind time, then trim the stone by
      // its independently annotated silhouette. This mask does not enter TOD.
      const maskTarget=new T.WebGLRenderTarget(w,h,{type:T.UnsignedByteType});
      renderer.setRenderTarget(maskTarget);
      renderer.render(scene,camera);
      const oldClear=renderer.getClearColor(new T.Color()),alpha=renderer.getClearAlpha(),auto=renderer.autoClear;
      renderer.setClearColor(0,1);renderer.clear(true,false,false);renderer.autoClear=false;
      const idScene=new T.Scene();
      function add(source,colour){
        const mat=new T.MeshBasicMaterial({color:colour,side:source.material.side,depthWrite:false,
          toneMapped:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1});
        const proxy=source.clone(false);
        proxy.material=mat;proxy.matrixAutoUpdate=false;proxy.matrix.copy(source.matrixWorld);idScene.add(proxy);
      }
      const surfaceMesh=[];
      scene.traverseVisible(o=>{if(o.isMesh && o.geometry===q.surface.geometry)surfaceMesh.push(o);});
      add(surfaceMesh.find(o=>o.material.depthWrite && o.material.colorWrite) ?? surfaceMesh[0],0x00ff00);
      add(dancer.skirt,0xff0000);
      renderer.render(idScene,camera);
      const ids=new Uint8Array(4*w*h);
      renderer.readRenderTargetPixels(maskTarget,0,0,w,h,ids);
      renderer.autoClear=auto;renderer.setRenderTarget(null);renderer.setClearColor(oldClear,alpha);
      idScene.traverse(o=>{if(o.isMesh)o.material.dispose();});
      maskTarget.dispose();
      const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
      const ctx=canvas.getContext('2d',{willReadFrequently:true});
      const path=new Path2D();
      const [rw,rh]=cropToCamera.referenceSize;
      for(const [i,[x,y]] of cropToCamera.outline.entries()){
        if(i) path.lineTo(x/rw*w,y/rh*h);else path.moveTo(x/rw*w,y/rh*h);
      }
      path.closePath();ctx.fillStyle='#fff';ctx.fill(path);
      ctx.strokeStyle='#000';ctx.lineWidth=3;ctx.stroke(path);
      const outline=ctx.getImageData(0,0,w,h).data;
      const regions=new ImageData(w,h), emitter=new Uint8Array(w*h);
      // Direct surface-to-surface cross-transport is isolated by rendering
      // the same rays again with source radiance restricted to a single ROI.
      const skirtMask=new Uint8Array(w*h),stoneMask=new Uint8Array(w*h);
      for(let y=0;y<h;++y)for(let x=0;x<w;++x){
        const p=y*w+x,k=(h-1-y)*w+x;
        const skirt=ids[4*k]>200, ground=ids[4*k+1]>200;
        const stone=ground && outline[4*p]>245;
        skirtMask[k]=skirt?255:0;stoneMask[k]=stone?255:0;
        regions.data[4*p]=skirt?255:0;regions.data[4*p+1]=stone?255:0;
        regions.data[4*p+3]=255;
      }
      ctx.putImageData(regions,0,0);
      const png=canvas=>canvas.toDataURL('image/png').split(',')[1];
      const regionPNG=png(canvas);
      const capture=(mask=null)=>{gi.render(scene,camera,mask);return png(renderer.domElement);};
      const off=capture();
      setGI(true);const on=capture();
      const repeat=capture();
      function restricted(values){
        const tex=new T.DataTexture(values,w,h,T.RedFormat,T.UnsignedByteType);
        tex.needsUpdate=true;
        try{return capture(tex);}finally{tex.dispose();}
      }
      const noDonors=restricted(emitter),stoneDonor=restricted(stoneMask),skirtDonor=restricted(skirtMask);
      setGI(false);const offAgain=capture();
      let gpuMs;
      if(frame===422){
        const gl=renderer.getContext(), ext=gl.getExtension('EXT_disjoint_timer_query_webgl2');
        if(ext){
          async function measure(value){
            setGI(value);
            const query=gl.createQuery();
            gl.beginQuery(ext.TIME_ELAPSED_EXT,query);
            for(let i=0;i<5;++i)gi.render(scene,camera);
            gl.endQuery(ext.TIME_ELAPSED_EXT);gl.flush();
            let completed=false;
            for(let i=0;i<100;++i){
              await new Promise(resolve=>setTimeout(resolve,20));
              if(gl.getQueryParameter(query,gl.QUERY_RESULT_AVAILABLE)){completed=true;break;}
            }
            const ms=completed && !gl.getParameter(ext.GPU_DISJOINT_EXT)?gl.getQueryParameter(query,gl.QUERY_RESULT)/5e6:null;
            gl.deleteQuery(query);return ms;
          }
          gpuMs={off:await measure(false),on:await measure(true),definition:'GPU timer, five consecutive static full-scene renders at 1280x720; excludes browser presentation'};
          setGI(false);
        }
      }
      return {w,h,t:q.time,off,on,offAgain,repeat,noDonors,stoneDonor,skirtDonor,regionPNG,gpuMs,samples:gi.samples};
    },frame);
    const {w,h}=data;
    const packed={};
    for(const name of ['off','on','offAgain','repeat','noDonors','stoneDonor','skirtDonor','regionPNG'])
      packed[name]=Buffer.from(data[name],'base64');
    const raw={};
    for(const [name,img] of Object.entries(packed))
      raw[name]=await sharp(img).removeAlpha().raw().toBuffer();
    const summary={frame,t:data.t,width:w,height:h,minSampleDistanceMetres:round(proximity.distances[frame-1]),
      msaaSamples:data.samples,gpuMs:data.gpuMs,regions:{}};
    let zeroDonorsMax=0,offRepeatMax=0,onRepeatMax=0,positive=0,negative=0,skyMax=0;
    const regionNames=['skirt','stone'];
    const samples=Object.fromEntries(regionNames.map(k=>[k,{N:0,changed:0,delta:[0,0,0],
      crossDelta:[0,0,0],crossChanged:0,peak:0,absolute:[],bounds:[w,h,-1,-1]}]));
    const heat=Buffer.alloc(3*w*h);
    for(let i=0;i<w*h;++i){
      const offset=3*i,x=i%w,y=Math.floor(i/w);
      const reg=raw.regionPNG[offset]>200?'skirt':raw.regionPNG[offset+1]>200?'stone':null;
      const row=reg?samples[reg]:null;
      let largest=0,smallest=0,cross=0;
      for(let ch=0;ch<3;++ch){
        const j=offset+ch, base=raw.off[j], d=raw.on[j]-base;
        zeroDonorsMax=Math.max(zeroDonorsMax,Math.abs(raw.noDonors[j]-base));
        offRepeatMax=Math.max(offRepeatMax,Math.abs(raw.offAgain[j]-base));
        onRepeatMax=Math.max(onRepeatMax,Math.abs(raw.repeat[j]-raw.on[j]));
        largest=Math.max(largest,d);smallest=Math.min(smallest,d);
        if(y<h*.25) skyMax=Math.max(skyMax,Math.abs(d));
        heat[j]=Math.min(255,Math.max(0,12*d));
        if(row){
          row.delta[ch]+=d;
          const v=(reg==='skirt'?raw.stoneDonor[j]:raw.skirtDonor[j])-base;
          row.crossDelta[ch]+=v;cross=Math.max(cross,v);
        }
      }
      if(largest>=2)positive++;
      if(smallest<=-2)negative++;
      if(row){
        row.N++;row.absolute.push(largest);row.changed+=largest>=2;row.crossChanged+=cross>=2;
        row.peak=Math.max(row.peak,largest);
        row.bounds=[Math.min(x,row.bounds[0]),Math.min(y,row.bounds[1]),Math.max(x,row.bounds[2]),Math.max(y,row.bounds[3])];
      }
    }
    for(const [name,s] of Object.entries(samples)){
      const denominator=Math.max(1,s.N);s.absolute.sort((a,b)=>a-b);
      summary.regions[name]={pixels:s.N,changedPixels:s.changed,changedFraction:round(s.changed/denominator),
        meanDeltaRGB8:s.delta.map(v=>round(v/denominator)),p95PeakChannelDelta:s.absolute[Math.floor(.95*s.N)],maxPeakChannelDelta:s.peak,
        otherRegionAsOnlyDonor:{changedPixels:s.crossChanged,meanDeltaRGB8:s.crossDelta.map(v=>round(v/denominator))},bounds:s.bounds};
      check(name+' has localized indirect diffuse light in frame '+frame,s.N>400 && s.changed>=10);
    }
    Object.assign(summary,{zeroDonorsMax,offRepeatMax,onRepeatMax,skyMax,brightenedPixels:positive,darkenedPixels:negative});
    check('Blocking every emitter reproduces GI-off at frame '+frame,zeroDonorsMax<=1);
    check('Paused A/B is deterministic at frame '+frame,offRepeatMax<=1 && onRepeatMax<=1);
    check('Distant sky/mountains receive no screen-space bounce at frame '+frame,skyMax===0);
    check('One-bounce diffuse transport only adds radiance at frame '+frame,negative===0);
    report.frames.push(summary);
    console.log('Frame',frame,JSON.stringify(summary));
    const heatImage=await sharp(heat,{raw:{width:w,height:h,channels:3}}).png().toBuffer();
    const composite=[];
    const cellWidth=420,cellHeight=300;
    for(const [j,k] of regionNames.entries()){
      const [x0,y0,x1,y1]=samples[k].bounds;
      const width=Math.min(w,x1-x0+37),height=Math.min(h,y1-y0+37);
      const crop={left:Math.max(0,Math.min(w-width,x0-18)),top:Math.max(0,Math.min(h-height,y0-18)),width,height};
      for(const [col,input] of [packed.off,packed.on,heatImage].entries()){
        const buf=await sharp(input).extract(crop).resize(cellWidth,cellHeight,{fit:'contain',background:'#202a25'}).png().toBuffer();
        composite.push({input:buf,left:col*cellWidth,top:50+j*cellHeight});
      }
    }
    const title=Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="50"><rect width="1260" height="50" fill="#202a25"/><g fill="white" font-family="Microsoft YaHei, sans-serif" font-size="19"><text x="14" y="32">SSGI 关闭</text><text x="434" y="32">SSGI 开启</text><text x="854" y="32">增量 ×12（显示色值）</text></g></svg>`);
    composite.push({input:title,left:0,top:0});
    await sharp({create:{width:3*cellWidth,height:50+2*cellHeight,channels:3,background:'#202a25'}})
      .composite(composite).png().toFile(path.join(output,'skirt-and-stone-'+frame+'.png'));
    await Promise.all(['off','on'].map(k=>sharp(packed[k]).png().toFile(path.join(output,'frame-'+frame+'-'+k+'.png'))));
  }
  check('No browser errors',report.errors.length===0);
  assert.ok(report.checks.every(c=>c.passed),'SSGI checks failed; inspect local measurements.');
} finally {
  await browser.close();
  await writeFile(path.join(output,'verification.json'),JSON.stringify(report,null,2)+'\n');
}
