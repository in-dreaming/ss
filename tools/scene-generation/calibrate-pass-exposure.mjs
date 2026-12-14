/**
 * Run with the ss preview server active:
 *   node tools/scene-generation/calibrate-pass-exposure.mjs
 *
 * Fits one sky and one sun exposure scale. Morning, skylight-only and the
 * reversed sun all use the same two scales. The observed JPEG and the model's
 * diffuse reflectance estimate set a relative scale, not absolute luminance.
 */
import {readFile,writeFile,rename} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {chromium} from 'playwright-core';

const url = new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
const browser = await chromium.launch({channel:process.env.CHROME_PATH?undefined:'chrome',executablePath:process.env.CHROME_PATH,args:['--enable-webgl','--ignore-gpu-blocklist']});
try {
  const page = await browser.newPage();
  await page.route(url.href,r=>r.fulfill({contentType:'text/html',body:'<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js"}}</script>'}));
  await page.goto(url.href);
  const record = await page.evaluate(async()=>{
    const T=await import('three');
    const {createPassTOD}=await import('./tod.mjs');
    const {buildPassSurface}=await import('./surface.mjs');
    const {loadPassCalibration}=await import('./camera.mjs');
    const load=async src=>{const i=new Image();i.src=src;await i.decode();return i;};
    const [photo,base]=await Promise.all([load('./backgrounds/mani-pass-valley.jpg'),load('./backgrounds/mani-pass-albedo.jpg')]);
    const calibration=await loadPassCalibration(photo), {model,camera}=calibration;
    const surface=buildPassSurface(calibration,calibration.depthZ,model.depth.width,model.depth.height);
    const {referenceSize:[w,h],foot,shadowTip}=model.shadowLandmarks;
    const renderer=new T.WebGLRenderer({antialias:false});
    renderer.setDrawingBufferSize(w,h,1);
    const scene=new T.Scene(), originalTexture=new T.Texture(photo);originalTexture.colorSpace=T.SRGBColorSpace;originalTexture.needsUpdate=true;
    // The measured response to constant diffuse grey is independent of material.
    const grey=new T.DataTexture(new Uint8Array([64,64,64,255]),1,1);
    grey.needsUpdate=true;
    const rig=await createPassTOD({renderer,scene,calibration,surface,anchor:calibration.groundAt(.475,.85),
      albedoTexture:grey,originalTexture,exposure:{skyGain:1,sunGain:1}});
    const target=new T.WebGLRenderTarget(w,h,{type:T.HalfFloatType});
    function irradiance(mode,shadow) {
      rig.setMode(mode);rig.setVisible(shadow);renderer.setRenderTarget(target);renderer.render(scene,camera);
      const bytes=new Uint16Array(w*h*4);renderer.readRenderTargetPixels(target,0,0,w,h,bytes);
      return bytes;
    }
    const ambient=irradiance('skyOnly',true), sunlit=irradiance('morning',false), cast=irradiance('morning',true);
    const imageData=im=>{
      const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
      const ctx=canvas.getContext('2d',{willReadFrequently:true});
      ctx.imageSmoothingQuality='high';ctx.drawImage(im,0,0,w,h);return ctx.getImageData(0,0,w,h).data;
    };
    const image=imageData(photo),albedo=imageData(base);
    const srgb=Array.from({length:256},(_,v)=>{const u=v/255;return u<=.04045?u/12.92:((u+.055)/1.055)**2.4;});
    const luma=[.2126,.7152,.0722],region={shadow:[],lit:[]};
    const z=new T.Vector3();
    // The original measured cairn axis and shadow tip define a strip. Its
    // interior and flanks are sampled on the same flat gravel/turf shelf.
    // Ray visibility is evaluated independently and used only for the fit.
    for(let x=1208;x<=1408;x+=2) {
      const centre=foot[1]+(x-foot[0])*(shadowTip[1]-foot[1])/(shadowTip[0]-foot[0]);
      for(let dy=-49;dy<=49;dy+=2) {
        const y=Math.round(centre+dy);
        if(y<0||y>=h || (Math.abs(dy)>8&&Math.abs(dy)<30))continue;
        const u=(x+.5)/w,v=(y+.5)/h;
        const p=surface.pointAt(u,v,z);
        if(!p||Math.abs(p.y)>.15||surface.groundConfidence(u,v)<.12)continue;
        const raw=(y*w+x)*4, pix=((h-y-1)*w+x)*4;
        let sky=0,sun=0,fullSun=0,observed=0,reflectance=0;
        for(let c=0;c<3;c++) {
          const rad=arr=>T.DataUtils.fromHalfFloat(arr[pix+c])/(64/255);
          const rho=srgb[albedo[raw+c]], Esky=rad(ambient);
          sky+=luma[c]*Esky*rho;
          sun+=luma[c]*Math.max(0,rad(cast)-Esky)*rho;
          fullSun+=luma[c]*Math.max(0,rad(sunlit)-Esky)*rho;
          observed+=luma[c]*srgb[image[raw+c]];
          reflectance+=luma[c]*rho;
        }
        if(sky<=.002 || fullSun<.005)continue;
        region[Math.abs(dy)<=8?'shadow':'lit'].push({x,y,sky,sun,observed,reflectance,visibility:sun/fullSun,holdout:Math.floor((x-1208)/22)%3===1});
      }
    }
    rig.dispose();surface.dispose();originalTexture.dispose();grey.dispose();target.dispose();renderer.dispose();
    const median=a=>{if(!a.length)throw Error('Empty radiometry sample');const v=[...a].sort((u,w)=>u-w);return v[Math.floor(v.length*.5)];};
    const eligible={shadow:region.shadow.filter(p=>p.visibility<.10),lit:region.lit.filter(p=>p.visibility>.94)};
    const sh=eligible.shadow.filter(p=>!p.holdout),li=eligible.lit.filter(p=>!p.holdout);
    if(sh.length<50 || li.length<50)throw Error('Insufficient geometry-supported training samples');
    let sunGain=1,skyGain=1;
    for(let i=0;i<8;i++) {
      skyGain=median(sh.map(p=>(p.observed-sunGain*p.sun)/p.sky));
      sunGain=median(li.map(p=>(p.observed-skyGain*p.sky)/p.sun));
    }
    if(!(skyGain>0 && sunGain>0 && Number.isFinite(skyGain+sunGain))) throw Error('Failed to fit lighting gains');
    const evaluate=(groups,filter)=>{
      const cols={};
      for(const kind of ['shadow','lit']) {
        const a=groups[kind].filter(filter);
        cols[kind]={n:a.length,observed:median(a.map(p=>p.observed)),baseAlbedo:median(a.map(p=>p.reflectance)),
          initial:median(a.map(p=>p.sun+p.sky)),recovered:median(a.map(p=>sunGain*p.sun+skyGain*p.sky)),
          linearAbsMedianError:median(a.map(p=>Math.abs(sunGain*p.sun+skyGain*p.sky-p.observed)))};
      }
      return {...cols,ratios:Object.fromEntries(['observed','baseAlbedo','initial','recovered'].map(k=>[k,cols.shadow[k]/cols.lit[k]]))};
    };
    return {skyGain,sunGain,referenceSize:[w,h],source:'Same camera and reference solar direction as camera.json. Fit two global scene-linear gains from source JPEG and the final de-lit albedo. Vegetation and dancer omitted during calibration.',
      estimator:'Alternating median of paired albedo-normalized samples. Hold out every third 22-pixel-wide spatial block. Interior ±8 reference pixels and flanks 30–49 pixels from the observed cast centreline, x 1208–1408. Train shadow visibility <0.10, lit >0.94, checked using the reconstructed depth surface shadow map.',
      sourceModel:rig.state.model, geometryCoverage:{insideMatched:eligible.shadow.length,insideTotal:region.shadow.length,flankClear:eligible.lit.length,flankTotal:region.lit.length},
      training:evaluate(eligible,p=>!p.holdout),holdout:evaluate(eligible,p=>p.holdout),wholeStrip:evaluate(region,()=>true)};
  });
  const sceneRoot=new URL('../../scenes/meadow_dance/',import.meta.url);
  const digest=async file=>createHash('sha256').update(await readFile(new URL(file,sceneRoot))).digest('hex');
  record.inputSha256={original:await digest('backgrounds/mani-pass-valley.jpg'),albedo:await digest('backgrounds/mani-pass-albedo.jpg'),
    depth:await digest('calibration/pass-depth.f32'),modelLookup:await digest('calibration/tod-lighting.json')};
  const target=new URL('calibration/tod-exposure.json',sceneRoot),tmp=new URL('calibration/tod-exposure.json.tmp',sceneRoot);
  await writeFile(tmp,JSON.stringify(record,null,2)+'\n');
  await rename(tmp,target);
  console.log(JSON.stringify(record));
} finally { await browser.close(); }
