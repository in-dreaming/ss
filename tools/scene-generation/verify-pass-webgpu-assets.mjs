import assert from 'node:assert/strict';
import { mkdir,writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../',import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root,'reports/meadow-dance/webgpu-weather'));
const origin = process.env.PASS_URL ?? 'http://127.0.0.1:5189';
await mkdir(output,{recursive:true});
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--disable-features=LocalNetworkAccessChecks']});
try {
  const page = await browser.newPage({viewport:{width:1568,height:970},deviceScaleFactor:1});
  const errors = [];
  page.on('pageerror', e=>errors.push(e.message));
  const captureFrames = [339,422,579];
  await page.goto(origin+'/?scene=alpine-pass&qa=1&still=1&frame=422&hour=12');
  await page.waitForFunction(()=>window.alpineWeatherDemo,null,{timeout:60000});
  const diagnostics = await page.evaluate(()=>window.alpineWeatherDemo.diagnostics);
  assert.equal(diagnostics.backend,'WebGPU');
  assert.ok(diagnostics.passes.includes('P02_GBuffer') && diagnostics.passes.includes('P10v_AlpineWeather'));
  const poseAudit = await page.evaluate(async frames=>{
    const {loadPassAssets} = await import('/src/scene/passAssets.ts');
    const {MeshBasicMaterial,Vector3} = await import('/node_modules/three/build/three.module.js');
    // Reuse the production mount's geometry and playback. A light material adapter is
    // sufficient for the CPU vertex scan; the actual image below is the live deferred graph.
    const assets = await loadPassAssets({id:'pose-validation',adaptSurface() {
      const main=new MeshBasicMaterial();return {main,dispose(){main.dispose();}};
    }});
    try {
      const skirt = assets.dancer.skirt, ribbon = assets.dancer.group.getObjectByName('long-ribbon');
      let invalidVertices = 0, duplicateFrames = 0, previousSkirt,previousRibbon;
      const poseBounds = {};
      const interested = /^(?:Hair_MH_|dance-slipper-|split-skirt$|long-ribbon$|Body$)/;
      const v = new Vector3();
      function checksum(mesh){
        const attribute = mesh.geometry.getAttribute('position');
        let s=0;
        for(let k=0;k<attribute.count;k++){
          const x=attribute.getX(k),y=attribute.getY(k),z=attribute.getZ(k);
          if(!Number.isFinite(x+y+z))invalidVertices++;
          s+=x*.41+y*.33+z*.26;
        }
        return s;
      }
      for(let i=0;i<assets.frameCount;i++){
        assets.seek(i*assets.frameTime);
        const a = checksum(skirt), b = checksum(ribbon);
        if(a===previousSkirt || b===previousRibbon)duplicateFrames++;
        previousSkirt=a;previousRibbon=b;
        if(!frames.includes(i+1))continue;
        const box=[1,1,0,0];
        for(const {mesh} of assets.items.filter(p=>interested.test(p.id))){
          for(let k=0;k<mesh.geometry.getAttribute('position').count;k++){
            mesh.getVertexPosition(k,v);
            v.applyMatrix4(mesh.matrixWorld).project(assets.camera);
            const u=.5+.5*v.x,w=.5-.5*v.y;
            box[0]=Math.min(box[0],u);box[1]=Math.min(box[1],w);
            box[2]=Math.max(box[2],u);box[3]=Math.max(box[3],w);
          }
        }
        poseBounds[i+1]=box;
      }
      const shoes=assets.items.filter(p=>p.id.startsWith('dance-slipper-'));
      const hair=assets.items.find(p=>p.id.startsWith('Hair_MH_'));
      return {duration:assets.duration,frameCount:assets.frameCount,invalidVertices,duplicateFrames,
        skirtVertices:skirt.geometry.getAttribute('position').count,ribbonVertices:ribbon.geometry.getAttribute('position').count,
        nearTriangles:assets.nearTriangles,farTriangles:assets.farTriangles,maxReprojectionErrorPx:assets.projectionErrorPx,
        skinnedMeshes:assets.items.filter(p=>p.mesh.isSkinnedMesh).length,vegetationInstances:assets.vegetationInstances,
        shoeColors:shoes.map(s=>({mesh:s.id,sourceLinearVertexColors:s.desc.vertexColors,vertices:s.mesh.geometry.getAttribute('color').count})),
        hairMaskCutoff:hair.desc.alphaTest,poseBounds};
    } finally {assets.dispose();}
  },captureFrames);
  assert.equal(poseAudit.frameCount,745);
  assert.equal(poseAudit.invalidVertices,0);
  assert.equal(poseAudit.duplicateFrames,0);
  assert.ok(poseAudit.maxReprojectionErrorPx<.01 && poseAudit.nearTriangles>0 && poseAudit.farTriangles===80100);
  assert.ok(poseAudit.shoeColors.length===2 && poseAudit.shoeColors.every(s=>s.sourceLinearVertexColors && s.vertices>0));
  assert.ok(poseAudit.hairMaskCutoff>0 && poseAudit.vegetationInstances>0);
  const classic = await browser.newPage({viewport:{width:1568,height:970},deviceScaleFactor:1});
  classic.on('pageerror',e=>errors.push(e.message));
  await classic.goto(origin+'/scenes/meadow_dance/index.html?qa=1&still=1&hour=12');
  await classic.waitForFunction(()=>window.meadowDance,null,{timeout:60000});
  await classic.evaluate(()=>window.meadowDance.play(true));
  await classic.waitForFunction(()=>window.meadowDance.time>.18);
  const elapsed = await classic.evaluate(()=>{
    const s=window.meadowDance.time;window.meadowDance.play(false);return s;
  });
  const crops=[];
  for(const [fi, frame] of captureFrames.entries()){
    const seconds=(frame-1)*poseAudit.duration/(poseAudit.frameCount-1);
    await classic.evaluate(t=>window.meadowDance.renderAt(t),seconds);
    await page.evaluate(t=>window.alpineWeatherDemo.draw({weather:0,snow:false,seconds:0,flash:0,hour:12,danceSeconds:t}),seconds);
    const box=poseAudit.poseBounds[frame];
    for(const [row,selector] of [[0,classic.locator('#flora-canvas')],[1,page.locator('#ap-canvas')]]){
      const img=await selector.screenshot();
      const {width,height}=await sharp(img).metadata();
      const left=Math.max(0, Math.floor((box[0]-.025)*width)),top=Math.max(0,Math.floor((box[1]-.018)*height));
      const right=Math.min(width, Math.ceil((box[2]+.025)*width)),bottom=Math.min(height,Math.ceil((box[3]+.018)*height));
      const crop=await sharp(img).extract({left,top,width:right-left,height:bottom-top})
        .resize(310,340,{fit:'contain',background:'#1a201d'}).png().toBuffer();
      crops.push({input:crop,left:fi*316,top:40+row*350});
    }
  }
  const labels=Buffer.from('<svg width="942" height="36"><g fill="#eee" font-family="Arial" font-size="15">'+
    captureFrames.map((f,i)=>'<text x="'+(i*316+10)+'" y="22">Frame '+f+' | WebGL / WebGPU</text>').join('')+'</g></svg>');
  await sharp({create:{width:942,height:734,channels:3,background:'#1a201d'}})
    .composite([...crops,{input:labels,top:0,left:0}]).jpeg({quality:94}).toFile(path.join(output,'costume-comparison.jpg'));
  assert.deepEqual(errors,[]);
  const report={reproduce:'node tools/scene-generation/verify-pass-webgpu-assets.mjs',
    cameraPixels:[2720,1530],poseAudit,nativeGraph:diagnostics,originalWebGLPlaybackSecondsObserved:elapsed,
    comparison:'costume-comparison.jpg',comparisonScenes:'Top: existing WebGL, bottom: native WebGPU deferred. Same noon sun and fixed camera, identical BVH and NeDO pose at each labeled frame.',errors};
  await writeFile(path.join(output,'assets.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify({frames:poseAudit.frameCount,invalid:poseAudit.invalidVertices,duplicate:poseAudit.duplicateFrames,
    maxReprojectionErrorPx:poseAudit.maxReprojectionErrorPx,originalPlayback:elapsed,comparison:report.comparison}));
} finally {await browser.close();}
