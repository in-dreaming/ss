import assert from 'node:assert/strict';
import { mkdir, writeFile, readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../', import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root, 'reports/meadow-dance/relight/tod'));
const { outline } = JSON.parse(await readFile(path.join(root, 'scenes/meadow_dance/perception/cairn-region.json'), 'utf8'));
const url = new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
url.search = 'qa=1&frame=422&light=morning';
const browser = await chromium.launch({channel:'chrome',args:['--enable-webgl','--ignore-gpu-blocklist']});
await mkdir(output,{recursive:true});
const errors=[], modes=['skyOnly','morning','reverse'];
const info={url:url.href, frame:422, referenceSize:[1440,810], modes:{}, checks:[], errors};
function check(name,passed) {
  info.checks.push({name,passed:!!passed});
  console.log((passed?'PASS ':'FAIL ')+name);
}
try {
  const page=await browser.newPage({viewport:{width:1640,height:1080},deviceScaleFactor:1});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text());});
  if(process.env.PASS_ALBEDO_CANDIDATE){
    assert.ok(process.argv[2],'Use a separate output folder for a candidate');
    await page.route('**/mani-pass-albedo.jpg',r=>r.fulfill({path:process.env.PASS_ALBEDO_CANDIDATE,contentType:'image/jpeg'}));
    info.candidate=process.env.PASS_ALBEDO_CANDIDATE;
  }
  await page.goto(url.href);
  await page.waitForFunction(()=>window.meadowDance?.dancer && window.meadowDance.gi,null,{timeout:100000});
  await page.evaluate(() => {
    const q=window.meadowDance;
    if(q.gi.enabled)throw Error('TOD inspection requires SSGI off');
    q.play(false); const wind=document.querySelector('#pause');
    if(wind.getAttribute('aria-pressed')!=='true')wind.click();
    q.renderer.setDrawingBufferSize(1440,810,1);
  });
  // Keep the terrain visible and lit. For this diagnostic alone omit the
  // labelled cairn triangles from the light's depth pass and compare the two images.
  await page.evaluate(outline=>{
    const q=window.meadowDance,T=q.THREE,mesh=q.lighting.receiver;
    const poly=new Path2D(),ctx=document.createElement('canvas').getContext('2d');
    outline.forEach(([x,y],i)=>i?poly.lineTo(x,y):poly.moveTo(x,y));poly.closePath();
    const geo=mesh.geometry, uv=geo.attributes.uv, indices=geo.index.array, rest=[];
    for(let i=0;i<indices.length;i+=3) {
      const a=indices[i],b=indices[i+1],c=indices[i+2];
      const x=(uv.getX(a)+uv.getX(b)+uv.getX(c))*480;
      const y=(1-(uv.getY(a)+uv.getY(b)+uv.getY(c))/3)*810;
      if(x<955 || x>1225 || y<535 || y>769 || !ctx.isPointInPath(poly,x,y))rest.push(a,b,c);
    }
    const g=new T.BufferGeometry();g.setAttribute('position',geo.attributes.position);g.setIndex(rest);
    const mat=new T.MeshBasicMaterial({side:T.DoubleSide,colorWrite:false,depthWrite:false});
    mat.shadowSide=T.DoubleSide;
    const casters=new T.Mesh(g,mat);casters.castShadow=true;casters.visible=false;q.scene.add(casters);
    window.cairnCaster=on=>{mesh.castShadow=on;casters.visible=!on;};
  },outline);
  const capture = async (name,layers,shadows,cairnCasts=true) => {
    const data=await page.evaluate(([layers,shadows,cairnCasts])=>{
      const q=window.meadowDance;
      q.dancer.group.visible=q.flora.group.visible=layers;
      q.lighting.setVisible(shadows);
      window.cairnCaster(cairnCasts);
      q.renderAt(421*q.dancer.frameTime);
      return q.renderer.domElement.toDataURL('image/png').split(',')[1];
    },[layers,shadows,cairnCasts]);
    const buf=Buffer.from(data,'base64');
    await writeFile(path.join(output,name+'.png'),buf);
    return buf;
  };
  const strips=[];
  for(const mode of modes){
    await page.locator('#tod-'+mode).click();
    const state=await page.evaluate(()=>window.meadowDance.lighting.state);
    const full=await capture(mode,true,true);
    const ground=await capture(mode+'-terrain',false,true);
    // Reversing the sun puts the lettering in deep shade and can reverse local
    // edge polarity. Divide the actual HDR image by a second HDR render of
    // unit reflectance under the same visibility, camera and illumination.
    const recovered=await page.evaluate(()=>{
      const q=window.meadowDance,{renderer,scene,camera,THREE:T}=q;
      const w=1440,h=810,rt=new T.WebGLRenderTarget(w,h,{type:T.HalfFloatType});
      const u=q.lighting.receiver.material.uniforms.passAlbedo,original=u.value,prior=renderer.getRenderTarget();
      const white=new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);white.needsUpdate=true;
      const radiance=new Uint16Array(w*h*4),irradiance=new Uint16Array(w*h*4);
      function capture(target){
        renderer.setRenderTarget(rt);renderer.render(scene,camera);
        renderer.readRenderTargetPixels(rt,0,0,w,h,target);
      }
      try {
        capture(radiance);u.value=white;capture(irradiance);
        const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
        const ctx=canvas.getContext('2d'),frame=ctx.createImageData(w,h);
        const floats=new Float32Array(65536);
        for(let i=0;i<65536;i++)floats[i]=T.DataUtils.fromHalfFloat(i);
        for(let y=0;y<h;y++)for(let x=0;x<w;x++){
          const i=4*((h-1-y)*w+x),o=4*(y*w+x);
          for(let c=0;c<3;c++){
            const light=floats[irradiance[i+c]], value=light>1e-5?floats[radiance[i+c]]/light:0;
            frame.data[o+c]=255*(value<=.0031308?12.92*value:1.055*Math.pow(value,1/2.4)-.055);
          }
          frame.data[o+3]=255;
        }
        ctx.putImageData(frame,0,0);return canvas.toDataURL('image/png').split(',')[1];
      } finally {u.value=original;renderer.setRenderTarget(prior);rt.dispose();white.dispose();}
    });
    await writeFile(path.join(output,mode+'-recovered-material.png'),Buffer.from(recovered,'base64'));
    const bare=await capture(mode+'-without-cairn-cast',false,true,false);
    const [on,off]=await Promise.all([ground,bare].map(b=>sharp(b).removeAlpha().raw().toBuffer()));
    // Test flat ground on each side of the surveyed cairn base. Use world
    // distances to avoid collecting pixels on upright stones and distant slopes.
    const areas=await page.evaluate(({outline})=>{
      const q=window.meadowDance,T=q.THREE;
      const src=q.calibration.model.shadowLandmarks,[w,h]=src.referenceSize;
      const at=([x,y])=>q.calibration.groundAt(x/w,y/h);
      const base=at(src.foot),dir=at(src.shadowTip).sub(base).normalize();
      const ctx=document.createElement('canvas').getContext('2d');
      const shape=new Path2D();
      outline.forEach(([u,v],i)=>i?shape.lineTo(u,v):shape.moveTo(u,v));shape.closePath();
      const points={originalSide:[],oppositeSide:[]},p=new T.Vector3();
      for(let y=630;y<h;y+=2)for(let x=720;x<w;x+=2){
        if(ctx.isPointInPath(shape,x,y))continue;
        const u=(x+.5)/w,v=(y+.5)/h;
        if(q.surface.groundConfidence(u,v)<.4 || !q.surface.pointAt(u,v,p))continue;
        p.sub(base);
        const along=p.x*dir.x+p.z*dir.z, across=Math.abs(p.x*dir.z-p.z*dir.x);
        if(Math.abs(along)<.52 || Math.abs(along)>1.81 || across>.36)continue;
        points[along>0?'originalSide':'oppositeSide'].push(y*w+x);
      }
      return points;
    },{outline});
    const zones={};
    for(const [side,pixels] of Object.entries(areas)){
      let darkened=0,sum=0,max=0;
      for(const p of pixels){
        const i=p*3;
        const drop=.2126*(off[i]-on[i])+.7152*(off[i+1]-on[i+1])+.0722*(off[i+2]-on[i+2]);
        if(drop>3)darkened++;sum+=drop;max=Math.max(drop,max);
      }
      zones[side]={samples:pixels.length,darkened,frac:darkened/pixels.length,meanLumaDrop:sum/pixels.length,maxLumaDrop:max};
    }
    info.modes[mode]={state,zones};
    const crop=await sharp(ground).extract({left:805,top:507,width:635,height:303}).resize(564,269).png().toBuffer();
    const fullThumb=await sharp(full).resize(564,317).png().toBuffer();
    strips.push({crop,fullThumb});
  }
  const {skyOnly:s,morning:m,reverse:r}=info.modes;
  check('Sky alone has no cast solar shadow on either side',s.zones.originalSide.maxLumaDrop<=1 && s.zones.oppositeSide.maxLumaDrop<=1);
  check('Morning casts on the photographed side',m.zones.originalSide.frac>.15 && m.zones.originalSide.meanLumaDrop>m.zones.oppositeSide.meanLumaDrop+2);
  check('Opposite sun casts on the other side',r.zones.oppositeSide.frac>.15 && r.zones.oppositeSide.meanLumaDrop>r.zones.originalSide.meanLumaDrop+2);
  check('The old shadow location clears when the sun reverses',r.zones.originalSide.meanLumaDrop < .4*m.zones.originalSide.meanLumaDrop);
  await page.evaluate(()=>window.cairnCaster(true));
  await page.locator('#compare').click();
  const original=await page.evaluate(()=>{const q=window.meadowDance;q.render();return q.renderer.domElement.toDataURL('image/png').split(',')[1];});
  await writeFile(path.join(output,'original.png'),Buffer.from(original,'base64'));
  await page.locator('#compare').click();
  await page.locator('#tod-hour').fill('12.5');
  const hour=await page.evaluate(()=>window.meadowDance.lighting.state.hour);
  check('Continuous TOD time updates from the control',Math.abs(hour-12.5)<.051);
  const chars=['只开天光','原晨光','太阳换边'];
  const legend=Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="1692" height="40"><rect width="100%" height="100%" fill="#202820"/>'+chars.map((label,i)=>'<text x="'+(16+564*i)+'" y="28" font-family="Microsoft YaHei, sans-serif" font-size="20" fill="white">'+label+'</text>').join('')+'</svg>');
  await sharp({create:{width:1692,height:626,channels:3,background:'#141a14'}}).composite([{input:legend,left:0,top:0},...strips.flatMap(({crop,fullThumb},i)=>[{input:fullThumb,left:i*564,top:40},{input:crop,left:i*564,top:357}])]).jpeg({quality:95,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'three-lights.jpg'));
  check('No browser resource or shader errors',errors.length===0);
} catch(e){errors.push(e.stack??String(e));console.error(e);}
finally{await browser.close();await writeFile(path.join(output,'verification.json'),JSON.stringify(info,null,2)+'\n');}
assert.ok(!errors.length&&info.checks.length&&info.checks.every(c=>c.passed),'Review light checks in '+output);
