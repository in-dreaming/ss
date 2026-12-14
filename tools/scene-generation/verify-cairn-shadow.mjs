import assert from 'node:assert/strict';
import { mkdir, readdir, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const output = path.resolve(process.argv[2] ?? fileURLToPath(new URL('../../reports/meadow-dance/relight/feitian/cairn/', import.meta.url)));
const url = new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
url.searchParams.set('qa', '1');
const matchedTime = process.env.CAIRN_TIME ? Number(process.env.CAIRN_TIME) : process.env.CAIRN_FRAME ? undefined : 11.267;
let matchedFrame = process.env.CAIRN_FRAME ? Number(process.env.CAIRN_FRAME) : undefined;
const errors = [];
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  channel: process.env.CHROME_PATH ? undefined : 'chrome', executablePath: process.env.CHROME_PATH,
  args: ['--enable-webgl', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1576, height: 1039 }, deviceScaleFactor: 1 });
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(url.href);
  await page.waitForFunction(() => window.meadowDance?.lighting.receiver, null, { timeout: 60000 });
  await page.evaluate(async () => {
    const q = window.meadowDance;
    q.play(false);
    if (document.querySelector('#pause').getAttribute('aria-pressed') !== 'true') document.querySelector('#pause').click();
    const response = await fetch('/scenes/meadow_dance/perception/cairn-region.json');
    if(!response.ok) throw Error('Missing diagnostic silhouette for the cairn');
    const region = await response.json();
    const outline = region.outline.map(([u,v])=>[u/region.referenceSize[0],v/region.referenceSize[1]]);
    const actors=[];
    q.dancer.group.traverse(o=>{ if(o.isMesh) actors.push([o,o.castShadow,o.receiveShadow]); });
    const { renderer, scene, camera } = q;
    const gl = renderer.getContext();
    let width, height, mask, before, after;

    function setSize(w, h) {
      renderer.setDrawingBufferSize(w, h, 1);
      width = w;
      height = h;
      const canvas = document.createElement('canvas');
      canvas.width = w; canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      const shape = new Path2D();
      for (const [i, [u,v]] of outline.entries()) {
        if (!i) shape.moveTo(u*w, v*h);
        else shape.lineTo(u*w, v*h);
      }
      shape.closePath();
      ctx.fillStyle = '#00ff00'; ctx.fill(shape);
      // An AA silhouette covers a fraction of an edge pixel. Give its pixels a
      // separate category instead of treating them as leaked shadow on grass.
      ctx.lineWidth = 3; ctx.strokeStyle = '#ff0000'; ctx.stroke(shape);
      mask = ctx.getImageData(0, 0, w, h).data;
      before = new Uint8Array(w*h*4);
      after = new Uint8Array(before.length);
    }
    function pair(frame, wantImages = false, t = (frame-1) * q.dancer.frameTime) {
      q.renderAt(t);
      const images = [];
      try {
        for (const [enabled, buffer] of [[false,before],[true,after]]) {
          for(const [mesh,casts] of actors) {
            mesh.castShadow=enabled && casts;
            mesh.receiveShadow=false;
          }
          renderer.render(scene,camera);
          gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, buffer);
          if (wantImages) images.push(renderer.domElement.toDataURL('image/png').split(',')[1]);
        }
      } finally {
        for(const [mesh,casts,receives] of actors) {mesh.castShadow=casts;mesh.receiveShadow=receives;}
      }
      const rows = { inside: 0, rim: 0, outside: 0, brightened: 0, insideArea: 0, tiers: { top:0, middle:0, base:0 } };
      let brightestDrop = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const m = (y*width+x)*4, i = ((height-1-y)*width+x)*4;
        const inside = mask[m+1]>200 && mask[m] < 32;
        if (inside) rows.insideArea++;
        const delta = (.2126*(before[i]-after[i]) + .7152*(before[i+1]-after[i+1]) + .0722*(before[i+2]-after[i+2]));
        if (delta < -3) rows.brightened++;
        if (Math.abs(delta)<=3) continue;
        if (inside) {
          rows.inside++;
          const tier = y/height < 610/810 ? 'top' : y/height < 685/810 ? 'middle' : 'base';
          rows.tiers[tier]++;
          brightestDrop = Math.max(brightestDrop,delta);
        } else if (mask[m+3]) rows.rim++;
        else rows.outside++;
      }
      return {frame, t, ...rows, peakLumaDrop: +brightestDrop.toFixed(2), images};
    }
    // Direct CPU ray/triangle intersections for a parallel sun. Two coordinates
    // perpendicular to the light stay constant along the ray. The third tells
    // whether an intersected triangle lies between the stone and the sun.
    // No GPU shadow depth, shadow map camera or shadow-sampling shader is read.
    function traceSun(frame, t) {
      const {images,...rendered} = pair(frame,false,t);
      const { THREE:T, lighting, dancer, surface } = q;
      const sunDir = lighting.sun.getWorldPosition(new T.Vector3())
        .sub(lighting.sun.target.getWorldPosition(new T.Vector3())).normalize();
      const horizontal = new T.Vector3(0,1,0).cross(sunDir).normalize();
      const vertical = sunDir.clone().cross(horizontal);
      const p = new T.Vector3(), bins = new Map(), tile = .055;
      const casterBounds=[Infinity,Infinity,-Infinity,-Infinity], stoneBounds=[...casterBounds];
      function expand(bounds,x,y) {
        bounds[0]=Math.min(bounds[0],x);bounds[1]=Math.min(bounds[1],y);
        bounds[2]=Math.max(bounds[2],x);bounds[3]=Math.max(bounds[3],y);
      }
      let triangles=0, meshes=0, cutoutTriangles=0;
      const key = (x,y) => x+','+y;
      dancer.group.traverseVisible(mesh=>{
        if(!mesh.isMesh || !mesh.castShadow) return;
        const geom=mesh.geometry, count=geom.attributes.position.count;
        const points=new Float64Array(count*3);
        for(let i=0;i<count;i++) {
          // SkinnedMesh.getVertexPosition includes the currently animated bone
          // palette. The NeDO pieces already expose the deformed position buffer.
          mesh.getVertexPosition(i,p).applyMatrix4(mesh.matrixWorld);
          points[3*i]=p.dot(horizontal); points[3*i+1]=p.dot(vertical); points[3*i+2]=p.dot(sunDir);
          expand(casterBounds,points[3*i],points[3*i+1]);
        }
        const elements=geom.index?.array, n=elements?.length??count;
        const groups=Array.isArray(mesh.material)?geom.groups:[{start:0,count:n,materialIndex:0}];
        for(const group of groups){
          const mat=Array.isArray(mesh.material)?mesh.material[group.materialIndex]:mesh.material;
          if(!mat?.visible) continue;
          const cutout=mat.alphaTest>0 || mat.transparent;
          const start=Math.max(group.start,geom.drawRange.start);
          const end=Math.min(group.start+group.count,geom.drawRange.start+geom.drawRange.count,n);
          for(let i=start;i+2<end;i+=3) {
            const a=3*(elements?elements[i]:i), b=3*(elements?elements[i+1]:i+1), c=3*(elements?elements[i+2]:i+2);
            const x=points[a], y=points[a+1], z=points[a+2];
            const bx=points[b]-x, by=points[b+1]-y, cx=points[c]-x, cy=points[c+1]-y;
            const det=bx*cy-by*cx;
            if(Math.abs(det)<1e-13) continue;
            const tri={x,y,z,bx,by,cx,cy,invDet:1/det,bz:points[b+2]-z,cz:points[c+2]-z,cutout};
            const ix0=Math.floor((x+Math.min(0,bx,cx))/tile), ix1=Math.floor((x+Math.max(0,bx,cx))/tile);
            const iy0=Math.floor((y+Math.min(0,by,cy))/tile), iy1=Math.floor((y+Math.max(0,by,cy))/tile);
            for(let iy=iy0;iy<=iy1;iy++) for(let ix=ix0;ix<=ix1;ix++) {
              const id=key(ix,iy);
              if(!bins.has(id)) bins.set(id,[]);
              bins.get(id).push(tri);
            }
            triangles++;
            if(cutout)cutoutTriangles++;
          }
        }
        meshes++;
      });
      // A cast ray can also hit the dancer behind an already shaded flag or
      // stone. Measure available direct light in the same camera view.
      const skyOnly=new Uint8Array(before.length);
      try {
        lighting.setMode('skyOnly'); q.renderer.render(q.scene,q.camera);
        gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,skyOnly);
      } finally { lighting.setMode('morning'); }
      let litOpaqueHits=0, litHitAndDark=0;
      let valid=0, invalid=0, opaqueHits=0, cutoutOnly=0, behindOnly=0;
      let rasterDark=0, both=0, cpuOnly=0, rasterOnly=0, unblocked=0;
      let minDistance=Infinity,maxDistance=0;
      let hitTop=0,hitBottom=0;
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const m=(y*width+x)*4;
        if(mask[m+1]<=200 || mask[m]>=32) continue;
        if(!surface.pointAt((x+.5)/width,(y+.5)/height,p)){invalid++;continue;}
        valid++;
        const u=p.dot(horizontal), v=p.dot(vertical), z=p.dot(sunDir);
        expand(stoneBounds,u,v);
        const candidates=bins.get(key(Math.floor(u/tile),Math.floor(v/tile)));
        let opaque=false, cutout=false, behind=false, nearest=Infinity;
        if(candidates) for(const tri of candidates) {
          const dx=u-tri.x, dy=v-tri.y;
          const b=(dx*tri.cy-dy*tri.cx)*tri.invDet;
          const c=(tri.bx*dy-tri.by*dx)*tri.invDet;
          if(b<0 || c<0 || b+c>1) continue;
          const distance=tri.z+b*tri.bz+c*tri.cz-z;
          if(distance<=.001) {behind=true;continue;}
          nearest=Math.min(nearest,distance);
          if(tri.cutout)cutout=true;else opaque=true;
        }
        if(opaque)opaqueHits++;
        else if(cutout)cutoutOnly++;
        else if(behind)behindOnly++;
        const hit=opaque||cutout;
        const i=((height-1-y)*width+x)*4;
        const delta=.2126*(before[i]-after[i])+.7152*(before[i+1]-after[i+1])+.0722*(before[i+2]-after[i+2]);
        const dark=delta>3;
        const available=.2126*(before[i]-skyOnly[i])+.7152*(before[i+1]-skyOnly[i+1])+.0722*(before[i+2]-skyOnly[i+2]);
        if(opaque && available>10) {litOpaqueHits++;if(dark)litHitAndDark++;}
        if(dark)rasterDark++;
        if(hit&&dark)both++;else if(hit)cpuOnly++;else if(dark)rasterOnly++;else unblocked++;
        if(hit) {
          minDistance=Math.min(minDistance,nearest);maxDistance=Math.max(maxDistance,nearest);
          if(y/height<685/810)hitTop++;else hitBottom++;
        }
      }
      const gap = [0,1].map(i=>Math.max(0,casterBounds[i]-stoneBounds[i+2],stoneBounds[i]-casterBounds[i+2]));
      return {frame,t:rendered.t,meshes,triangles,cutoutTriangles,validStoneRays:valid,missingSurface:invalid,
        lightPlaneBoundsGapLowerBoundM:Math.hypot(...gap),
        cpuOpaqueHits:opaqueHits,cpuCutoutOnlyUpperBound:cutoutOnly,projectedOverlapsBehindStoneOnly:behindOnly,
        cpuUpperAndMiddleHits:hitTop,cpuBaseHits:hitBottom,nearestHitRangeM: Number.isFinite(minDistance)?[minDistance,maxDistance]:null,
        rasterDark, litOpaqueHits, litHitAndDark, hitAndDark:both,cpuOnly,rasterOnly,unblockedBoth:unblocked,
        mismatchFraction:(cpuOnly+rasterOnly)/Math.max(1,valid)};
    }
    window.cairnTest = {setSize, pair, traceSun, outline};
  });
  const frameCount = await page.evaluate(() => window.meadowDance.dancer.frameCount);
  if (matchedTime !== undefined) {
    const step = await page.evaluate(() => window.meadowDance.dancer.frameTime);
    assert.ok(Number.isFinite(matchedTime) && matchedTime >= 0 && matchedTime <= step*(frameCount-1));
    matchedFrame = Math.round(matchedTime/step)+1;
  }
  if (matchedFrame !== undefined) assert.ok(Number.isInteger(matchedFrame) && matchedFrame >= 1 && matchedFrame <= frameCount);
  const directSunChecks=[], crossFrame=422;
  async function checkSun(frame,t) {
    const row=await page.evaluate(([frame,t])=>window.cairnTest.traceSun(frame,t),[frame,t]);
    directSunChecks.push(row);
    console.log('CPU sun rays',JSON.stringify(row));
  }
  await page.evaluate(()=>window.cairnTest.setSize(1440,810));
  for(const frame of [...new Set([matchedFrame,crossFrame].filter(Boolean))]) {
    await checkSun(frame,frame===matchedFrame?matchedTime:undefined);
  }
  await page.evaluate(() => window.cairnTest.setSize(480,270));
  const sweep = [];
  for (let start = 1; start <= frameCount; start += 40) {
    const rows = await page.evaluate(([start,end]) => {
      const rows = [];
      for (let i=start; i <= end; i++) {
        const {images, ...row} = window.cairnTest.pair(i);
        rows.push(row);
      }
      return rows;
    }, [start,Math.min(frameCount,start+39)]);
    sweep.push(...rows);
  }
  const strongest = sweep.reduce((a,b) => a.inside>=b.inside?a:b);
  const lightest = sweep.reduce((a,b) => a.inside<=b.inside?a:b);
  const width = 1440, height = 810;
  await page.evaluate(([w,h]) => window.cairnTest.setSize(w,h), [width,height]);
  const gallery = [];
  const selected = [...new Set([matchedFrame,crossFrame,strongest.frame,lightest.frame].filter(Boolean))];
  const crop = {left:924,top:515,width:327,height:269};
  for (const frame of selected) {
    const { images, ...row } = await page.evaluate(([frame,t]) => window.cairnTest.pair(frame,true,t),
      [frame,frame === matchedFrame ? matchedTime : undefined]);
    gallery.push(row);
    const buffers = images.map(image=>Buffer.from(image,'base64'));
    const cards = await Promise.all(buffers.map(buffer=>sharp(buffer).extract(crop).resize(490,403).png().toBuffer()));
    const labels = Buffer.from(`<svg width="988" height="58" xmlns="http://www.w3.org/2000/svg"><rect width="988" height="58" fill="#202a24"/><g fill="#f4f1e6" font-family="Microsoft YaHei, sans-serif" font-size="20"><text x="16" y="36">角色投影关闭</text><text x="514" y="36">角色投影开启</text></g><text x="968" y="36" text-anchor="end" fill="#d3dbbe" font-family="sans-serif" font-size="15">${row.t.toFixed(2)} s</text></svg>`);
    await sharp({create:{width:988,height:461,channels:3,background:'#202a24'}})
      .composite([{input:labels,left:0,top:0},{input:cards[0],left:0,top:58},{input:cards[1],left:498,top:58}])
      .png().toFile(path.join(output,`cairn-frame-${frame}.png`));
    if (frame === (matchedFrame ?? strongest.frame)) {
      await sharp(buffers[1]).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toFile(path.join(output,'on-pass.jpg'));
    }
  }
  const noDancer = await page.evaluate(frame => {
    const q = window.meadowDance;
    const old = q.dancer.group.visible;
    q.dancer.group.visible = false;
    try {
      const {images, ...row} = window.cairnTest.pair(frame);
      return row;
    } finally { q.dancer.group.visible = old; }
  }, strongest.frame);
  if(!directSunChecks.some(row=>row.frame===strongest.frame)) await checkSun(strongest.frame);
  const toggle = await page.evaluate(() => {
    const box = document.querySelector('#ground-shadow');
    box.click();
    const disabled = !window.meadowDance.lighting.state.shadows;
    box.click();
    return disabled && window.meadowDance.lighting.state.shadows;
  });
  const result = {
    frames:frameCount, sweepSize:[480,270], detailSize:[width,height], browser:browser.version(), matchedFrame, matchedTime,
    thresholdLumaRGB8:3, boundaryTolerancePx:1.5, strongestFrame:strongest.frame, lightestFrame:lightest.frame,
    framesShowingCast:sweep.filter(row=>row.inside>0).length,
    largestOutsideCairnChange:sweep.reduce((v,row)=>Math.max(v,row.outside),0),
    largestBrightening:sweep.reduce((v,row)=>Math.max(v,row.brightened),0),
    gallery, directSunChecks, directSunMethod:'Per interior stone pixel at 1440×810, find its point on the registered depth mesh, then intersect the ray to the estimated sun with the posed world-space caster triangles. Cutout texture coverage is bounded by its full triangles; raster comparison includes photographic shading, other foreground occluders and PCF filtering.',
    noDancer, uiToggleControlsShadows:toggle, errors, sweep,
  };
  await writeFile(path.join(output,'verification.json'),JSON.stringify(result)+'\n');
  // Remove screenshots of formerly selected extrema from this generated report.
  for(const entry of await readdir(output)){
    const prior = /^cairn-frame-(\d+)\.png$/.exec(entry);
    if(prior && !selected.includes(Number(prior[1]))) await unlink(path.join(output,entry));
  }
  const summary = {...result}; delete summary.sweep;
  console.log(JSON.stringify(summary,null,2));
  assert.ok(strongest.inside>30 && strongest.inside>lightest.inside+30,'Shadow changes with the dance');
  assert.ok(result.largestOutsideCairnChange>0,'The shared receiver also catches the shadow on the ground');
  assert.equal(result.largestBrightening,0,'Shadow only reduces direct light');
  assert.ok(gallery.every(row=>row.brightened===0),'Detail frames also show no reverse-sign light change');
  for(const row of directSunChecks) {
    assert.ok(row.validStoneRays>5000 && row.triangles>1000,'Ray check contains the stone and posed caster');
    assert.ok(row.mismatchFraction<.08,'Analytic sun rays agree with at least 92% of the measured stone pixels');
    if(row.litOpaqueHits>100) assert.ok(row.litHitAndDark>.5*row.litOpaqueHits,'Most lit stone samples blocked by opaque dancer geometry visibly darken');
    if(row.rasterDark>100) assert.ok(row.hitAndDark>.5*row.rasterDark,'A majority of the visible stone shadow intersects real caster triangles');
  }
  assert.equal(noDancer.inside+noDancer.rim+noDancer.outside,0,'No additional darkening without the dancer');
  assert.ok(toggle,'The visible shadow control disables and restores cast shadows');
  assert.deepEqual(errors,[]);
} finally { await browser.close(); }
