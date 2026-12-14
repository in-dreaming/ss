import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn, execFile } from 'node:child_process';
import { once } from 'node:events';
import { promisify } from 'node:util';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

// Start the ss preview server before invoking: node tools/scene-generation/verify-meadow-dance.mjs
const url = new URL(process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html');
url.searchParams.set('qa', '1');
const output = path.resolve(process.argv[2] ?? fileURLToPath(new URL('../../reports/meadow-dance/relight/feitian/', import.meta.url)));
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  channel: process.env.CHROME_PATH ? undefined : 'chrome', executablePath: process.env.CHROME_PATH,
  args: ['--enable-webgl', '--ignore-gpu-blocklist', '--disable-background-timer-throttling'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 1 });
const errors = [], checks = [];
const result = { url: url.href, browser: browser.version(), checks, errors };
function check(name, passed) {
  checks.push({ name, passed: Boolean(passed) });
  console.log((passed ? 'PASS ' : 'FAIL ') + name);
}
page.on('pageerror', error => errors.push(error.message));
page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
page.on('response', response => { if (response.status() >= 400) errors.push(response.status() + ' ' + response.url()); });

async function survey() {
  return page.evaluate(async() => {
    const q = window.meadowDance, { dancer: d, THREE: T, camera } = q;
    q.play(false);
    const {calibration,surface}=q, {model}=calibration;
    const {geometry}=surface;
    const referenceSize=model.shadowLandmarks.referenceSize;
    const depthMesh=new T.Mesh(geometry,new T.MeshBasicMaterial({side:T.DoubleSide}));
    depthMesh.updateMatrixWorld(true);
    const probes=[
      ['gravel-centre','ground',700,731],['gravel-left','ground',609,715],['gravel-right','ground',802,746],
      ['cairn-upper','stone',1047,597],['cairn-middle','stone',1076,641],['cairn-base','stone',1086,719],
      ['sky-centre','missing',720,40],['sky-left','missing',85,25],
    ].map(([name,kind,x,y])=>{
      const u=x/referenceSize[0],v=y/referenceSize[1],caster=new T.Raycaster();
      caster.setFromCamera(new T.Vector2(2*u-1,1-2*v),camera);
      const sampled=surface.pointAt(u,v),hit=caster.intersectObject(depthMesh,false)[0]?.point;
      const reprojection=p=>{
        if(!p) return null;
        const ndc=p.clone().project(camera);
        return Math.hypot(((ndc.x+1)/2-u)*model.width,((1-ndc.y)/2-v)*model.height);
      };
      const {width:w,height:h}=model.depth;
      const z=calibration.depthZ[Math.floor(v*h)*w+Math.floor(u*w)];
      return {name,kind,plateXY:[u*model.width,v*model.height],inputDepthZMetres:z>0&&Number.isFinite(z)?z:null,
        rawDepthReprojectionPx:z>0&&Number.isFinite(z)?reprojection(calibration.pointAtDepth(u,v,z)):null,
        surfaceReprojectionPx:reprojection(sampled),meshRayReprojectionPx:reprojection(hit),
        surfaceToMeshMm:sampled&&hit?1000*hit.distanceTo(sampled):null,surfaceWorld:sampled?.toArray()??null};
    });
    depthMesh.material.dispose();

    // Vertical probes retain actual slopes and use the uppermost receiver at
    // the sole's XZ. A grass blade or a nearer stone on the camera ray is not
    // a contact underneath that shoe. Index triangle bounds once for all poses.
    const xyz=geometry.attributes.position.array,indices=geometry.index.array,bins=new Map();
    const cell=(x)=>Math.floor(x/.25), key=(x,z)=>x+','+z;
    for(let i=0;i<indices.length;i+=3){
      const a=3*indices[i],b=3*indices[i+1],c=3*indices[i+2];
      const x0=cell(Math.min(xyz[a],xyz[b],xyz[c])),x1=cell(Math.max(xyz[a],xyz[b],xyz[c]));
      const z0=cell(Math.min(xyz[a+2],xyz[b+2],xyz[c+2])),z1=cell(Math.max(xyz[a+2],xyz[b+2],xyz[c+2]));
      for(let x=x0;x<=x1;x++)for(let z=z0;z<=z1;z++){
        const k=key(x,z); if(!bins.has(k))bins.set(k,[]);
        bins.get(k).push(i);
      }
    }
    function surfaceAtSole(p){
      let top=-Infinity;
      for(const i of bins.get(key(cell(p.x),cell(p.z)))??[]){
        const a=3*indices[i],b=3*indices[i+1],c=3*indices[i+2];
        const dx=p.x-xyz[a],dz=p.z-xyz[a+2],bx=xyz[b]-xyz[a],bz=xyz[b+2]-xyz[a+2],cx=xyz[c]-xyz[a],cz=xyz[c+2]-xyz[a+2];
        const det=bx*cz-bz*cx;
        if(Math.abs(det)<1e-12)continue;
        const u=(dx*cz-dz*cx)/det,v=(bx*dz-bz*dx)/det;
        if(Math.min(u,v,1-u-v)<-1e-7)continue;
        top=Math.max(top,xyz[a+1]+u*(xyz[b+1]-xyz[a+1])+v*(xyz[c+1]-xyz[a+1]));
      }
      return Number.isFinite(top)?{surfaceY:round(top),gapMm:round((p.y-top)*1000)}:null;
    }
    const floor = new T.Plane(new T.Vector3(0, 1, 0), 0);
    const groundAt = ([u,v]) => {
      const caster = new T.Raycaster();
      caster.setFromCamera(new T.Vector2(u / 720 - 1, 1 - v / 405), camera);
      return caster.ray.intersectPlane(floor, new T.Vector3());
    };
    const {foot,shadowTip}=model.shadowLandmarks;
    const photo = groundAt(shadowTip).sub(groundAt(foot)).normalize();
    const meshes = [];
    d.group.traverse(o => { if (o.isMesh && (o.name === 'split-skirt' || o.name === 'long-ribbon')) meshes.push(o); });
    const bones = ['pelvis','head','hand_l','hand_r','foot_l','foot_r'].map(name => d.group.getObjectByName(name)).filter(Boolean);
    const view = new T.Vector3(), point = new T.Vector3();
    const rows = [], extremities = { uMin: 1, uMax: 0, vMin: 1, vMax: 0 };
    function include(p) {
      view.copy(p).project(camera);
      const u = (view.x + 1) / 2, v = (1 - view.y) / 2;
      extremities.uMin = Math.min(extremities.uMin, u);
      extremities.uMax = Math.max(extremities.uMax, u);
      extremities.vMin = Math.min(extremities.vMin, v);
      extremities.vMax = Math.max(extremities.vMax, v);
    }
    const round = v => Math.round(v * 1000000) / 1000000;
    const times = new Set(), shoes=Object.entries(d.shoes);
    const previousShoe = new Map(shoes.map(([side,shoe])=>[side,new Float32Array(3*shoe.geometry.attributes.position.count)]));
    const nativeClearance=await (await fetch(new URL('./foot-clearance.json',location.href))).json();
    let directionErrorMaxDeg = 0, soleProbeError=0;
    for (let i=0; i < d.frameCount; i++) {
      const t = Math.min(d.duration, i * d.frameTime);
      d.apply(t);
      d.group.updateWorldMatrix(true,true);
      const sole = d.measureSoles();
      const speeds={};
      for(const [side,shoe] of shoes) {
        let lowest=Infinity;
        const prev=previousShoe.get(side), sliding=[];
        for(let j=0;j<shoe.geometry.attributes.position.count;j++) {
          shoe.getVertexPosition(j,point).applyMatrix4(shoe.matrixWorld);
          lowest=Math.min(lowest,point.y);
          if(i>0 && point.y<.006 && prev[3*j+1]<.006) sliding.push(Math.hypot(point.x-prev[3*j],point.z-prev[3*j+2])/d.frameTime);
          point.toArray(prev,3*j);
        }
        soleProbeError=Math.max(soleProbeError,Math.abs(lowest-sole[side].y));
        if(sliding.length>=3) speeds[side]=round(sliding.sort((a,b)=>a-b)[Math.floor(sliding.length/2)]);
      }
      for (const side of ['left','right']) {
        point.set(sole[side].x,sole[side].y,sole[side].z);
        include(point);
        const raised = point.clone().setY(1);
        const direction = q.lighting.projectShadow(raised).sub(point.clone().setY(0)).normalize();
        directionErrorMaxDeg = Math.max(directionErrorMaxDeg, photo.angleTo(direction) * 180 / Math.PI);
      }
      for (const bone of bones) include(bone.getWorldPosition(point));
      for (const m of meshes) {
        const p = m.geometry.attributes.position;
        for(let j=0; j<p.count; j++) include(point.fromBufferAttribute(p,j).applyMatrix4(m.matrixWorld));
      }
      const {left,right} = sole;
      const supportSurface={};
      for(const side of ['left','right'])if(sole.support==='both'||sole.support===side) supportSurface[side]=surfaceAtSole(sole[side]);
      rows.push({ frame: i+1,t: round(t),leftY:round(left.y),rightY:round(right.y), source:round(nativeClearance.samples[i]*nativeClearance.metresPerUnit),
        support:sole.support, supportSurface, lx:round(left.x),lz:round(left.z),rx:round(right.x),rz:round(right.z), nearFloorSpeed:speeds });
      times.add(t);
    }
    q.seek(0);
    return {rows,surfaceProjection:{plateSize:[model.width,model.height],probes}, directionErrorMaxDeg, soleProbeError, extremities, checkedTimes:times.size, duration:d.duration,frameTime:d.frameTime,
      visibleGarments:meshes.map(m => m.name), checkedBones:bones.map(o=>o.name),
      cache: d.cache?.model ?? d.cacheModel, cacheSha256: d.cache?.sha256, source: 'skinned stage soles; all vertices of skirt/ribbon and named body joints' };
  });
}

async function playFullClip() {
  return page.evaluate(async() => {
    const q = window.meadowDance;
    q.loop=false;
    q.seek(0);
    const windButton=document.querySelector('#pause');
    if(windButton.getAttribute('aria-pressed')==='true') windButton.click();
    document.querySelector('#dance-play').click();
    const started=performance.now(), samples=[], sourceFrames=new Set();
    let reversals=0, previous=-1;
    while(true) {
      const stamp=await new Promise(requestAnimationFrame);
      samples.push(stamp);
      if(q.time+0.00001<previous) reversals++;
      previous=q.time;
      sourceFrames.add(Math.round(q.time/q.dancer.frameTime));
      if(!q.playing || stamp-started>180000) break;
    }
    if(windButton.getAttribute('aria-pressed')==='false') windButton.click();
    const intervals=samples.slice(1).map((t,i)=>t-samples[i]).sort((a,b)=>a-b);
    return { elapsed:(samples.at(-1)-started)/1000, endTime:q.time, stopped:!q.playing, reversals,
      renderedFrames:samples.length, uniqueNearestSourceFrames:sourceFrames.size,
      medianIntervalMs:intervals[Math.floor(intervals.length/2)], p95IntervalMs:intervals[Math.floor(intervals.length*.95)] };
  });
}

// Rendering each native BVH sample avoids startup latency and dropped frames
// from real-time screen recorders. Playback timing is separately measured above.
async function exportClip(frames, step) {
  const file=path.join(output,'feitian-on-pass.mp4');
  const child=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate','1000000/'+Math.round(step*1e6),
    '-vcodec','mjpeg','-i','pipe:0','-an','-vf','scale=1280:720,setsar=1','-pix_fmt','yuv420p','-c:v','libx264',
    '-preset','veryfast','-crf','18','-movflags','+faststart',file],{stdio:['pipe','ignore','pipe'],windowsHide:true});
  let errorText=''; child.stderr.on('data',chunk=>{errorText+=chunk.toString()});
  const finished=once(child,'close');
  try {
    for(let i=0;i<frames;i++){
      const jpg=await page.evaluate(([i,step])=>{
        const q=window.meadowDance,t=Math.min(q.dancer.duration,i*step);
        q.renderAt(t);
        const jpeg=q.renderer.domElement.toDataURL('image/jpeg',.91);
        return jpeg.slice(jpeg.indexOf(',')+1);
      },[i,step]);
      if(!child.stdin.write(Buffer.from(jpg,'base64'))) await once(child.stdin,'drain');
    }
    child.stdin.end();
    const [code]=await finished;
    if(code!==0)throw Error('ffmpeg: '+errorText);
  } finally { if(child.exitCode==null) child.kill(); }
  const {stdout}=await promisify(execFile)('ffprobe',['-v','error','-count_packets','-select_streams','v:0',
    '-show_entries','stream=codec_name,width,height,nb_read_packets:format=duration','-of','json',file],{windowsHide:true});
  return JSON.parse(stdout);
}

// Two depth-tested material ID images of the same pose, with and without the actual grass batches.
// Differences are counted strictly inside visible shoe/lower-skirt pixels; the original stone depth remains active.
async function measureOcclusion(seconds) {
  return page.evaluate(t=>{
    const q=window.meadowDance, {THREE:T,dancer:d,camera,renderer,scene,flora}=q;
    q.seek(t);
    const overrides=[];
    const isShoe = o => /shoe|slipper/i.test(o.name);
    const shoes=[], skirts=[];
    d.group.traverse(o=>{
      if(!o.isMesh) return;
      const isSkirt=o.name==='split-skirt';
      const shoe=isShoe(o);
      const mat=new T.MeshBasicMaterial({color:shoe?0xff0000:isSkirt?0x00ff00:0,side:o.material?.side ?? T.DoubleSide,toneMapped:false});
      if(shoe) shoes.push(o.name);
      if(isSkirt) {
        skirts.push(o.name);
        // Only classify the hem visible within 30 cm of the measured stage ground.
        mat.onBeforeCompile=s=>{
          s.vertexShader='varying float stageHeight;\n'+s.vertexShader.replace('#include <project_vertex>','#include <project_vertex>\n stageHeight=(modelMatrix*vec4(transformed,1.)).y;');
          s.fragmentShader='varying float stageHeight;\n'+s.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\n if(stageHeight>.30)diffuseColor.rgb=vec3(0.);');
        };
      }
      overrides.push([o,o.material,mat]);
      o.material=mat;
    });
    const size=renderer.getDrawingBufferSize(new T.Vector2()), w=size.x,h=size.y;
    const rt=new T.WebGLRenderTarget(w,h,{samples:0});
    const terrain=scene.background, old=renderer.getRenderTarget(), wasVisible=flora.group.visible;
    const black=new T.Color(0);
    const {backdrop,receiver}=q.lighting;
    const oldBackdrop=backdrop.visible, oldColourWrite=receiver.material.colorWrite;
    function mask(withFlora) {
      flora.group.visible=withFlora;
      renderer.setRenderTarget(rt);
      renderer.render(scene,camera);
      const bits=new Uint8Array(w*h*4);
      renderer.readRenderTargetPixels(rt,0,0,w,h,bits);
      return bits;
    }
    const tally={shoe:{covered:0,visibleWithoutGrass:0},hem:{covered:0,visibleWithoutGrass:0}};
    try {
      scene.background=black;
      backdrop.visible=false;
      receiver.material.colorWrite=false; // preserve reconstructed depth in both ID passes
      const base=mask(false),covered=mask(true);
      function partAt(bytes,i) {
        // The ground shadow uses alpha blending. Count darkened material IDs as
        // still visible unless the channel ceases to dominate the other channels.
        if(bytes[i]>100 && bytes[i]>4*(1+bytes[i+1]) && bytes[i]>4*(1+bytes[i+2]))return 1;
        if(bytes[i+1]>100 && bytes[i+1]>4*(1+bytes[i]) && bytes[i+1]>4*(1+bytes[i+2]))return 2;
        return 0;
      }
      for(let i=0;i<base.length;i+=4) {
        const id=partAt(base,i);
        if(!id)continue;
        const item=id===1?tally.shoe:tally.hem;
        item.visibleWithoutGrass++;if(partAt(covered,i)!==id)item.covered++;
      }
    } finally {
      for(const [o,original,temp] of overrides) {o.material=original;temp.dispose();}
      backdrop.visible=oldBackdrop;receiver.material.colorWrite=oldColourWrite;
      scene.background=terrain;flora.group.visible=wasVisible;renderer.setRenderTarget(old);rt.dispose();
      renderer.render(scene,camera);
    }
    const sole=d.measureSoles();
    const uv=p=>{const v=new T.Vector3(p.x,p.y,p.z).project(camera);return [(1+v.x)*.5,(1-v.y)*.5];};
    const l=sole.left,r=sole.right;
    const support=[l,r].filter(p=>p.y<.02);
    const origin=support.length ? support.reduce((v,p)=>v.add(new T.Vector3(p.x,0,p.z)),new T.Vector3()).divideScalar(support.length) : new T.Vector3((l.x+r.x)/2,0,(l.z+r.z)/2);
    const projected=uv(q.lighting.projectShadow(origin.clone().setY(1)));
    return {t,shoes,skirts,...tally, left:uv(l),right:uv(r),origin:uv(origin),projected};
  },seconds);
}

async function screen(t, vegetation, castActorShadow, isolateCaster=false) {
  const data=await page.evaluate(([t,vegetation,castActorShadow,isolateCaster])=>{
    const q=window.meadowDance, flora=q.flora.group;
    q.seek(t);
    const fv=flora.visible, actors=[];
    q.dancer.group.traverse(o=>{ if(o.isMesh)actors.push([o,o.castShadow,o.receiveShadow]); });
    try {
      flora.visible=vegetation;
      for(const [mesh,casts] of actors) {
        mesh.castShadow=casts && castActorShadow;
        if(isolateCaster)mesh.receiveShadow=false; // measure cast shadows outside the dancer
      }
      q.renderer.render(q.scene,q.camera);
      return q.renderer.domElement.toDataURL('image/png').split(',')[1];
    } finally {
      for(const [mesh,casts,receives] of actors) {mesh.castShadow=casts;mesh.receiveShadow=receives;}
      flora.visible=fv;
      q.renderer.render(q.scene,q.camera);
    }
  },[t,vegetation,castActorShadow,isolateCaster]);
  return Buffer.from(data,'base64');
}

async function shadowPixels(base, cast, info) {
  const [{data:a,info:{width:w,height:h}},b]=await Promise.all([
    sharp(base).removeAlpha().raw().toBuffer({resolveWithObject:true}),sharp(cast).removeAlpha().raw().toBuffer(),
  ]);
  const [ux,uy]=info.origin, [u2,v2]=info.projected;
  const angle=Math.atan2((v2-uy)*h,(u2-ux)*w);
  const dirX=Math.cos(angle),dirY=Math.sin(angle);
  let num=0,forward=0, nearby=0, fx=0,fy=0;
  const span=[];
  for(let y=0;y<h;y++) for(let x=0;x<w;x++) {
    const idx=3*(y*w+x);
    if((a[idx]-b[idx])+(a[idx+1]-b[idx+1])+(a[idx+2]-b[idx+2])<30)continue;
    const dx=x-ux*w,dy=y-uy*h, along=dx*dirX+dy*dirY;
    if(along>0)forward++;
    if(Math.min(...[info.left,info.right].map(([u,v])=>Math.hypot(x-u*w,y-v*h)))<=w*.026)nearby++;
    span.push({x:dx,y:dy,along});num++;
  }
  span.sort((a,b)=>b.along-a.along);
  const k=Math.max(1,Math.ceil(span.length*.1));
  for(const p of span.slice(0,k)){fx+=p.x;fy+=p.y;}
  const actual=Math.atan2(fy,fx);
  return {pixels:num, forwardFraction:forward/Math.max(1,num), pixelsNearSoles:nearby,
    predictedDeg:angle*180/Math.PI, tipDeg:actual*180/Math.PI,
    angleErrorDeg:Math.abs(Math.atan2(Math.sin(actual-angle),Math.cos(actual-angle)))*180/Math.PI};
}

const round=n=>Math.round(n*1000)/1000;
try {
  await page.goto(url.href,{waitUntil:'domcontentloaded'});
  await page.waitForFunction(()=>window.meadowDance?.dancer,{},{timeout:150000});
  await page.evaluate(()=>{const b=document.querySelector('#pause');if(b.getAttribute('aria-pressed')==='false')b.click();});
  result.fullSurvey=await survey();
  const surveyData=result.fullSurvey, rows=surveyData.rows;
  delete surveyData.rows;
  const low=row=>Math.min(row.leftY,row.rightY);
  const min=Math.min(...rows.map(low)), max=Math.max(...rows.map(low));
  const tracking=Math.max(...rows.map(r=>Math.abs(low(r)-r.source)));
  const supports={};
  for(const r of rows) supports[r.support]=(supports[r.support]??0)+1;
  result.floor={minimumSoleMm:round(min*1000),maximumLowerSoleMm:round(max*1000),
    maximumSourceDifferenceMm:round(tracking*1000),supportCounts:supports,
    maxLeftFootHeight:Math.max(...rows.map(r=>r.leftY)),maxRightFootHeight:Math.max(...rows.map(r=>r.rightY))};
  result.floor.supportSurface={definition:'Signed sole Y minus uppermost reconstructed triangle at the same world XZ, only during source support. Negative = penetration. Foot and surface heights are metres; gaps are mm.'};
  for(const side of ['left','right']){
    const supports=rows.filter(r=>side in r.supportSurface);
    const hits=supports.filter(r=>r.supportSurface[side]!==null).map(r=>({frame:r.frame,t:r.t,gap:r.supportSurface[side].gapMm}));
    const sorted=hits.map(h=>h.gap).sort((a,b)=>a-b);
    hits.sort((a,b)=>Math.abs(b.gap)-Math.abs(a.gap));
    result.floor.supportSurface[side]={supports:supports.length,hits:hits.length,missing:supports.length-hits.length,
      minGapMm:sorted[0]??null,maxGapMm:sorted.at(-1)??null,medianGapMm:sorted[Math.floor(sorted.length/2)]??null,
      p95AbsGapMm:hits[Math.floor(hits.length*.05)]?Math.abs(hits[Math.floor(hits.length*.05)].gap):null,worst:hits[0]??null,
      beyond10mm:hits.filter(h=>Math.abs(h.gap)>10).length};
  }
  const speeds=rows.flatMap(r=>Object.values(r.nearFloorSpeed)).sort((a,b)=>a-b);
  result.floor.nearFloorTangentialSpeed={unit:'m/s', definition:'Per side and native step, median velocity of identical shoe vertices within 6 mm of the floor at both endpoints (includes pivots and travelling steps).',
    samples:speeds.length, median:speeds[Math.floor(speeds.length*.5)],p95:speeds[Math.floor(speeds.length*.95)]};
  await writeFile(path.join(output,'foot-contacts.json'),JSON.stringify(rows)+'\n');
  check('All 745 source poses visited with skirt and ribbon',surveyData.checkedTimes===745&&surveyData.visibleGarments.length===2);
  check('Soles stay above the fitted stage reference plane within 3 mm',min>=-.003);
  const surfaceProbes=surveyData.surfaceProjection.probes;
  check('Visible gravel and cairn project into their reference pixels on the rendered surface',surfaceProbes.filter(p=>p.kind!=='missing')
    .every(p=>[p.rawDepthReprojectionPx,p.surfaceReprojectionPx,p.meshRayReprojectionPx].every(e=>Number.isFinite(e)&&e<.05)&&Number.isFinite(p.surfaceToMeshMm)&&p.surfaceToMeshMm<1));
  check('Sky samples have neither valid depth nor a reconstructed triangle',surfaceProbes.filter(p=>p.kind==='missing')
    .every(p=>p.inputDepthZMetres===null&&p.surfaceReprojectionPx===null&&p.meshRayReprojectionPx===null));
  check('Both supporting soles meet reconstructed triangles within 10 mm', ['left','right'].every(side=>{
    const s=result.floor.supportSurface[side];return s.supports>0&&s.missing===0&&s.beyond10mm===0;
  }));
  check('Independent all-vertex shoe scan agrees with calibrated sole points within 2 mm',surveyData.soleProbeError<=.002);
  check('Lower shoe follows the BVH-derived contact/lift curve within 3 mm',tracking<=.003);
  check('Both support and leg lifts are represented',Object.keys(supports).length>1 && result.floor.maxLeftFootHeight>.12 && result.floor.maxRightFootHeight>.12);
  check('Calibrated shadow direction matches photographed cairn across every pose',surveyData.directionErrorMaxDeg<4);
  const box=surveyData.extremities;
  check('Skirt, ribbon and tracked joints remain in frame',box.uMin>=0&&box.uMax<=1&&box.vMin>=0&&box.vMax<=1);
  result.playback=await playFullClip();
  check('Uninterrupted 1x playback reaches final pose',result.playback.stopped&&result.playback.reversals===0
    &&Math.abs(result.playback.endTime-surveyData.duration)<.001&&result.playback.elapsed>=surveyData.duration-.35);
  result.poses=[];
  const thumbs=[], crops=[];
  for(const t of [0,3.17,7.8,11.77,14.6,19.266474,24.799752]) {
    const pt=await measureOcclusion(t);
    const full=await screen(t,true,true), bare=await screen(t,false,true);
    const unshadowed=await screen(t,false,false,true), actorShadow=await screen(t,false,true,true);
    pt.shadow=await shadowPixels(unshadowed,actorShadow,pt);
    result.poses.push(pt);
    if(t===11.77) await sharp(full).jpeg({quality:93}).toFile(path.join(output,'dance-on-pass.jpg'));
    const thumb=await sharp(full).resize(416,234).jpeg({quality:87}).toBuffer();thumbs.push(thumb);
    if([3.17,11.77,14.6].includes(t)) {
      const {width:w,height:h}=await sharp(full).metadata();
      const cw=Math.round(w*.29),ch=Math.round(h*.25);
      const cx=(pt.left[0]+pt.right[0])*w/2,cy=Math.max(pt.left[1],pt.right[1])*h;
      const rect={left:Math.max(0,Math.min(w-cw,Math.round(cx-cw*.5))),top:Math.max(0,Math.min(h-ch,Math.round(cy-ch*.78))),width:cw,height:ch};
      crops.push(...(await Promise.all([bare,full].map(buf=>sharp(buf).extract(rect).resize(432,206,{fit:'contain',background:'#1c211f'}).png().toBuffer()))));
    }
  }
  const poses=result.poses;
  result.vegetationSweep=[];
  for(let sec=0;sec<=Math.floor(surveyData.duration);sec++) {
    const p=sec===0?poses[0]:await measureOcclusion(sec);
    result.vegetationSweep.push({t:sec,shoe:p.shoe,hem:p.hem});
  }
  check('Shoes and hem are each partly occluded by actual vegetation in the one-second sweep',
    ['shoe','hem'].every(part=>result.vegetationSweep.filter(p=>p[part].covered>=3 && p[part].visibleWithoutGrass>p[part].covered+2).length>=2));
  check('Rendered shadow extends along the calibrated direction',poses.every(p=>p.shadow.pixels>80&&p.shadow.forwardFraction>.65 && p.shadow.angleErrorDeg<25));
  check('Rendered shadow reaches the immediate foot region',poses.filter(p=>p.shadow.pixelsNearSoles>1).length>=4);
  const background='#1c211f';
  await sharp({create:{width:3*416,height:2*234,channels:3,background}}).composite(thumbs.slice(1).map((input,i)=>({input,left:(i%3)*416,top:Math.floor(i/3)*234}))).jpeg({quality:91}).toFile(path.join(output,'dance-poses.jpg'));
  await sharp({create:{width:864,height:3*206,channels:3,background}}).composite(crops.map((input,i)=>({input,left:(i%2)*432,top:Math.floor(i/2)*206}))).jpeg({quality:94}).toFile(path.join(output,'shoe-hem-flora.jpg'));
  result.video=await exportClip(surveyData.checkedTimes,surveyData.frameTime);
  check('Encoded full motion contains every source pose and its full native duration',
    Number(result.video.streams[0].nb_read_packets)===surveyData.checkedTimes &&
    Math.abs(Number(result.video.format.duration)-surveyData.duration-surveyData.frameTime)<.01);
  check('No browser resource or shader errors',errors.length===0);
} catch(error){ errors.push(error.stack??String(error)); console.error(error); }
finally {
  await browser.close();
  await writeFile(path.join(output,'verification.json'),JSON.stringify(result,null,2)+'\n');
}
if(errors.length||checks.some(c=>!c.passed))process.exitCode=1;
