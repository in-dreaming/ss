import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const reports = new URL('../../reports/meadow-dance/snow-relief/', import.meta.url);
const out = process.env.ALPINE_REPORT_DIR ?? fileURLToPath(reports);
const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5237/dist/index.html');
url.search = 'scene=alpine-pass&still=1&qa=1&frame=422&hour=8.16667';
const only = process.argv[2] ?? 'all';
assert.ok(['all','sea','snow','edge'].includes(only));
// Fixed rectangles in the dry 1440×810 image, before measuring either effect.
// The little stone centred at (918,762) stands ~16 mm above neighbouring ground
// in the source camera depth. The labelled left boulder is retained for contrast.
const boxes = {
  crown: [970,532,1173,650], top: [1028,622,1050,626], lettering: [1035,599,1065,609],
  smallStone: [910,754,930,766], boulder: [300,708,395,755], grass: [243,682,698,797],
  bottom: [480,807,960,810], bottomInward: [480,780,960,783],
  // Open gaps between the flag cords, to either side of the crown.
  leftFlagGap: [900,543,983,600], rightFlagGap: [1124,537,1215,594],
  peakWest: [498,138,520,148], peakEast: [1048,94,1070,106], valleyUpper: [684,535,708,543],
  river: [740,522,764,530], valleyLower: [858,577,886,585], shoulder: [800,342,980,472],
  // Cross section from the right-hand slope down to the neighbouring valley floor.
  slopeToFloor: [828,402,862,577],
  actor: [738,543,748,551], pass: [633,723,669,737], sky: [694,55,726,71],
};
const {outline} = JSON.parse(await readFile(new URL('../../scenes/meadow_dance/perception/cairn-region.json',import.meta.url),'utf8'));
const errors = [], checks = {}, snow = {}, sea = {};
const report = {url:url.href, referenceSize:[1440,810], boxes, errors, checks, snow, sea};
await mkdir(out,{recursive:true});
const browser = await chromium.launch({channel:'chrome',args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
try {
  const page = await browser.newPage({viewport:{width:1820,height:1000},deviceScaleFactor:1});
  if(url.port==='5189')await page.routeWebSocket(/127\.0\.0\.1:5189/,()=>{});
  page.on('pageerror',error=>errors.push(error.message));
  page.on('console',m=>{
    if(m.type()==='error' || /GPUValidationError|Invalid ShaderModule|Error while parsing WGSL|device lost/i.test(m.text())) errors.push(m.text().slice(0,600));
  });
  await page.goto(url.href);
  await page.waitForFunction(()=>['ready','error'].includes(document.documentElement.dataset.alpine),null,{timeout:180000});
  assert.equal(await page.locator('html').getAttribute('data-alpine'),'ready',await page.locator('#ap-status').innerText());
  await page.evaluate(async ({boxes,outline})=>{
    const app=window.alpineWeatherDemo;
    await app.draw({weather:0,snow:false,seconds:0,cloudSea:0,flash:0});
    await app.resetGround();
    const init=await app.readSceneDepth(), {width,height}=init;
    const camera=await fetch('/scenes/meadow_dance/calibration/camera.json').then(r=>r.json());
    const zFile=await fetch('/scenes/meadow_dance/calibration/'+camera.depth.file).then(r=>r.arrayBuffer());
    const registeredZ=new Float32Array(zFile),wz=camera.depth.width,hz=camera.depth.height;
    function plateZ(u,v){return registeredZ[Math.max(0,Math.min(hz-1,Math.floor(v*hz)))*wz+Math.max(0,Math.min(wz-1,Math.floor(u*wz)))];}
    // From the actual first snow surface, follow world vertical down as far
    // as the total available snow depth. Project through the calibrated camera
    // and allow one source texel of lateral uncertainty plus 2 cm of overhang.
    // A real ledge can move in front of distant terrain within this envelope.
    function hasSupport(u,v,z,loadMm){
      const x=(u*camera.width-camera.cx)*z/camera.fx, y=(camera.cy-v*camera.height)*z/camera.fy;
      const [sx,sy,sz]=camera.cameraToWorld[1],limit=(loadMm+5)/1000;
      for(let j=0;j<=16;j++){
        const down=limit*j/16, z0=z+sz*down;
        const px=((x-sx*down)/z0*camera.fx+camera.cx)*wz/camera.width;
        const py=(camera.cy-(y-sy*down)/z0*camera.fy)*hz/camera.height;
        const margin=1+Math.ceil(.02/z0*camera.fx*wz/camera.width);
        for(let dy=-margin;dy<=margin;dy++)for(let dx=-margin;dx<=margin;dx++){
          const xx=Math.floor(px)+dx,yy=Math.floor(py)+dy;
          if(xx>=0 && yy>=0 && xx<wz && yy<hz && Math.abs(registeredZ[yy*wz+xx]-z0)<Math.max(.18,.045*z0))return true;
        }
      }
      return false;
    }
    function pixels([left,top,right,bottom]) {
      const ids=[];
      for(let y=0;y<height;y++){
        const v=(y+.5)*810/height;
        if(v<top||v>=bottom)continue;
        for(let x=0;x<width;x++){
          const u=(x+.5)*1440/width;
          if(u>=left && u<right)ids.push(4*(y*width+x));
        }
      }
      return ids;
    }
    const indices=Object.fromEntries(Object.entries(boxes).map(([k,b])=>[k,pixels(b)]));
    // Negative outside. Distances in reference-image pixels.
    function distanceToCairn(u,v){
      let inside=false,d=Infinity;
      for(let i=0,j=outline.length-1;i<outline.length;j=i++){
        const [ax,ay]=outline[j], [bx,by]=outline[i], dx=bx-ax,dy=by-ay;
        const t=Math.max(0,Math.min(1,((u-ax)*dx+(v-ay)*dy)/(dx*dx+dy*dy)));
        d=Math.min(d,Math.hypot(u-ax-t*dx,v-ay-t*dy));
        if((ay>v)!==(by>v) && u<(bx-ax)*(v-ay)/(by-ay)+ax)inside=!inside;
      }
      return inside?d:-d;
    }
    const edgeDistance=new Map(indices.crown.map(i=>[i,distanceToCairn(((i/4)%width+.5)*1440/width,(Math.floor(i/4/width)+.5)*810/height)]));
    const mean=xs=>xs.reduce((a,b)=>a+b,0)/Math.max(1,xs.length);
    const q=(xs,f)=>xs.length?xs.slice().sort((a,b)=>a-b)[Math.floor((xs.length-1)*f)]:0;
    const snapshots=new Map();
    const groups=['crown','top','lettering','smallStone','boulder','grass','actor','bottom','bottomInward'];
    async function take(state, frame, baseline) {
      await app.draw({...frame,diagnostic:5});
      const material=await app.readHDR();
      const depth=await app.readSceneDepth();
      const zScale=app.diagnostics.far;
      const wet=app.diagnostics.passes.includes('P03b_Wetness')?await app.readHDR('weather:WetnessMask'):null;
      const data={};
      // Keep only the selected pixel samples for each state.
      for(const name of groups){
        const ids=indices[name];
        const val=new Float32Array(4*ids.length);
        ids.forEach((i,n)=>{
          val[4*n]=material.data[i]; val[4*n+1]=material.data[i+1];
          val[4*n+2]=depth.data[i]*zScale; val[4*n+3]=wet?.data[i]??0;
        });
        data[name]=val;
      }
      await app.draw({diagnostic:0});
      if(!baseline){
        snapshots.set(state,data);
        const result={stock:app.diagnostics.groundSnow,relief:app.diagnostics.snowRelief};
        if(state==='deep'){
          const beauty=await app.readHDR();
          const gapsBySide={};
          for(const name of ['leftFlagGap','rightFlagGap']){
            let farPixels=0,nearSnow=0;const unsupported=[];
            for(const i of indices[name]){
              const u=((i/4)%width+.5)/width,v=(Math.floor(i/4/width)+.5)/height;
              const farZ=plateZ(u,v);if(farZ<16)continue;
              farPixels++;
              const snowZ=depth.data[i]*zScale;
              if(material.data[i]<.5 || !(snowZ>2 && snowZ<14))continue;
              nearSnow++;
              if(!hasSupport(u,v,snowZ,app.diagnostics.groundSnow.loadMm)){
                unsupported.push({pixel:[Math.round(u*1440),Math.round(v*810)],snowZ,backgroundZ:farZ});
              }
            }
            gapsBySide[name]={farPixels,nearSnow,unsupported:unsupported.length,examples:unsupported.slice(0,12)};
          }
          result.flagGaps=gapsBySide;
          const luma=i=>.2126*beauty.data[i]+.7152*beauty.data[i+1]+.0722*beauty.data[i+2];
          // Scan every native column, including the four corners of this bottom
          // strip. Exclude genuine foreground leaves when looking for a mesh hole.
          const bins=[],gaps=[];let start=-1,innerSum=0,outerSum=0;
          for(let x=0;x<width;x++){
            let observable=0,snow=0,lBottom=0,lInterior=0;
            for(let j=0;j<3;j++){
              const i=4*((height-1-j)*width+x),k=4*((height-18-j)*width+x);
              if(material.data[i+1]<.5){observable++;if(material.data[i]>.5)snow++;}
              lBottom+=luma(i)/3;lInterior+=luma(k)/3;
            }
            const hole=observable>=2 && snow===0;
            if(hole && start===-1){start=x;innerSum=outerSum=0;}
            if(hole){innerSum+=lInterior;outerSum+=lBottom;}
            if(start>=0 && (!hole||x===width-1)){
              const stop=hole?x+1:x,n=stop-start;
              gaps.push({from:start,to:stop-1,width:n,outerLuma:outerSum/n,innerLuma:innerSum/n});start=-1;
            }
            const k=Math.min(31,Math.floor(x/width*32));
            const bin=bins[k]??={observable:0,snow:0,cover:0,luma:0,innerLuma:0,columns:0};
            bin.observable+=observable;bin.snow+=snow;bin.luma+=lBottom;bin.innerLuma+=lInterior;bin.columns++;
          }
          for(const bin of bins){bin.cover=bin.snow/Math.max(1,bin.observable);bin.luma/=bin.columns;bin.innerLuma/=bin.columns;}
          // The overlap with the measured ground sits above the bottom row.
          // A rectangular hole can move inwards while the outer row stays full.
          const bandHeight=Math.round(45/810*height),bandY=height-bandHeight;
          const bare=new Uint8Array(width*bandHeight),rectangles=[],bedLight=[];
          for(let j=0;j<bare.length;j++){
            const i=4*(bandY*width+j);
            if(material.data[i]>.5)bedLight.push(luma(i));
          }
          const coveredMedian=q(bedLight,.5);
          for(let j=0;j<bare.length;j++){
            const i=4*(bandY*width+j);
            // Snow dust on bare rock uses the original terrain material too.
            // Detect exposed dark substrate using measured snow radiance in
            // the same belt; naturally irregular exposed rocks are legitimate.
            bare[j]=Number(material.data[i]<.5 && material.data[i+1]<.5 && luma(i)<.48*coveredMedian);
          }
          for(let j=0;j<bare.length;j++){
            if(!bare[j])continue;
            const queue=[j];bare[j]=0;
            let left=width,right=-1,top=height,bottom=-1,light=0;
            for(let n=0;n<queue.length;n++){
              const k=queue[n],x=k%width,y=Math.floor(k/width);
              left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y);
              light+=luma(4*(bandY*width+k));
              for(const off of [-width,width,x>0?-1:0,x<width-1?1:0]){
                const next=k+off;
                if(bare[next]){bare[next]=0;queue.push(next);}
              }
            }
            const w=right+1-left,h=bottom+1-top,fill=queue.length/(w*h);
            if(top>0 && w>=18 && h>=3 && w>2.7*h && fill>.32){
              const lower=new Array(w).fill(-1);
              for(const k of queue){const col=k%width-left;lower[col]=Math.max(lower[col],Math.floor(k/width));}
              const occupied=lower.filter(y=>y>=0);
              const lowerEdgeSpread=q(occupied,.9)-q(occupied,.1);
              if(lowerEdgeSpread<=3){
                rectangles.push({left,right,top:top+bandY,bottom:bottom+bandY,width:w,height:h,fill,lowerEdgeSpread,linearLuma:light/queue.length});
              }
            }
          }
          result.bottomScan={width,bins,coveredMedian,rectangles,gaps:gaps.sort((a,b)=>b.width-a.width).slice(0,12)};
        }
        return result;
      }
      const sample=snapshots.get(state);
      let contourMask;
      const regions={};
      for(const name of groups){
        const s=sample[name],b=data[name],ids=indices[name];
        const front=[],extents=[],leaves=[],buried=[],emergent=[],substrateWet=[];
        const edgeMask = name==='crown'?new Uint8Array(width*height):null;
        let shell=0,delta=0,recovered=0,visibleLeaves=0,bareRockDepthMatches=0;
        for(let n=0;n<ids.length;n++){
          const k=4*n, showSnow=s[k]>.5, leaf=b[k+1]>.5, diff=b[k+2]-s[k+2];
          if(showSnow){
            shell++;
            if(diff>.002)front.push(diff);
            if(edgeMask){
              const offset=-edgeDistance.get(ids[n]);
              // New solid snow nearer than the old neighbouring background.
              // For a through-hole, the dry depth buffer can also contain sky (0).
              if(offset>1 && offset<30 && s[k+2]>2.5 && s[k+2]<5.85 && (diff>.25||b[k+2]===0)){
                extents.push(offset); edgeMask[ids[n]/4]=1;
              }
            }
          } else substrateWet.push(s[k+3]);
          if(leaf){
            leaves.push(n);
            if(showSnow && diff>.002)buried.push(n);
            if(s[k+1]>.5){visibleLeaves++; if(Math.abs(diff)<.002)emergent.push(n);}
          }
          if(Math.abs(diff)<.002)recovered++;
          if(!showSnow && !leaf && s[k+1]<.5 && Math.abs(diff)<.002)bareRockDepthMatches++;
          delta+=Math.abs(diff);
        }
        regions[name]={pixels:ids.length,snowPixels:shell,shell:shell/ids.length,
          closerSnowPixels:front.length,medianCloserDepthM:q(front,.5),meanAbsoluteDepthChangeM:delta/ids.length,
          baselineLeafPixels:leaves.length,buriedLeafPixels:buried.length,buriedLeaves:buried.length/Math.max(1,leaves.length),
          stillVisibleLeaves:visibleLeaves,revealedLeafDepthMatch:emergent.length/Math.max(1,leaves.length),
          depthRestored:recovered/ids.length,bareRockDepthMatches:bareRockDepthMatches/ids.length,exposedWetness:mean(substrateWet)};
        if(edgeMask){
          regions[name].beyondDryOutlinePixels=extents.length;
          regions[name].beyondDryOutlineP95=q(extents,.95);
          if(state==='deep'){
            const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
            const ctx=canvas.getContext('2d'),img=ctx.createImageData(width,height);
            edgeMask.forEach((v,n)=>{if(v){img.data.set([244,81,60,235],4*n);}});
            ctx.putImageData(img,0,0);contourMask=canvas.toDataURL('image/png').split(',')[1];
          }
        }
      }
      snapshots.delete(state);
      return {regions,contourMask};
    }
    let openSeaBeauty;
    async function takeSea(strength, level, t=30, weather=0) {
      await app.draw({seconds:t,weather,snow:false,cloudSea:strength,cloudSeaHeight:level,flash:0,diagnostic:6});
      const field=await app.readHDR();
      await app.draw({diagnostic:0});
      const beauty=await app.readHDR();
      if(strength===0)openSeaBeauty=beauty;
      const groups=['peakWest','peakEast','valleyUpper','valleyLower','river','shoulder','slopeToFloor','sky','actor','pass'];
      return Object.fromEntries(groups.map(name=>{
        const op=[],rad=[],change=[];
        for(const i of indices[name]){
          // Part of the original upstream river ROI lies behind Aera in this pose.
          if(name==='river' && field.data[i+2]<18)continue;
          op.push(field.data[i]);rad.push(field.data[i+1]);
          change.push((Math.abs(beauty.data[i]-openSeaBeauty.data[i])+Math.abs(beauty.data[i+1]-openSeaBeauty.data[i+1])+Math.abs(beauty.data[i+2]-openSeaBeauty.data[i+2]))/3);
        }
        return [name,{pixels:op.length,opacity:mean(op),opacityP05:q(op,.05),opacityP95:q(op,.95),cloudRadiance:mean(rad),rgbDifference:mean(change)}];
      }));
    }
    window.reliefCheck={take,takeSea};
  },{boxes,outline});

  const picture = name=>page.locator('#ap-canvas').screenshot({path:path.join(out,name+'.jpg'),quality:96});
  function validateFrameEdge(scan){
    return (scan.gaps[0]?.width??0)<scan.width*.012 &&
      scan.bins.every(b=>b.cover>.58 && b.luma>b.innerLuma*.34) && scan.rectangles.length===0;
  }
  if(only==='edge'){
    await page.evaluate(async()=>{const app=window.alpineWeatherDemo;await app.draw({seconds:0,weather:2,snow:true});await app.resetGround();});
    snow.deep=await page.evaluate(()=>window.reliefCheck.take('deep',{seconds:180,weather:2},false));
    checks.fullWidthBottomFreeOfSnowHoles=validateFrameEdge(snow.deep.bottomScan);
    checks.noUnsupportedSnowAcrossFlagGaps=Object.values(snow.deep.flagGaps).every(g=>g.farPixels>50 && g.unsupported===0);
    await picture('deep-edge');
  }
  if(only==='snow'||only==='all'){
    // Controls run on a second bare-ground history with exactly the same wind
    // time/strength as every measured state, including the snow→rain boundary.
    const stages=[
      ['dry',0,2,false],['dust',24,2,true],['early',60,2,true],['mid',115,2,true],
      ['deep',180,2,true],['rainStart',180,3,false],['retreat',215,3,false],
      ['half',240,3,false],['late',270,3,false],['trace',290,3,false],['wet',300,3,false],
    ];
    await page.evaluate(async()=>{const app=window.alpineWeatherDemo;await app.draw({seconds:0,weather:2,snow:true});await app.resetGround();});
    for(const [name,t,w,s] of stages){
      const frame={seconds:t,weather:w};
      if(name==='rainStart')frame.snow=s;
      snow[name]=await page.evaluate(([name,frame])=>window.reliefCheck.take(name,frame,false),[name,frame]);
      if(['dry','early','deep','half','late','trace','wet'].includes(name))await picture(name);
    }
    await page.evaluate(async()=>{const app=window.alpineWeatherDemo;await app.draw({seconds:0,weather:2,snow:false});await app.resetGround();});
    for(const [name,t,w] of stages){
      const {regions,contourMask}=await page.evaluate(([name,frame])=>window.reliefCheck.take(name,frame,true),[name,{seconds:t,weather:w,snow:false}]);
      snow[name].regions=regions;
      if(contourMask)await writeFile(path.join(out,'edge-mask.png'),Buffer.from(contourMask,'base64'));
    }
    const r=(state,area)=>snow[state].regions[area];
    checks.noShellOnBareGround=r('dry','crown').snowPixels===0 && r('dry','grass').snowPixels===0;
    checks.matchedDancer=r('deep','actor').depthRestored>.99 && r('deep','actor').snowPixels===0;
    checks.realCapBeyondOriginalEdge=r('deep','crown').beyondDryOutlinePixels>18 && r('deep','crown').beyondDryOutlineP95>2;
    checks.sculptedCrownInDepth=r('deep','top').closerSnowPixels>8 && r('deep','top').medianCloserDepthM>.015;
    checks.rockRemainsVisible=r('deep','lettering').shell<r('deep','top').shell;
    checks.grassTipsRemainVisibleWhileRootsBuried=r('deep','grass').buriedLeaves>.14 && r('deep','grass').stillVisibleLeaves>35;
    checks.grassEmergesDuringMelt=r('half','grass').buriedLeaves<r('deep','grass').buriedLeaves-.04
      && r('half','grass').buriedLeaves>r('wet','grass').buriedLeaves+.015;
    checks.pebbleBuriedByNearerSolidSnow=r('deep','smallStone').shell>.70 && r('deep','smallStone').medianCloserDepthM>.02;
    checks.tallBoulderRetainsOwnDepth=r('deep','boulder').bareRockDepthMatches>.08
      && r('deep','smallStone').bareRockDepthMatches<.12;
    checks.snowBedReachesFrameEdge=r('deep','bottom').shell>.60
      && r('deep','bottom').shell>r('deep','bottomInward').shell*.78
      && r('deep','bottom').medianCloserDepthM>.025;
    checks.fullWidthBottomFreeOfSnowHoles=validateFrameEdge(snow.deep.bottomScan);
    checks.noUnsupportedSnowAcrossFlagGaps=Object.values(snow.deep.flagGaps).every(g=>g.farPixels>50 && g.unsupported===0);
    checks.pebbleEmerges=r('wet','smallStone').depthRestored>.99 && r('wet','smallStone').shell<.01 && r('wet','smallStone').exposedWetness>.1;
    checks.noInstantSnowLoss=Math.abs(r('rainStart','crown').shell-r('deep','crown').shell)<.025;
    checks.rimRetreatsBeforeMeltout=r('half','crown').beyondDryOutlineP95<r('deep','crown').beyondDryOutlineP95
      && r('half','crown').closerSnowPixels>0;
    checks.allOriginalDepthsRecover=['crown','grass','smallStone','boulder','top','lettering','bottom'].every(k=>r('wet',k).depthRestored>.997 && r('wet',k).snowPixels===0);
    checks.grassTipMaterialAndDepthRecover=r('wet','grass').revealedLeafDepthMatch>.995;
    checks.wetStoneRevealed=r('wet','top').exposedWetness>.25;
  }
  if(only==='sea'||only==='all'){
    for(const [name,amount,level] of [['clear',0,.7],['half',.5,.7],['dense',1,.7],['low',1,-2.0],['high',1,1.25]]){
      sea[name]=await page.evaluate(([a,h])=>window.reliefCheck.takeSea(a,h),[amount,level]);
      if(name==='clear'||name==='dense')await picture('sea-'+name);
    }
    const valleys=['valleyUpper','valleyLower','river'], exposed=['sky','pass','actor','peakWest','peakEast'];
    checks.valleyOccluded=valleys.every(k=>sea.dense[k].pixels>10 && sea.dense[k].opacity>.75 && sea.dense[k].rgbDifference>.025);
    checks.peaksPassAndDancerClear=exposed.every(k=>sea.dense[k].opacity<.025 && sea.dense[k].rgbDifference<.015);
    checks.cloudSeaIsVolumetric=valleys.every(k=>sea.dense[k].cloudRadiance>.025);
    checks.transitionalSlopes=sea.dense.slopeToFloor.opacityP95-sea.dense.slopeToFloor.opacityP05>.15;
    checks.cloudSeaDensityControl=valleys.every(k=>sea.half[k].opacity>sea.clear[k].opacity+.05 && sea.half[k].opacity<sea.dense[k].opacity);
    checks.cloudSeaAltitudeControl=sea.high.shoulder.opacity>sea.low.shoulder.opacity+.005 ||
      valleys.some(k=>sea.high[k].opacity>sea.low[k].opacity+.01);
    await page.evaluate(async()=>{
      const app=window.alpineWeatherDemo;
      await app.draw({seconds:0,snow:true,weather:2,cloudSea:0});await app.resetGround();
      await app.draw({seconds:180,snow:false,weather:3});
    });
    for(const [name,amount] of [['rainNoSea',0],['rainWithSea',1]]){
      sea[name]=await page.evaluate(a=>window.reliefCheck.takeSea(a,.7,240,3),amount);
    }
    checks.cloudSeaDuringSnowmelt=valleys.every(k=>sea.rainWithSea[k].opacity>.75)
      && ['pass','actor'].every(k=>sea.rainWithSea[k].rgbDifference<.002)
      && await page.evaluate(()=>Math.abs(window.alpineWeatherDemo.diagnostics.groundSnow.loadMm-72)<.001);
  }
  report.engine=await page.evaluate(()=>window.alpineWeatherDemo.diagnostics);
  checks.webgpu=report.engine.backend==='WebGPU' && report.engine.pipeline==='deferred_screen_space';
  checks.noGpuErrors=errors.length===0;
}finally{
  await browser.close();
  await writeFile(path.join(out,only==='all'?'verification.json':only+'.json'),JSON.stringify(report,null,2)+'\n');
}
console.log(JSON.stringify(checks,null,2));
assert.ok(Object.values(checks).every(Boolean),'Inspect relief/valley cloud GPU measurements');
