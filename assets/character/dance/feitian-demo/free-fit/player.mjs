import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {loadFeitian} from '../motion/player.js';
import {createGarment} from './garment/garment.mjs';
import {loadClothCache} from './physics/playback.js';
import {loadSkinContact} from './skin-contact/playback.mjs';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)], v=()=>new T.Vector3(), params=new URLSearchParams(location.search);
const url=s=>new URL(s,import.meta.url).href;
async function start(){
 const loader=new GLTFLoader();
 const [actorFile,clothFile,cache]=await Promise.all([loader.loadAsync(url('../../../body/metahuman_hanfu/hanfu-dancer.glb')),loader.loadAsync(url('../wardrobe-study/feitian-garments.glb')),loadClothCache()]);
 const actor=actorFile.scene,scene=new T.Scene(),basis=new T.Group();basis.scale.setScalar(.9511874053791936);basis.position.set(-.00142,.003134,-.028837);scene.add(basis);basis.add(actor);scene.updateMatrixWorld(true);
 const [garment,motion]=await Promise.all([createGarment(T,actor,clothFile.scene),loadFeitian(actor)]);scene.add(garment.group);
 if(params.get('dancerLook')==='feitian'){
  const {applyFeitianLook}=await import('/scenes/meadow_dance/feitian-look.mjs');
  await applyFeitianLook(T,garment);
  $('#cloth-credit').textContent='石青与朱砂配色试样，织纹和边饰为本次改制。';
 }
 const previous=params.get('contact')==='previous',contact=previous?null:await loadSkinContact(T,garment.group.getObjectByName('split-skirt'),cache);
 const {duration,frameCount:frames,frameTime:step}=motion;
 if(cache.frameCount!==frames||Math.abs(cache.frameTime-step)>1e-7||cache.vertexCount*3!==garment.proxy.rest.length||!cache.v3Active)throw Error('舞蹈、样衣与 NeDO 缓存不匹配');
 const targets=new Float32Array(garment.proxy.rest.length),simulated=new Float32Array(targets.length),bones=new Map();
 actor.traverse(o=>{if(o.isBone)bones.set(o.name,o);if(o.isSkinnedMesh)o.frustumCulled=false;});garment.group.traverse(o=>{if(o.isMesh)o.frustumCulled=false;});
 const canvas=$('canvas'),renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'});
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.01;
 scene.background=new T.Color(0xd5dcd2);scene.fog=new T.FogExp2(0xd5dcd2,.05);
 const pm=new T.PMREMGenerator(renderer),room=new RoomEnvironment(),env=pm.fromScene(room,.045);scene.environment=env.texture;scene.environmentIntensity=.40;room.dispose();pm.dispose();
 scene.add(new T.HemisphereLight(0xfff7e6,0xbcaf9f,1.05));
 for(const [x,y,z,c,w] of [[-3,5,4,0xffe8d4,2.05],[3,3,-4,0xffeacd,1.75],[2,1,3,0xe2f0ff,.65]]){const l=new T.DirectionalLight(c,w);l.position.set(x,y,z);scene.add(l);}
 const floor=new T.Mesh(new T.PlaneGeometry(130,130),new T.MeshStandardMaterial({color:0xc7cbbc,roughness:1}));floor.rotation.x=-Math.PI/2;floor.position.y=-.03;scene.add(floor);
 const grid=new T.GridHelper(26,52,0x9da99d,0xb1b9a8);grid.position.y=-.028;grid.material.transparent=true;grid.material.opacity=.30;scene.add(grid);
 const halo=document.createElement('canvas');halo.width=halo.height=96;const hc=halo.getContext('2d'),g=hc.createRadialGradient(48,48,0,48,48,48);g.addColorStop(0,'rgba(44,49,36,.27)');g.addColorStop(.54,'rgba(44,49,36,.12)');g.addColorStop(1,'rgba(44,49,36,0)');hc.fillStyle=g;hc.fillRect(0,0,96,96);
 const shadow=new T.Mesh(new T.PlaneGeometry(.95,.66),new T.MeshBasicMaterial({map:new T.CanvasTexture(halo),transparent:true,depthWrite:false}));shadow.rotation.x=-Math.PI/2;scene.add(shadow);
 const camera=new T.PerspectiveCamera(31,1,.025,80),controls=new OrbitControls(camera,canvas);controls.enablePan=false;controls.minDistance=.44;controls.maxDistance=7;controls.maxPolarAngle=Math.PI*.85;
 let time=0,playing=false,last=0,shot='full',sim=true,dirty=true,ready=false,range=[0,duration],facingBack=false;
 let audit=null, calfRows=null, lastMeasure='';
 function updateMeasurement(){const el=$('#measured');if(!audit){el.hidden=true;return;}el.hidden=false;
 if(!sim){el.textContent='仅动作导引模式未应用此处的 NeDO 测量。';lastMeasure='';return;}
 const rows=audit.frames;let lo=0,hi=rows.length-1;while(lo<hi){const m=(lo+hi)>>1;if(rows[m].t<time)lo=m+1;else hi=m;}
 const r=lo>0&&Math.abs(rows[lo-1].t-time)<Math.abs(rows[lo].t-time)?rows[lo-1]:rows[lo];
 const near=Math.abs(r.t-time)>.0001, key=r.t+'/'+near+'/'+Boolean(calfRows);if(key===lastMeasure)return;lastMeasure=key;
 const hit=p=>['left','right'].some(x=>p[x].garmentEdges||p[x].skinEdges||p[x].maxDepthMm>0), depth=p=>Math.max(p.left.maxDepthMm,p.right.maxDepthMm,p.left.patchDepthMm||0,p.right.patchDepthMm||0);
 el.textContent=(near?'最近测点 ':'测点 ')+r.t.toFixed(3)+' s｜披帛与臂'+(hit(r.ribbonArm)?'有相交':'无相交')+'，局部绕臂角 '+Math.max(r.ribbonArm.left.windingDeg,r.ribbonArm.right.windingDeg).toFixed(0)+'°。裙与大腿'+(hit(r.skirtThigh)?'有相交':'无相交')+'，裙面最深采样 '+depth(r.skirtThigh).toFixed(1)+' mm。';
 if(calfRows){const q=calfRows.get(r.t);if(q){const info=s=>{const h=q.skirt[s],d=Math.max(h.vertexDepthMm,h.patchDepthMm);return h.garmentEdges||h.skinEdges||d>0?'相交 '+d.toFixed(1)+' mm':'无相交';};el.textContent+=' 裙与小腿及脚　左 '+info('left')+'，右 '+info('right')+'。';}}
 }
 const pos=n=>bones.get(n).getWorldPosition(v()),prior=v();
 const center=()=>{const p=pos('pelvis');if(shot==='leftShin'||shot==='rightShin'){const side=shot==='leftShin'?'l':'r';return pos('calf_'+side).lerp(pos('foot_'+side),.42);}if(shot==='calf')return pos('calf_l').lerp(pos('foot_l'),.48).lerp(pos('calf_r'),.23).add(v().set(0,.035,0));if(shot==='legs')return p.setY(p.y-.20);if(shot==='arms')return pos('spine_05').lerp(pos('lowerarm_l').lerp(pos('lowerarm_r'),.5),.25);return p.setY(1.02+T.MathUtils.clamp((p.y-.85)*.22,-.10,.10));};
 function setShot(s,reset=true){if(!['full','arms','legs','calf','leftShin','rightShin'].includes(s))return;shot=s;const aim=center(),dir=ready?camera.position.clone().sub(controls.target).normalize():v().set(0,.1,1).normalize();if(reset){const lateral=pos('upperarm_l').sub(pos('upperarm_r'));lateral.y=0;lateral.normalize();dir.copy(lateral).cross(v().set(0,1,0)).addScaledVector(lateral,shot==='full'?.22:shot==='legs'?.8:.48);if(shot==='calf')dir.copy(lateral).cross(v().set(0,1,0)).applyAxisAngle(v().set(0,1,0),1.65);if(shot==='leftShin'||shot==='rightShin'){dir.copy(lateral).multiplyScalar(shot==='leftShin'?1:-1);dir.addScaledVector(v().copy(lateral).cross(v().set(0,1,0)),.42);}if(facingBack)dir.multiplyScalar(-1);dir.y=shot==='calf'?.13:.09;dir.normalize();}const d=(shot==='leftShin'||shot==='rightShin')?Math.max(1.85,1.65/camera.aspect):shot==='calf'?Math.max(2.05,1.95/camera.aspect):shot==='full'?Math.max(4.43,3.90/camera.aspect):shot==='arms'?Math.max(2.6,2.8/camera.aspect):Math.max(2.5,2.2/camera.aspect);
 camera.position.copy(aim).addScaledVector(dir,d);controls.target.copy(aim);prior.copy(aim);ready=true;controls.update();$$('[data-shot]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.shot===s)));dirty=true;}
 function apply(seconds,withUi=true){time=T.MathUtils.clamp(seconds,0,duration);motion.apply(time);actor.updateWorldMatrix(true,true);garment.sampleTargets(targets);
 if(sim){cache.apply(time,targets,simulated);garment.apply(targets,simulated,cache.sampleBelt?.(time,targets)??simulated);contact?.apply(time);}else garment.apply(targets,targets);
 if(!withUi)return;const p=pos('pelvis');shadow.position.set(p.x,-.024,p.z);if(ready){const aim=center(),delta=aim.clone().sub(prior);camera.position.add(delta);controls.target.add(delta);prior.copy(aim);}
 $('#clock').value=time.toFixed(2)+' / '+duration.toFixed(2)+' 秒';$('#seek').value=Math.round(time/step);$('#frame').textContent='第 '+(Math.round(time/step)+1)+' / '+frames+' 帧';updateMeasurement();dirty=true;
 }
 function play(on){playing=Boolean(on);last=0;$('#play').textContent=playing?'暂停':'播放';}
 function seek(s){play(false);apply(s);}
 function mode(m){sim=m!==false&&m!=='guide';$$('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===(sim?'nedo':'guide'))));$('#mode').textContent=sim?(contact?'tinyNeDO · 真实蒙皮接触':'tinyNeDO · 上一版'):'仅动作导引';apply(time);}
 function calf(){range=[18.24,21.00];$('#speed').value='.25';$('#loop').checked=true;seek(range[0]);setShot('calf');play(true);}
 function kick(){range=[13.72,15.92];$('#speed').value='.25';$('#loop').checked=true;seek(range[0]);setShot('legs');play(true);}
 function turn(){range=[11.40,12.18];$('#speed').value='.25';$('#loop').checked=true;seek(range[0]);setShot(shot);play(true);}
 function full(){range=[0,duration];$('#speed').value='1';seek(0);setShot('full');play(true);}
 const outside=s=>s<range[0]||s>range[1];
 function manual(s){if(outside(s))range=[0,duration];seek(s);}
 $('#play').onclick=()=>{if(!playing&&(time>=range[1]||outside(time)))seek(range[0]);play(!playing);};
 $('#prev').onclick=()=>manual((Math.round(time/step)-1)*step);$('#next').onclick=()=>manual((Math.round(time/step)+1)*step);$('#seek').oninput=e=>manual(Number(e.target.value)*step);
 $$('[data-time]').forEach(b=>b.onclick=()=>{range=[0,duration];seek(Number(b.dataset.time));setShot(b.dataset.view||shot);});
 $$('[data-mode]').forEach(b=>b.onclick=()=>mode(b.dataset.mode));$$('[data-shot]').forEach(b=>b.onclick=()=>setShot(b.dataset.shot));$('#reverse').onclick=()=>{facingBack=!facingBack;$('#reverse').textContent=facingBack?'转到正面':'转到背面';setShot(shot);};
 $$('[data-part]').forEach(b=>b.onchange=()=>{garment.group.getObjectByName(b.dataset.part).visible=b.checked;dirty=true;});if($('#calfloop'))$('#calfloop').onclick=calf;$('#kick').onclick=kick;$('#turn').onclick=turn;$('#whole').onclick=full;
 addEventListener('keydown',e=>{if(e.code==='Space'&&!['INPUT','BUTTON','SELECT','A'].includes(e.target.tagName)){e.preventDefault();$('#play').click();}});
 controls.addEventListener('change',()=>{dirty=true;});document.addEventListener('visibilitychange',()=>{last=0;});
 function resize(){const W=canvas.clientWidth,H=canvas.clientHeight;if(!W||!H)return;renderer.setSize(W,H,false);camera.aspect=W/H;camera.updateProjectionMatrix();if(ready)setShot(shot,false);dirty=true;}
 resize();new ResizeObserver(resize).observe(canvas.parentNode);mode(params.get('mode')==='guide'?'guide':'nedo');const requestedFrame=Number(params.get('frame'));const selected=params.has('frame')&&Number.isInteger(requestedFrame)&&requestedFrame>=1&&requestedFrame<=frames?String((requestedFrame-1)*step):params.get('t');seek(selected!==null&&Number.isFinite(Number(selected))?Number(selected):0);setShot(['arms','legs','calf','leftShin','rightShin'].includes(params.get('shot'))?params.get('shot'):'full');$('#play').disabled=false;$('#loading').hidden=true;
 if(params.has('qa'))window.feitian={T,contact,actor,garment,bones,motion,step,frames,cache,targets,simulated,camera,controls,renderer,seek,mode,play,setShot,apply,scene,render:()=>renderer.render(scene,camera),get time(){return time;},get playing(){return playing;},get modeName(){return sim?'nedo':'guide';}};
 if(params.get('replay')==='calf')calf();else if(params.get('replay')==='kick')kick();else if(params.get('replay')==='turn')turn();else if(!params.has('qa')&&selected===null)play(true);
 if(!params.has('gather')&&contact){
  fetch('./skin-contact/evidence/readings.json').then(async res=>{
   if(!res.ok)throw Error('Missing skinned contact report');const doc=await res.json();
   if(doc.trackSha256!==contact.sha256||doc.baseSha256!==cache.sha256)throw Error('Stale skinned contact report');
   audit={frames:doc.frames};calfRows=new Map(doc.calves.map(r=>[r.t,r]));updateMeasurement();
   $('#result').textContent=doc.summary;$('#report').href='./skin-contact/evidence/index.html';$('#report').hidden=false;
  }).catch(()=>{$('#result').textContent='本次接触缓存尚无匹配的测量结果。';});
 }
 if(!contact){
 if(!params.has('gather'))fetch('./evidence/result.json').then(r=>r.ok?r.json():null).then(r=>{if(r){$('#result').textContent=r.text;$('#report').href=r.report;$('#report').hidden=false;}else $('#result').textContent='此版本未附测量摘要。';}).catch(()=>{$('#result').textContent='未读取到离线复测记录。';});
 if(!params.has('gather'))fetch('./calf-repair/verification/current-full.json').then(r=>r.ok?r.json():null).then(d=>{if(d?.sourceSha256?.['physics/positions.i16.bin']===cache.sha256){calfRows=new Map(d.rows.map(r=>[r.t,r]));updateMeasurement();}}).catch(()=>{});
 if(!params.has('gather'))fetch('./verification/contact.json').then(r=>r.ok?r.json():null).then(data=>{if(!data?.frames?.length)return;audit=data;updateMeasurement();const {ribbonArm,skirtThigh}=audit.summary.full;
 const shortcuts=[['最大绕臂角',ribbonArm.maxWindingTimeS,'arms']];if(skirtThigh.maxDepthMm>0)shortcuts.push(['最深裙腿穿入',skirtThigh.maxDepthTimeS,'legs']);for(const [label,t,view] of shortcuts){const b=document.createElement('button');b.textContent=label+' '+t.toFixed(2)+' s';b.onclick=()=>{mode(true);range=[0,duration];seek(t);setShot(view);};$('#cases').append(b);}
 }).catch(()=>{});
 }
 function frame(stamp){requestAnimationFrame(frame);if(document.hidden){last=0;return;}if(playing){const dt=last?Math.min((stamp-last)/1000,.25)*Number($('#speed').value):0;let t=time+dt;if(t>=range[1]){if($('#loop').checked)t=range[0]+(t-range[0])%(range[1]-range[0]);else{t=range[1];play(false);}}apply(t);last=stamp;}if(dirty){controls.update();renderer.render(scene,camera);dirty=false;}}
 requestAnimationFrame(frame);
}
start().catch(e=>{window.feitianError=String(e.stack||e);$('#loading').textContent='加载失败 · '+e.message;console.error(e);});
