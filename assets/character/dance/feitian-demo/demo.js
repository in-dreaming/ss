import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const params=new URLSearchParams(location.search), diagnostic=params.has('qa'), vec=()=>new T.Vector3();
// These fixed views target the mean of the old intersecting edges in each audit. Use the same point of view
// for old and repaired cloth, even when a repaired sample no longer intersects the skin.
const focusCases={
 band:{f:348,point:[1.083464,1.248833,.295585],direction:[.810335,.514496,-.280447],distance:1.1,shot:'bust',label:'转身 · 胸带与右上臂'},
 sleeve:{f:359,point:[1.197107,.816317,.281805],direction:[.645600,.157991,-.747154],distance:1.13,shot:'left',label:'落袖 · 左袖与左大腿'}
};
const labels={band:'胸带',leftSleeve:'左袖',rightSleeve:'右袖'};
async function load(){
  const [{loadFeitian},{createGarment},{loadClothCache}]=await Promise.all([import('./motion/player.js'),import('./garment/garment.mjs'),import('./physics/playback.js')]);
  const l=new GLTFLoader(), [character,dress,cache]=await Promise.all([l.loadAsync('../../body/metahuman_hanfu/hanfu-dancer.glb'),l.loadAsync('../../cloth/tang_dynasty_chest-high_hanfu.glb'),loadClothCache()]);
  const scene=new T.Scene(),actor=character.scene,fit=new T.Group(),canvas=$('canvas');scene.add(fit);fit.add(actor);
  fit.scale.setScalar(.9511874053791936);fit.position.set(-.00142,.003134,-.028837);scene.updateMatrixWorld(true);
  const garment=await createGarment(T,actor,dress.scene);scene.add(garment.group);
  const finish=await (await import('./contact-finish/contact.mjs')).createContactFinish(T,actor,garment);
  const requestedMode=params.get('mode');
  const hasRepair=(await fetch('./contact-repair/cache.json',{method:'HEAD'})).ok;
  const repair=hasRepair?await (await import('./contact-repair/playback.mjs')).loadContactRepair(garment):null;
  if(!repair){document.querySelector('[data-sim=repair]').disabled=true;if(requestedMode==='repaired')throw Error('修复缓存未就绪');}
  const motion=await loadFeitian(actor),duration=motion.duration,frames=motion.frameCount,step=duration/(frames-1);
  if(cache.frameCount!==frames||Math.abs(cache.duration-duration)>.04||cache.vertexCount!==garment.proxy.rest.length/3)throw Error('动作、服装与布料缓存版本不匹配');
  const targets=new Float32Array(garment.proxy.rest.length),simulated=new Float32Array(targets.length),bones=new Map();
  actor.traverse(o=>{if(o.isBone)bones.set(o.name,o);if(o.isSkinnedMesh)o.frustumCulled=false;});
  garment.group.traverse(o=>{if(o.isMesh)o.frustumCulled=false;});
  const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'});renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));
  renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=.99;scene.background=new T.Color(0xd8ded3);scene.fog=new T.FogExp2(0xd8ded3,.068);
  const pm=new T.PMREMGenerator(renderer),rm=new RoomEnvironment(),env=pm.fromScene(rm,.045);scene.environment=env.texture;scene.environmentIntensity=.29;rm.dispose();pm.dispose();
  scene.add(new T.HemisphereLight(0xfff6e7,0xc1b5a0,1.0));
  for(const [x,y,z,c,w] of [[-3,5,4,0xffe7d0,2.1],[3,3,-4,0xffe7c8,1.85],[2,1,3,0xe5f1ff,.6]]){const lt=new T.DirectionalLight(c,w);lt.position.set(x,y,z);scene.add(lt);}
  const floor=new T.Mesh(new T.PlaneGeometry(200,200),new T.MeshStandardMaterial({color:0xc1c9b9,roughness:1}));floor.rotation.x=-Math.PI/2;floor.position.y=-.016;scene.add(floor);
  const grid=new T.GridHelper(24,48,0x98a99b,0xa6b6a6);grid.position.y=-.014;grid.material.transparent=true;grid.material.opacity=.34;scene.add(grid);
  const shad=new T.CanvasTexture((()=>{const c=document.createElement('canvas');c.width=c.height=128;const ctx=c.getContext('2d'),g=ctx.createRadialGradient(64,64,0,64,64,64);g.addColorStop(0,'rgba(39,49,36,.30)');g.addColorStop(.5,'rgba(39,49,36,.13)');g.addColorStop(1,'rgba(39,49,36,0)');ctx.fillStyle=g;ctx.fillRect(0,0,128,128);return c;})());
  const groundShadow=new T.Mesh(new T.PlaneGeometry(.98,.65),new T.MeshBasicMaterial({map:shad,transparent:true,depthWrite:false}));groundShadow.rotation.x=-Math.PI/2;scene.add(groundShadow);
  const camera=new T.PerspectiveCamera(32,1,.025,110),orbit=new OrbitControls(camera,canvas);orbit.enablePan=false;orbit.minDistance=.32;orbit.maxDistance=7;orbit.maxPolarAngle=Math.PI*.82;
  const mat=new T.PointsMaterial({color:0xe24328,size:.009,depthTest:false,depthWrite:false,transparent:true,opacity:.93});
  const marks=new T.Points(new T.BufferGeometry(),mat);marks.renderOrder=9;marks.frustumCulled=false;scene.add(marks);marks.visible=false;
  let time=0,playing=false,last=0,sim=true,polish=false,repaired=false,shot='full',follow=vec(),initialized=false,events=[],audit=null,rawAudit=null,polishedAudit=null,rawEdges=null,finishedEdges=null,repairAudit=null,repairEdges=null,spotChecks=null,edges=null,needRender=true;
  const setButtons=(s,key,val)=>$$(s).forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[key]===val)));
  let focusOffset=null,focusView=null;
  const bonePos=n=>bones.get(n).getWorldPosition(vec());
  function target(){
    const p=bonePos('pelvis');if(focusOffset)return p.add(focusOffset);if(shot==='full')return p.setY(1.00+Math.max(-.09,Math.min(.09,(p.y-.85)*.23)));
    if(shot==='bust')return bonePos('spine_05').lerp(bonePos('spine_03'),.32);
    const side=shot==='left'?'l':'r';return bonePos('lowerarm_'+side).lerp(bonePos('hand_'+side),.46);
  }
  function setShot(s,reset=false,holdFocus=false){if(!holdFocus){focusOffset=null;focusView=null;}shot=s;syncOverlay();setButtons('[data-shot]','shot',s);const aim=target();
    const dir=initialized?camera.position.clone().sub(orbit.target).normalize():new T.Vector3(.22,.10,1).normalize();
    if(reset){const lateral=bonePos('upperarm_l').sub(bonePos('upperarm_r'));lateral.y=0;lateral.normalize();const facing=lateral.clone().cross(new T.Vector3(0,1,0));dir.copy(facing).addScaledVector(lateral,.36);dir.y=.12;dir.normalize();}let dist=s==='full'?Math.max(4.35,3.15/camera.aspect):s==='bust'?1.74:1.52;
    if(focusView){dist=focusView.distance;if(reset)dir.fromArray(focusView.direction).normalize();}
    orbit.target.copy(aim);camera.position.copy(aim).addScaledVector(dir,dist);follow.copy(aim);orbit.update();initialized=true;needRender=true;
  }
  // Optional inspection overlay reads the same live position buffer as the textured
  // garment. It only adds a translucent draw call, even for panels hidden by the skirt.
  let overlayReady=null,overlayActive=false;const overlayGroup=new T.Group();scene.add(overlayGroup);
  function syncOverlay(){const k={bust:1,left:2,right:3}[shot];for(const m of overlayGroup.children)m.visible=overlayActive&&(!k||k===m.userData.region);needRender=true;}
  async function regionOverlay(on){
    overlayActive=!!on;$('#showregion').checked=overlayActive;
    if(on&&!overlayReady)overlayReady=(async()=>{
      const [map,buf]=await Promise.all([fetch('./garment/transfer.json').then(r=>r.json()),fetch('./garment/transfer.bin').then(r=>r.arrayBuffer())]);
      for(const src of garment.group.children){const d=map[src.name],tag=new Uint8Array(buf,d.audit,d.n),ix=src.geometry.index.array,faces=[[],[],[],[]];
        for(let i=0;i<ix.length;i+=3){const k=tag[ix[i]];if(k&&tag[ix[i+1]]===k&&tag[ix[i+2]]===k)faces[k].push(ix[i],ix[i+1],ix[i+2]);}
        for(const k of [1,2,3])if(faces[k].length){const geo=new T.BufferGeometry();geo.setAttribute('position',src.geometry.attributes.position);geo.setIndex(faces[k]);const mat=new T.MeshBasicMaterial({color:[0,0xf4ac21,0xbd40d8,0x22bca1][k],transparent:true,opacity:.32,side:T.DoubleSide,depthTest:false,depthWrite:false,forceSinglePass:true});const m=new T.Mesh(geo,mat);
          m.userData.region=k;m.renderOrder=8;m.matrixAutoUpdate=false;m.matrix.copy(src.matrixWorld);m.frustumCulled=false;overlayGroup.add(m);}
      }
    })();if(overlayReady)await overlayReady;syncOverlay();
  }
  function updateMarks(){
    marks.visible=false;if(!audit)return;
    const status=$('#framecontact');if(!sim){status.textContent='当前显示仅骨骼驱动。上表为 NeDO 缓存的测量。';return;}
    const f=time/step,near=Math.round(f),offKey=Math.abs(f-near)>.00001;
    const which=repaired?'repaired':polish?'finished':'raw',spot=spotChecks?.[which]?.find(v=>Math.abs(v.frame-f)<1e-6);
    const row=audit.frames[near],edge=spot?.regions??edges?.frames?.[near];
    if(spot)status.textContent='此时刻实测 · '+Object.keys(labels).map(k=>labels[k]+' '+spot.regions[k].sampleDepthMm.toFixed(1)).join(' / ')+' mm';
    else if(row?.f===near)status.textContent=(offKey?'最近动作帧的采样深度 · ':'本帧最大深度 · ')+Object.keys(labels).map(k=>labels[k]+' '+row.regions[k].maxMm.toFixed(1)).join(' / ')+' mm';
    else status.textContent='当前时刻未取样。';
    if(edge)status.textContent+='。相交衣边（胸 / 左 / 右） '+Object.keys(labels).map(k=>edge[k].crossingEdges).join(' / ');
    if(!$('#heat').checked)return;
    if(!row||row.f!==Math.round(time/step))return;
    const depthPoints=spot?Object.keys(labels).flatMap(k=>spot.regions[k].point??[]):(row.points||[]);
    const pts=[...depthPoints,...(edge?Object.keys(labels).flatMap(k=>edge[k].crossingPoints||[]):[])];if(!pts.length)return;
    marks.geometry.setAttribute('position',new T.Float32BufferAttribute(pts,3));marks.visible=true;
  }
  function apply(t,withUi=true){
    time=Math.max(0,Math.min(duration,t));motion.apply(time);actor.updateWorldMatrix(true,true);
    garment.sampleTargets(targets);if(sim){cache.apply(time,targets,simulated);garment.apply(targets,simulated);if(polish)finish.apply();if(repaired)repair.apply(time);}else garment.apply(targets,targets);
    if(!withUi)return;
    const pelvis=bonePos('pelvis');groundShadow.position.set(pelvis.x,-.012,pelvis.z);
    if(initialized){const p=target(),delta=p.clone().sub(follow);camera.position.add(delta);orbit.target.add(delta);follow.copy(p);}
    $('#seek').value=String(Math.round(time/step));$('#clock').value=time.toFixed(2)+' / '+duration.toFixed(2)+' 秒';$('#frame').textContent='第 '+(Math.round(time/step)+1)+' / '+frames+' 帧';updateMarks();needRender=true;
  }
  function focusCase(key,seconds=null){const a=focusCases[key];if(!a)return;seek(seconds??a.f*step);focusView=a;focusOffset=new T.Vector3(...a.point).sub(bonePos('pelvis'));setShot(a.shot,true,true);}
  function play(p){playing=p;$('#play').textContent=p?'暂停':'播放';last=0;}
  function seek(t){play(false);apply(t);}
  function mode(s){
    if(s==='repaired'&&!repair)throw Error('修复缓存未加载');
    sim=s!==false;repaired=s==='repaired';polish=repaired||s==='finished';audit=repaired?repairAudit:polish?polishedAudit:rawAudit;edges=repaired?repairEdges:polish?finishedEdges:rawEdges;
    setButtons('[data-sim]','sim',repaired?'repair':polish?'finish':sim?'yes':'no');$('#mode').textContent=(repaired?'NeDO + 接触修复':polish?'旧防穿修正':sim?'原始 NeDO':'仅骨骼驱动')+' · 全身未遮罩';showAudit();apply(time);
  }
  function showAudit(){
    if(!audit){$('#rows').replaceChildren();$('#heatlabel').hidden=true;$('#framecontact').textContent='';$('#auditsum').textContent='此模式尚无离线测量。';return;}$('#auditsum').textContent='已测 '+audit.frames.length+' 帧。各部位数字为采样点进入身体后的最大深度；点击跳到对应帧。';
    $('#rows').replaceChildren();for(const [k,n] of Object.entries(labels)){const r=audit.regions[k],b=document.createElement('button'),m=document.createElement('strong'),st=document.createElement('span');m.textContent=n+'  '+r.maxMm.toFixed(1)+' mm';st.textContent=(r.frame*step).toFixed(2)+' s ↗';b.append(m,st);b.onclick=()=>{mode(repaired?'repaired':polish?'finished':true);seek(r.frame*step);setShot(k==='band'?'bust':k==='leftSleeve'?'left':'right');$('#heat').checked=true;updateMarks();};$('#rows').append(b);}$('#heatlabel').hidden=false;
  }
  function addEvents(){const el=$('#events');el.replaceChildren();for(const e of events){const b=document.createElement('button'),s=document.createElement('span');b.textContent=e.label;s.textContent=e.time.toFixed(2)+' s ↗';b.append(s);b.onclick=()=>{seek(e.time);setShot('full',true);};el.append(b);}for(const [k,a] of Object.entries(focusCases)){const b=document.createElement('button'),s=document.createElement('span');b.textContent=a.label;s.textContent=(a.f*step).toFixed(2)+' s ↗';b.onclick=()=>focusCase(k);el.append(b);}}
  $('#play').disabled=false;$('#seek').max=String(frames-1);$('#play').onclick=()=>{if(!playing&&time>=duration)seek(0);play(!playing);};
  $('#seek').oninput=e=>seek(+e.target.value*step);$('#prev').onclick=()=>seek((Math.round(time/step)-1)*step);$('#next').onclick=()=>seek((Math.round(time/step)+1)*step);
  $$('[data-sim]').forEach(b=>b.onclick=()=>mode(b.dataset.sim==='repair'?'repaired':b.dataset.sim==='finish'?'finished':b.dataset.sim==='yes'));$$('[data-shot]').forEach(b=>b.onclick=()=>setShot(b.dataset.shot));$('#showregion').onchange=e=>regionOverlay(e.target.checked);$('#heat').onchange=()=>{updateMarks();needRender=true;};
  window.addEventListener('keydown',e=>{if(e.code==='Space'&&!['BUTTON','INPUT','SELECT'].includes(e.target.tagName)){e.preventDefault();$('#play').click();}});
  orbit.addEventListener('change',()=>{needRender=true;});document.addEventListener('visibilitychange',()=>{last=0;});
  const resize=()=>{const W=canvas.clientWidth,H=canvas.clientHeight;if(!W||!H)return;renderer.setSize(W,H,false);camera.aspect=W/H;camera.updateProjectionMatrix();if(initialized)setShot(shot,false,true);needRender=true;};resize();new ResizeObserver(resize).observe(canvas.parentNode);
  const fetchJson=async href=>{const r=await fetch(href);if(!r.ok)throw Error(r.status);return r.json();};
  events=(await fetchJson('./motion/events.json')).events;addEvents();if(!params.has('gather')){[rawAudit,polishedAudit,rawEdges,finishedEdges,repairAudit,repairEdges,spotChecks]=await Promise.all(['contact','finished-contact','edge-intersections','finished-edges','repair/contact','repair/edges','repair/spot-frames'].map(n=>fetchJson('./verification/'+n+'.json').catch(()=>null)));}
  mode(requestedMode==='repaired'?'repaired':requestedMode==='raw'?true:requestedMode==='guide'?false:(requestedMode==='finished'||params.get('finish')==='1')?'finished':(repair&&!params.has('gather')?'repaired':true));setShot('full',true);$('#loading').hidden=true;
  if(diagnostic)window.feitian={T,actor,garment,bones,motion,step,frames,cache,targets,simulated,seek,mode,play,setShot,focusCase,regionOverlay,apply,scene,finish,repair,get modeName(){return repaired?'repaired':polish?'finished':sim?'raw':'guide';},get time(){return time;},get playing(){return playing;},get shot(){return shot;},render(){renderer.render(scene,camera);}};
  const selectedT=params.get('t'),requested=Number(selectedT);if(selectedT!==null&&Number.isFinite(requested))seek(requested);
  if(['full','bust','left','right'].includes(params.get('shot')))setShot(params.get('shot'),true);else if(selectedT!==null)setShot('full',true);
  if(Object.hasOwn(focusCases,params.get('focus')))focusCase(params.get('focus'),selectedT!==null&&Number.isFinite(requested)?requested:null);
  if(params.get('overlay')==='1')await regionOverlay(true);
  if(params.get('marks')==='1'&&audit){$('#heat').checked=true;updateMarks();}if(!diagnostic&&selectedT===null&&!Object.hasOwn(focusCases,params.get('focus')))play(true);
  function tick(stamp){requestAnimationFrame(tick);if(document.hidden){last=0;return;}if(playing){
    const dt=last?Math.min((stamp-last)/1000,.25)*Number($('#speed').value):0;let t=time+dt;
    if(t>=duration){if($('#loop').checked)t%=duration;else{t=duration;play(false);}}apply(t);last=stamp;}
    if(needRender){orbit.update();renderer.render(scene,camera);needRender=false;}
  }requestAnimationFrame(tick);
}
load().catch(e=>{$('#loading').textContent='加载失败 · '+e.message;window.feitianError=String(e.stack||e);console.error(e);});
