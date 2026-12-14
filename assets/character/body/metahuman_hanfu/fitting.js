import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {garmentMask} from './garment-mask.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

const msg = document.querySelector('#status');
const v=()=>new T.Vector3(), xyz=(p)=>p.toArray().map(n=>+n.toFixed(6));
function vertices(m) {
  const a=m.geometry.attributes.position, p=v(), out=[];
  for(let j=0;j<a.count;j++) out.push(m.getVertexPosition(j,p).applyMatrix4(m.matrixWorld).clone());
  return out;
}
// Separate the torso cross section from the left and right arms, joining UV seams.
function chestSection(meshes,height) {
  const nodes=new Map(), key=p=>p.map(n=>Math.round(n*100000)).join(',');
  const add=(p,q)=>{const k=key(p);let n=nodes.get(k);if(!n){n={p,edges:new Set()};nodes.set(k,n);}n.edges.add(key(q));};
  for (const m of meshes) {
    const ps=vertices(m), ind=m.geometry.index?.array, count=ind?.length||ps.length;
    for(let j=0;j<count;j+=3){
      const a=ps[ind?ind[j]:j], b=ps[ind?ind[j+1]:j+1], c=ps[ind?ind[j+2]:j+2];
      if(Math.min(a.y,b.y,c.y)>height||Math.max(a.y,b.y,c.y)<=height)continue;
      const pts=[];
      for(const [u,w] of [[a,b],[b,c],[c,a]])if((u.y>height)!==(w.y>height)){
        const t=(height-u.y)/(w.y-u.y);pts.push([u.x+(w.x-u.x)*t,u.z+(w.z-u.z)*t]);
      }
      if(pts.length===2){add(pts[0],pts[1]);add(pts[1],pts[0]);}
    }
  }
  const seen=new Set(),groups=[];
  for(const k of nodes.keys()){
    if(seen.has(k))continue;const queue=[k],lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];seen.add(k);
    while(queue.length){const n=nodes.get(queue.pop());for(let i=0;i<2;i++){lo[i]=Math.min(lo[i],n.p[i]);hi[i]=Math.max(hi[i],n.p[i]);}
      for(const next of n.edges)if(!seen.has(next)){seen.add(next);queue.push(next);}}
    if(lo[0]<0 && hi[0]>0)groups.push({lo,hi,w:hi[0]-lo[0],d:hi[1]-lo[1]});
  }
  return groups.sort((a,b)=>b.w*b.d-a.w*a.d)[0];
}
async function run(){
  const l=new GLTFLoader(), [a,g]=await Promise.all([l.loadAsync('./hanfu-dancer.glb'),l.loadAsync('../../cloth/tang_dynasty_chest-high_hanfu.glb')]);
  const scene=new T.Scene(),actor=a.scene,cloth=g.scene,rig=new T.Group();scene.add(rig,cloth);rig.add(actor);
  const bone=new Map(),meshes=[];
  actor.traverse(o=>{if(o.isBone)bone.set(o.name.toLowerCase(),o);if(o.isMesh)meshes.push(o);});
  const find=k=>bone.get(k)||[...bone.values()].find(b=>b.name.toLowerCase().endsWith(':'+k));
  const pos=(o)=>o.getWorldPosition(v());
  const refresh=()=>{scene.updateMatrixWorld(true);};
  refresh();const body=meshes.filter(m=>/body/i.test(m.name+' '+m.material?.name)&&m.isSkinnedMesh);
  if(!body.length)throw Error('找不到身体蒙皮');
  const hi=new T.Box3();for(const m of body)for(const p of vertices(m))hi.expandByPoint(p);
  const arms=['l','r'].map(s=>[find('upperarm_'+s), find('lowerarm_'+s),find('hand_'+s)]);
  if(arms.flat().some(b=>!b))throw Error('找不到手臂骨骼');
  const sh=arms.reduce((sum,[b])=>sum+pos(b).y,0)/2;
  // Fit the independently authored garment at its shoulder landmark, keeping uniform actor scale.
  rig.scale.setScalar(1.325/(sh-hi.min.y));rig.position.y=-hi.min.y*rig.scale.y;refresh();
  const h=1.24,band=chestSection(body,h);
  if(!band) throw Error('无法计算胸口截面');
  rig.position.x=-.0014-(band.lo[0]+band.hi[0])/2;
  rig.position.z=-.01495-(band.lo[1]+band.hi[1])/2; refresh();
  cloth.scale.setScalar(.001);cloth.traverse(o=>{if(!o.isMesh)return;for(const m of Array.isArray(o.material)?o.material:[o.material]){m.alphaTest=.32;m.transparent=false;m.depthWrite=true;}});
  const aim=(b,child,to)=>{
    refresh();const p=pos(b),u=pos(child).sub(p).normalize(),w=to.clone().sub(p).normalize();
    const delta=new T.Quaternion().setFromUnitVectors(u,w), world=b.getWorldQuaternion(new T.Quaternion()).premultiply(delta);
    b.quaternion.copy(b.parent.getWorldQuaternion(new T.Quaternion()).invert().multiply(world));refresh();
  };
  function sample(m){const i=Math.max(1,Math.floor(m.geometry.attributes.position.count/170)),a=[],p=v();for(let j=0;j<m.geometry.attributes.position.count;j+=i)a.push(m.getVertexPosition(j,p).applyMatrix4(m.matrixWorld).clone());return a;}
  const snapshots=()=>meshes.map(sample), difference=(before,after)=>after.map((pts,i)=>({mesh:meshes[i].name,material:meshes[i].material.name,maxMetres:+Math.max(...pts.map((p,j)=>p.distanceTo(before[i][j]))).toFixed(6)}));
  const bind=snapshots(),armRest=arms.flatMap(bs=>bs.slice(0,2)).map(b=>[b,b.quaternion.clone()]);
  for(const [upper,elbow,wrist] of arms){const s=Math.sign(pos(upper).x);aim(upper,elbow,new T.Vector3(s*.205,1.05,-.006));aim(elbow,wrist,new T.Vector3(s*.239,.82,.025));}
  const armFit=armRest.map(([b])=>[b,b.quaternion.clone()]);
  const draped=snapshots(),head=find('head');if(!head)throw Error('找不到头骨');
  const neutral=head.quaternion.clone(),look=(rad)=>{
    head.quaternion.copy(neutral);refresh();
    const q=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),rad).multiply(head.getWorldQuaternion(new T.Quaternion()));
    head.quaternion.copy(head.parent.getWorldQuaternion(new T.Quaternion()).invert().multiply(q));refresh();
  };
  look(.33);const turn=difference(draped,snapshots());look(0);
  const mask=garmentMask(cloth,meshes,new T.Vector3(-.0014,h,-.01495));mask.apply(true);
  const report={file:'hanfu-dancer.glb',bodyParts:body.map(o=>o.name),bones:bone.size,skinnedMeshes:meshes.filter(o=>o.isSkinnedMesh).length,meshCount:meshes.length,
    fittingActorScale:rig.scale.x,fittingActorOffset:xyz(rig.position),fittingArmLocalRotations:Object.fromEntries(arms.flatMap(bs=>bs.slice(0,2)).map(b=>[b.name,b.quaternion.toArray()])),
    torsoAtBelt:{height:h,width:band.w,depth:band.d},referenceBand:{width:.296,depth:.1795},previewCoverageMask:mask.counts,armTest:difference(bind,draped),headTurnTest:turn};
  
  const canvas=document.querySelector('canvas'),renderer=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(Math.min(2,Math.max(1.55,devicePixelRatio)));
  renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=.91;renderer.setScissorTest(true);
  scene.background=new T.Color(0xd5dad1);const pmrem=new T.PMREMGenerator(renderer),room=new RoomEnvironment(),env=pmrem.fromScene(room,.035);scene.environment=env.texture;scene.environmentIntensity=.29;room.dispose();pmrem.dispose();
  scene.add(new T.HemisphereLight(0xfff7e8,0xb8b6a5,.83));
  for(const [x,y,z,c,p] of [[-2,3,2,0xffecda,1.8],[2,2,-2,0xfff1d8,1.45],[2,1,3,0xe3f1ff,.53]]){const d=new T.DirectionalLight(c,p);d.position.set(x,y,z);scene.add(d);}
  const ground=new T.Mesh(new T.CircleGeometry(4,96),new T.MeshStandardMaterial({color:0xc7cdc1,roughness:.99}));ground.rotation.x=-Math.PI/2;ground.position.y=-.012;scene.add(ground);
  function pose(mode){look(mode ? .33 : 0);}
  let view='front';
  const views={front:[.11,.38],side:[.99,1.30],back:[3.04,2.80]};
  function draw(){
    const W=canvas.clientWidth,H=canvas.clientHeight;if(W<1||H<1)return;renderer.setSize(W,H,false);
    const L=Math.round(W*.47),headY=pos(head).y;
    for(let i=0;i<2;i++){
      const w=i?W-L:L,angle=views[view][i],t=i?headY+.042:.85;
      const frame=i?.53:1.89,aspect=w/H,hh=Math.max(frame, (i?.35:1.05)/aspect),hw=hh*aspect;
      const cam=new T.OrthographicCamera(-hw/2,hw/2,hh/2,-hh/2,.01,20);
      cam.position.set(Math.sin(angle)*4,t+(i?.03:.08),Math.cos(angle)*4);cam.lookAt(0,t,i?pos(head).z:0);
      renderer.setViewport(i?L:0,0,w,H);renderer.setScissor(i?L:0,0,w,H);renderer.render(scene,cam);
    }
  }
  for(const b of document.querySelectorAll('[data-view]'))b.addEventListener('click',()=>{view=b.dataset.view;document.querySelectorAll('[data-view]').forEach(c=>c.setAttribute('aria-pressed',String(c===b)));draw();});
  const button=document.querySelector('#head');button.onclick=()=>{const yes=button.getAttribute('aria-pressed')!=='true';button.setAttribute('aria-pressed',String(yes));pose(yes);draw();};
  const maskButton=document.querySelector('#mask');maskButton.onclick=()=>{const yes=maskButton.getAttribute('aria-pressed')!=='true';maskButton.setAttribute('aria-pressed',String(yes));mask.apply(!yes);draw();};
  const actorButton=document.querySelector('#actor');actorButton.onclick=()=>{const only=actorButton.getAttribute('aria-pressed')!=='true';
    actorButton.setAttribute('aria-pressed',String(only));maskButton.disabled=only;cloth.visible=!only;
    (only?armRest:armFit).forEach(([b,q])=>b.quaternion.copy(q));refresh();mask.apply(!only&&maskButton.getAttribute('aria-pressed')!=='true');
    msg.textContent=only?'已显示完整角色与原始手臂姿态。再次点「仅看角色」可返回静态试装。':'静态试装默认隐藏衣下皮肤。点「检查穿插」可显示完整女体，查看裙子的实际贴合。';draw();};
  new ResizeObserver(draw).observe(canvas.parentElement);draw();window.fitReport=report;
  msg.textContent='静态试装默认隐藏衣下皮肤。点「检查穿插」可显示完整女体，查看裙子的实际贴合。';
}
run().catch(e=>{msg.textContent='载入失败 · '+e.message;window.fitError=String(e.stack||e);console.error(e);});

