import * as T from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {RoomEnvironment} from "three/addons/environments/RoomEnvironment.js";
const c=document.querySelector('canvas'), msg=document.querySelector('#message'),checks=[...document.querySelectorAll('[data-part]')];
async function show(){
 const renderer=new T.WebGLRenderer({canvas:c,antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.18;
 const scene=new T.Scene();scene.background=new T.Color(0xd5dbd7);const pm=new T.PMREMGenerator(renderer),room=new RoomEnvironment();scene.environment=pm.fromScene(room,.04).texture;room.dispose();pm.dispose();scene.add(new T.HemisphereLight(0xfffaec,0xaea7a0,1.6));
 const sun=new T.DirectionalLight(0xfff4df,2.3);sun.position.set(4,6,3);scene.add(sun);
 const {scene:model}=await new GLTFLoader().loadAsync('./feitian-garments.glb');scene.add(model);
 const names=checks.map(b=>model.getObjectByName(b.dataset.part));if(names.some(n=>!n?.isMesh))throw Error('样衣部件不完整');
 const bounds=new T.Box3().setFromObject(model),center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3()),s=Math.max(size.x,size.y,size.z);
 const cam=new T.PerspectiveCamera(32,1,s*.005,s*30),ctl=new OrbitControls(cam,c);ctl.minDistance=s*.32;ctl.maxDistance=s*5;ctl.target.copy(center);const draw=()=>renderer.render(scene,cam);ctl.addEventListener('change',draw);
 function look(back=false){const aspect=Math.max(.25,c.clientWidth/c.clientHeight);const fit=Math.max(size.y,(size.x+.3*size.z)/aspect);cam.position.copy(center).addScaledVector(new T.Vector3(back?-.18:.18,.08,back?-1:1).normalize(),fit/(2*Math.tan(16*Math.PI/180))*1.12);ctl.target.copy(center);ctl.update();draw();}
 function resize(){renderer.setSize(c.clientWidth,c.clientHeight,false);cam.aspect=c.clientWidth/c.clientHeight;cam.updateProjectionMatrix();draw();}new ResizeObserver(resize).observe(c);
 for(const [i,input] of checks.entries())input.addEventListener('change',()=>{names[i].visible=input.checked;draw()});document.querySelector('#front').onclick=()=>look();document.querySelector('#back').onclick=()=>look(true);resize();look();msg.textContent='4 个独立网格 · 7,696 个三角形。拖动旋转，滚轮或双指缩放。';c.dataset.loaded='true';
}
show().catch(e=>{msg.textContent='三维视图暂不可用。可在下方打开静态图或下载 GLB。';console.error(e);});
