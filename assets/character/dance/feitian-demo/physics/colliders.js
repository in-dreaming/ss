// Capsule dimensions are in fitted-world metres. Torso uses three overlapping columns to approximate the elliptical chest.
export function makeColliders(THREE,actor) {
 const b={},v=n=>b[n].getWorldPosition(new THREE.Vector3()),mix=(a,c,t)=>a.clone().lerp(c,t);
 actor.traverse(o=>{if(o.isBone)b[o.name]=o;});
 const names=['pelvis','spine_01','spine_03','spine_05','neck_01','clavicle_l','upperarm_l','lowerarm_l','hand_l','upperarm_r','lowerarm_r','hand_r','thigh_l','calf_l','foot_l','thigh_r','calf_r','foot_r'];
 for(const n of names)if(!b[n])throw Error('Capsule bone missing: '+n);
 return ()=>{
 const caps=[],push=(name,a,b,radius)=>caps.push({name,a:a.toArray(),b:b.toArray(),radius});
 const left=v('upperarm_l'),right=v('upperarm_r'),pelvis=v('pelvis'),neck=v('neck_01'),s3=v('spine_03'),s5=v('spine_05');
 const across=left.clone().sub(right).normalize(),up=neck.clone().sub(pelvis).normalize(),forward=new THREE.Vector3().crossVectors(across,up).normalize();
 const ctr=(p,x,z)=>p.clone().addScaledVector(across,x).addScaledVector(forward,z);
 for(const s of [-1,0,1]){
  push('chest'+s,ctr(s3,s*.052,.016),ctr(s5,s*.058,.024),s===0?.084:.078);
  push('hip'+s,ctr(pelvis,s*.061,.011),ctr(v('spine_01'),s*.050,.018),s===0?.096:.086);
 }
 for(const s of ['l','r']){
  const arm=v('upperarm_'+s),el=v('lowerarm_'+s),hand=v('hand_'+s),th=v('thigh_'+s),k=v('calf_'+s),f=v('foot_'+s);
  push(s+' upperarm',mix(arm,el,.10),mix(arm,el,.89),.045);
  push(s+' forearm',mix(el,hand,.08),mix(el,hand,.83),.034);
  push(s+' thigh',mix(th,k,.12),mix(th,k,.86),.072);
  push(s+' calf',mix(k,f,.15),mix(k,f,.76),.048);
 }
 return caps;
 };
}
export function capsuleDepth(x,y,z,c){const [ax,ay,az]=c.a,[bx,by,bz]=c.b,dx=bx-ax,dy=by-ay,dz=bz-az;
const h=Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy+(z-az)*dz)/Math.max(1e-12,dx*dx+dy*dy+dz*dz)));
return Math.max(0,c.radius-Math.hypot(x-(ax+h*dx),y-(ay+h*dy),z-(az+h*dz)));}
