const url=name=>new URL(name,import.meta.url);
async function resource(name,json=false){
 const u=url(name); if(u.protocol==='file:' && typeof process!=='undefined' && process.versions?.node){
   const {readFile}=await import('node:fs/promises'), b=await readFile(u);
   return json?JSON.parse(b.toString()):b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
 }
 const r=await fetch(u);if(!r.ok)throw Error('Cannot load garment '+name+' ('+r.status+')');return json?r.json():r.arrayBuffer();
}
const auditNames=['band','leftSleeve','rightSleeve'];

// actor is a loaded Aera scene in the fitting coordinate system (Y up and metres).
// clothScene can be null for baking and the high-resolution asset is then never fetched.
export async function createGarment(T,actor,clothScene=null,{loadHighRes=Boolean(clothScene)}={}){
 const [s,map,packed]=await Promise.all([resource('proxy.json',true),loadHighRes?resource('transfer.json',true):null,loadHighRes?resource('transfer.bin'):null]);
 const bonesByName=new Map();actor.traverse(o=>{if(o.isBone)bonesByName.set(o.name,o);});
 const actual=s.bones.map(k=>bonesByName.get(k)); if(actual.slice(0,-2).some(x=>!x))throw Error('Aera skeleton missing required garment joints');
 const saved=[];for(const [k,q] of Object.entries(s.fit)){const b=bonesByName.get(k);saved.push([b,b.quaternion.clone()]);b.quaternion.fromArray(q);}
 actor.updateWorldMatrix(true,true);
 const inverses=actual.map(b=>b?.matrixWorld.clone().invert());
 const jointMatrices=s.bones.map(()=>new T.Matrix4()), palette=new Float64Array(16*s.bones.length);
 const pelvis=actual[0];
 // Use a body forward vector (not the long axis of the pelvis joint, which can point vertically).
 const localForward=new T.Vector3(0,0,1).transformDirection(inverses[0]);
 for(const [b,q] of saved)b.quaternion.copy(q);actor.updateWorldMatrix(true,true);
 const temp=new T.Vector3(),btmp=new T.Vector3(),axis=new T.Vector3(0,1,0);
 const scarfAnchors=[new T.Vector3(.226,.966,.022),new T.Vector3(-.226,.966,.022)];
 function paletteNow(){
  actor.updateWorldMatrix(true,true);
  for(let i=0;i<actual.length-2;i++)jointMatrices[i].multiplyMatrices(actual[i].matrixWorld,inverses[i]);
  temp.copy(localForward).transformDirection(pelvis.matrixWorld);const yaw=Math.atan2(temp.x,temp.z);
  for(let side=0;side<2;side++){
   const m=jointMatrices[14+side];m.makeRotationAxis(axis,yaw);temp.copy(scarfAnchors[side]).applyMatrix4(jointMatrices[side?9:6]);
   btmp.copy(scarfAnchors[side]).applyMatrix4(m);temp.sub(btmp);m.setPosition(temp);
  }
  for(let i=0;i<jointMatrices.length;i++)jointMatrices[i].toArray(palette,i*16);
 }
 const proxy={rest:new Float32Array(s.rest),indices:new Uint32Array(s.indices),pins:new Uint8Array(s.pins),regions:s.regions,sections:s.sections,
    joints:new Uint8Array(s.joints),weights:new Uint8Array(s.weights)};
 function skin(p,idx,wt,out,n0=null,nd=null,nears=null,pw=null,delta=null,gain=null,skip=null){
  for(let i=0,k=0,h=0;k<p.length;i++,k+=3,h+=4){
   if(skip && skip[i])continue;
   const x=p[k],y=p[k+1],z=p[k+2];let X=0,Y=0,Z=0,nx=0,ny=0,nz=0;const u=n0?n0[k]:0,v=n0?n0[k+1]:0,w=n0?n0[k+2]:0;
   for(let j=0;j<4;j++){
    const f=wt[h+j];if(!f)break;const b=16*idx[h+j],m=palette;
    X+=f*(m[b]*x+m[b+4]*y+m[b+8]*z+m[b+12]);Y+=f*(m[b+1]*x+m[b+5]*y+m[b+9]*z+m[b+13]);Z+=f*(m[b+2]*x+m[b+6]*y+m[b+10]*z+m[b+14]);
    if(n0){nx+=f*(m[b]*u+m[b+4]*v+m[b+8]*w);ny+=f*(m[b+1]*u+m[b+5]*v+m[b+9]*w);nz+=f*(m[b+2]*u+m[b+6]*v+m[b+10]*w);}
   }
   if(n0){const len=1/(Math.hypot(nx,ny,nz)||1);nd[k]=nx*len;nd[k+1]=ny*len;nd[k+2]=nz*len;}
   if(delta){let dx=0,dy=0,dz=0;for(let j=0;j<4;j++){const o=3*nears[h+j],f=pw[h+j];dx+=delta[o]*f;dy+=delta[o+1]*f;dz+=delta[o+2]*f;}const f=gain[i]/255;X+=dx*f;Y+=dy*f;Z+=dz*f;}
   out[k]=X/255;out[k+1]=Y/255;out[k+2]=Z/255;
  }
 }
 function sampleTargets(out=new Float32Array(proxy.rest.length)){paletteNow();skin(proxy.rest,proxy.joints,proxy.weights,out);return out;}
 // For the skirt keep the same material patch (ring and angular column) even when
 // both legs separate. Transport pleat offsets and normals in that moving patch frame.
 const sk0=s.sections.skirt[0],cols=28,rows=10;
 function cageFrames(positions,out=new Float32Array(rows*cols*9)){
  for(let i=0;i<rows*cols;i++){
   const j=sk0+i,next=sk0+Math.floor(i/cols)*cols+(i+1)%cols, A=j*3,B=next*3,C=(j+cols)*3,D=(next+cols)*3;
   let tx=positions[B]-positions[A]+positions[D]-positions[C],ty=positions[B+1]-positions[A+1]+positions[D+1]-positions[C+1],tz=positions[B+2]-positions[A+2]+positions[D+2]-positions[C+2];
   const hx=positions[C]-positions[A]+positions[D]-positions[B],hy=positions[C+1]-positions[A+1]+positions[D+1]-positions[B+1],hz=positions[C+2]-positions[A+2]+positions[D+2]-positions[B+2];let il=1/(Math.hypot(tx,ty,tz)||1);tx*=il;ty*=il;tz*=il;
   let nx=hy*tz-hz*ty,ny=hz*tx-hx*tz,nz=hx*ty-hy*tx;il=1/(Math.hypot(nx,ny,nz)||1);nx*=il;ny*=il;nz*=il;
   const o=9*i;out[o]=tx;out[o+1]=ty;out[o+2]=tz;out[o+3]=ty*nz-tz*ny;out[o+4]=tz*nx-tx*nz;out[o+5]=tx*ny-ty*nx;out[o+6]=nx;out[o+7]=ny;out[o+8]=nz;
  }return out;
 }
 const cageRest=cageFrames(proxy.rest),cageNow=new Float32Array(cageRest.length),cageAllowance=new Float32Array(rows*cols);
 function onCage(a,ps,frame,init){
  const dest=a.pos.array,norm=a.nor.array;
  for(let i=0,k=0,h=0;i<a.n;i++,k+=3,h+=4){if(!a.cage[i])continue;
   let X=0,Y=0,Z=0;for(let j=0;j<4;j++){const b=a.near[h+j]*3,w=a.pw[h+j]/255;X+=w*ps[b];Y+=w*ps[b+1];Z+=w*ps[b+2];}
   const cell=a.near[h]-sk0,o=cell*9;
   if(init){
    const dx=a.rest[k]-X,dy=a.rest[k+1]-Y,dz=a.rest[k+2]-Z;
    for(let j=0;j<3;j++){const v=o+3*j;a.fold[k+j]=dx*frame[v]+dy*frame[v+1]+dz*frame[v+2];a.localNormal[k+j]=a.n0[k]*frame[v]+a.n0[k+1]*frame[v+1]+a.n0[k+2]*frame[v+2];}
   }else{
    const a0=a.fold[k],a1=a.fold[k+1],a2=Math.max(a.fold[k+2],Math.min(-.010,a.fold[k+2]+cageAllowance[cell]));
    dest[k]=X+a0*frame[o]+a1*frame[o+3]+a2*frame[o+6];dest[k+1]=Y+a0*frame[o+1]+a1*frame[o+4]+a2*frame[o+7];dest[k+2]=Z+a0*frame[o+2]+a1*frame[o+5]+a2*frame[o+8];
    const n0=a.localNormal[k],n1=a.localNormal[k+1],n2=a.localNormal[k+2];
    norm[k]=n0*frame[o]+n1*frame[o+3]+n2*frame[o+6];norm[k+1]=n0*frame[o+1]+n1*frame[o+4]+n2*frame[o+7];norm[k+2]=n0*frame[o+2]+n1*frame[o+5]+n2*frame[o+8];
   }
  }
 }
 const group=new T.Group();group.name='Hanfu_FeiTian';const parts=[];
 const records=[[],[],[]],unique=[new Set(),new Set(),new Set()];
 if(loadHighRes){
  if(!clothScene)throw Error('Pass the source cloth scene to createGarment');
  clothScene.updateWorldMatrix(true,true);clothScene.traverse(src=>{
   if(!src.isMesh)return;
   const id=src.name,info=map[id];if(!info||src.geometry.attributes.position.count!==info.n)throw Error('Unrecognized hanfu mesh '+id+' '+src.geometry.attributes.position.count);
   const geom=src.geometry.clone(),m=new T.Mesh(geom,src.material);m.name=id;m.frustumCulled=false;
   for(const mat of Array.isArray(src.material)?src.material:[src.material]){mat.transparent=false;mat.alphaTest=.32;mat.depthWrite=true;}
   // Geometry uses world coordinates in metres in this output; texture coordinates, layers and topology are preserved.
   geom.applyMatrix4(src.matrixWorld);const nor=geom.attributes.normal;
   const a={m,n:info.n,rest:new Float32Array(packed,info.rest,info.n*3),j:new Uint8Array(packed,info.joints,info.n*4),w:new Uint8Array(packed,info.weights,info.n*4),near:new Uint16Array(packed,info.near,info.n*4),pw:new Uint8Array(packed,info.pweights,info.n*4),gain:new Uint8Array(packed,info.gain,info.n),n0:nor.array.slice(),pos:geom.attributes.position,nor};
   a.cage=new Uint8Array(packed,info.cage,info.n);a.fold=new Float32Array(info.n*3);a.localNormal=new Float32Array(info.n*3);onCage(a,proxy.rest,cageRest,true);
   const pi=parts.length;parts.push(a);group.add(m);a.pos.setUsage(T.DynamicDrawUsage);nor.setUsage(T.DynamicDrawUsage);
   const cat=new Uint8Array(packed,info.audit,info.n);
   for(let i=0;i<info.n;i++){const t=cat[i]-1;if(t<0)continue;const k=3*i, key=[a.rest[k],a.rest[k+1],a.rest[k+2]].map(q=>Math.round(q*125)).join('/');if(!unique[t].has(key)){records[t].push([pi,i]);unique[t].add(key);}}
  });
  if(parts.length!==Object.keys(map).length)throw Error('Incomplete hanfu mesh set: '+parts.length);
 }
 const picks=records.map(row=>{const n=Math.min(row.length,1000);return Array.from({length:n},(_,i)=>row[Math.floor(i*row.length/n)]);});
 const sampleArrays=Object.fromEntries(auditNames.map((n,i)=>[n,new Float32Array(picks[i].length*3)]));
 function getAuditSamples(){for(let r=0;r<3;r++){const d=sampleArrays[auditNames[r]],pp=picks[r];for(let i=0;i<pp.length;i++){
  const [part,j]=pp[i],a=parts[part].pos.array;d[3*i]=a[3*j];d[3*i+1]=a[3*j+1];d[3*i+2]=a[3*j+2];}}return sampleArrays;}
 const displacement=new Float32Array(proxy.rest.length);
 function apply(targets,simulated=targets){
  if(targets.length!==proxy.rest.length||simulated.length!==targets.length)throw Error('Proxy coordinate count mismatch');
  for(let i=0;i<targets.length;i++)displacement[i]=simulated[i]-targets[i];
  cageFrames(simulated,cageNow);
  for(let cell=0;cell<cageAllowance.length;cell++){const i=3*(sk0+cell);const o=9*cell;cageAllowance[cell]=Math.max(0,displacement[i]*cageNow[o+6]+displacement[i+1]*cageNow[o+7]+displacement[i+2]*cageNow[o+8]);}
  for(const a of parts){skin(a.rest,a.j,a.w,a.pos.array,a.n0,a.nor.array,a.near,a.pw,displacement,a.gain,a.cage);onCage(a,simulated,cageNow,false);a.pos.needsUpdate=true;a.nor.needsUpdate=true;}
 }
 function dispose(){for(const p of parts)p.m.geometry.dispose();}
 const initial=sampleTargets();apply(initial);
 return {group,proxy,sampleTargets,apply,getAuditSamples,dispose};
}
