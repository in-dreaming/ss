/**
 * Render-only, opt-in contact pass. Actual posed Aera skin samples form horizontal support
 * sections around the legs and trunk and bone-relative sections around each arm.
 * Run exactly once AFTER garment.apply(). Never writes to the NeDO proxy or its cache.
 */
const TAU=Math.PI*2, NS=24, cos=Float64Array.from({length:NS},(_,i)=>Math.cos(i*TAU/NS)),sin=Float64Array.from({length:NS},(_,i)=>Math.sin(i*TAU/NS));
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x)), frac=(x)=>x-Math.floor(x), vf=(v)=>[v.x,v.y,v.z];
const normalize=a=>{const l=Math.hypot(...a)||1;return a.map(x=>x/l);},sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function shell(lo,hi,spacing){const n=Math.ceil((hi-lo)/spacing)+1;return {lo,n,spacing,table:new Float32Array(n*NS),raw:new Float32Array(n*NS),o:[0,0,0],u:[1,0,0],w:[0,1,0],v:[0,0,1]};}
function sample(h,s,px,py,pz){const dx=px-s.o[0],dy=py-s.o[1],dz=pz-s.o[2];return dx*h[0]+dy*h[1]+dz*h[2];}
function add(s,p){const x=sample(s.u,s,p.x,p.y,p.z),z=sample(s.v,s,p.x,p.y,p.z),y=sample(s.w,s,p.x,p.y,p.z);
 const k=Math.round((y-s.lo)/s.spacing);if(k<0||k>=s.n)return;
 for(let a=0;a<NS;a++){const r=x*cos[a]+z*sin[a];if(r>s.raw[k*NS+a])s.raw[k*NS+a]=r;}
}
function finish(s){const n=s.n;let first=n,last=-1;
 for(let i=0;i<n;i++)if(s.raw[i*NS]>-9){first=Math.min(first,i);last=i;}
 s.min=first;s.max=last;
 for(let k=first;k<=last;k++){
   let a=k,b=k;while(a>first&&s.raw[a*NS]<-9)a--;while(b<last&&s.raw[b*NS]<-9)b++;
   const w=b===a?0:(k-a)/(b-a);for(let i=0;i<NS;i++){
     s.table[k*NS+i]=s.raw[a*NS+i]*(1-w)+s.raw[b*NS+i]*w;
   }
 }
 // Smooth along the section axis. Separate angular samples retain silhouette orientation.
 s.raw.set(s.table);for(let k=first;k<=last;k++){const l=Math.max(first,k-1),r=Math.min(k+1,last);for(let i=0;i<NS;i++){
   const own=s.raw[k*NS+i],avg=.24*s.raw[l*NS+i]+.52*own+.24*s.raw[r*NS+i];s.table[k*NS+i]=Math.max(own-.001,avg);
 }}
}
function angle(s,x,y,z){const u=sample(s.u,s,x,y,z),v=sample(s.v,s,x,y,z);return frac(Math.atan2(v,u)/TAU)*NS;}
function projection(s,x,y,z,a,pad,out,cap){
 let yk=(sample(s.w,s,x,y,z)-s.lo)/s.spacing;
 if(yk<s.min-1.2||yk>s.max+1.2||s.max<0){out[0]=out[1]=out[2]=0;return;}
 yk=clamp(yk,s.min,s.max);const l=Math.floor(yk),r=Math.min(l+1,s.max),j=Math.floor(a)%NS,k=(j+1)%NS,zf=a-Math.floor(a),yf=yk-l;
 const u=cos[j]*(1-zf)+cos[k]*zf,v=sin[j]*(1-zf)+sin[k]*zf;
 const nx=u*s.u[0]+v*s.v[0],ny=u*s.u[1]+v*s.v[1],nz=u*s.u[2]+v*s.v[2];
 const rad=(s.table[l*NS+j]*(1-zf)+s.table[l*NS+k]*zf)*(1-yf)+(s.table[r*NS+j]*(1-zf)+s.table[r*NS+k]*zf)*yf;
 const present=(x-s.o[0])*nx+(y-s.o[1])*ny+(z-s.o[2])*nz, d=clamp(rad+pad-present,0,cap);
 out[0]=d*nx;out[1]=d*ny;out[2]=d*nz;
}
// Exclude the interior of a sampled convex skin section. Pick the least-displacing
// separating plane, while discouraging directions that undo the primary garment-side contact.
function separate(s,x,y,z,pad,bound,protect,out){
 out[0]=out[1]=out[2]=0;const du=x-s.o[0],dv=y-s.o[1],dw=z-s.o[2];
 const h=(du*s.w[0]+dv*s.w[1]+dw*s.w[2]-s.lo)/s.spacing;
 if(h<s.min-.25||h>s.max+.25)return;
 const a=du*s.u[0]+dv*s.u[1]+dw*s.u[2],b=du*s.v[0]+dv*s.v[1]+dw*s.v[2];if(a*a+b*b>bound*bound)return;
 const hk=clamp(h,s.min,s.max),l=Math.floor(hk),r=Math.min(l+1,s.max),t=hk-l;
 const nu=dot(s.u,protect),nv=dot(s.v,protect);let best=Infinity,k=0,push=0;
 for(let i=0;i<NS;i++){
  const d=s.table[l*NS+i]*(1-t)+s.table[r*NS+i]*t+pad-a*cos[i]-b*sin[i];if(d<=0)return;
  const opp=Math.max(0,-(nu*cos[i]+nv*sin[i]));const score=d*(1+7*opp)+.033*opp;
  if(score<best){best=score;k=i;push=Math.min(.12,d);}
 }
 out[0]=push*(cos[k]*s.u[0]+sin[k]*s.v[0]);out[1]=push*(cos[k]*s.u[1]+sin[k]*s.v[1]);out[2]=push*(cos[k]*s.u[2]+sin[k]*s.v[2]);
}
export async function createContactFinish(T,actor,garment){
 const root=new URL('../garment/',import.meta.url);
 const get=async(file,bin=false)=>{const r=await fetch(new URL(file,root));if(!r.ok)throw Error('Missing contact bind input '+file);return bin?r.arrayBuffer():r.json();};
 const [map,buf,proxy]=await Promise.all([get('transfer.json'),get('transfer.bin',true),get('proxy.json')]);
 const bones={},mesh=[];actor.traverse(o=>{if(o.isBone)bones[o.name]=o;if(o.isSkinnedMesh && /^(Body|Face) skin$/.test(o.material?.name))mesh.push(o);});
 const q0={};for(const [n,q] of Object.entries(proxy.fit)){q0[n]=bones[n].quaternion.clone();bones[n].quaternion.fromArray(q);}actor.updateWorldMatrix(true,true);
 const v1=new T.Vector3(),q1=new T.Quaternion(),xyz=(n)=>vf(bones[n].getWorldPosition(v1));const axes=[shell(-1.31,.63,.033),shell(-.031,.33,.020),shell(-.035,.37,.020),shell(-.031,.33,.020),shell(-.035,.37,.020),shell(-.13,.20,.016)];
 const segments=[['upperarm_l','lowerarm_l'],['lowerarm_l','hand_l'],['upperarm_r','lowerarm_r'],['lowerarm_r','hand_r']];
 const refU=segments.map(([a,b])=>{const w=normalize(sub(xyz(b),xyz(a))),u=normalize(cross(w,[0,0,1]));return new T.Vector3(...u).applyQuaternion(bones[a].getWorldQuaternion(q1).invert());});
 function updateAxes(){
  let l=xyz('thigh_l'),r=xyz('thigh_r'),dx=l[0]-r[0],dz=l[2]-r[2],ll=Math.hypot(dx,dz)||1,core=axes[0];core.o=xyz('pelvis');core.u=[dx/ll,0,dz/ll];core.v=[-dz/ll,0,dx/ll];
  axes[5].o=xyz('head');axes[5].u=core.u;axes[5].v=core.v;
  for(let i=0;i<4;i++){const sh=axes[i+1],a=segments[i][0],b=segments[i][1];sh.o=xyz(a);sh.w=normalize(sub(xyz(b),sh.o));const vr=refU[i].clone().applyQuaternion(bones[a].getWorldQuaternion(q1));sh.v=normalize(cross(vf(vr),sh.w));sh.u=normalize(cross(sh.w,sh.v));}
 }
 function clan(b){for(let x=b;x;x=x.parent){if(x.name==='upperarm_l')return 1;if(x.name==='upperarm_r')return 2;}return 0;}
 const skinPts=[],unique=new Set();
 for(const m of mesh){const g=m.geometry,idx=g.attributes.skinIndex,wt=g.attributes.skinWeight,bclass=m.skeleton.bones.map(clan);
  for(let i=0;i<idx.count;i++){m.getVertexPosition(i,v1).applyMatrix4(m.matrixWorld);if(v1.y>1.685)continue;
   const w=[0,0,0];for(let k=0;k<4;k++)w[bclass[idx.getComponent(i,k)]]+=wt.getComponent(i,k);
   const cat=v1.y>1.464?3:w[1]>.43?1:w[2]>.43?2:0,sz=cat?.014:.022;const key=cat+':'+Math.round(v1.x/sz)+','+Math.round(v1.y/sz)+','+Math.round(v1.z/sz);
   if(unique.has(key))continue;unique.add(key);skinPts.push({m,i,cat});
  }
 }
 function updateProfiles(){updateAxes();for(const s of axes)s.raw.fill(-10);
  for(const {m,i,cat} of skinPts){m.getVertexPosition(i,v1).applyMatrix4(m.matrixWorld);if(cat===3){add(axes[5],v1);}else if(cat){add(axes[cat===1?1:3],v1);add(axes[cat===1?2:4],v1);}else add(axes[0],v1);}
  for(let si=0;si<axes.length;si++){const s=axes[si];finish(s);if(!si)continue;
    const a=s.lo+(s.min-.25)*s.spacing,b=s.lo+(s.max+.25)*s.spacing,rad=si===5?.18:.13,box=s.box??=new Float64Array(6);
    for(let j=0;j<3;j++){const e=rad*Math.sqrt(Math.max(0,1-s.w[j]*s.w[j]))+.00001;
     box[j]=s.o[j]+Math.min(a*s.w[j],b*s.w[j])-e;box[j+3]=s.o[j]+Math.max(a*s.w[j],b*s.w[j])+e;}
   }
 }
 updateProfiles();const parts=[];garment.group.traverse(m=>{if(!m.isMesh)return;const mi=map[m.name],n=mi.n,rest=new Float32Array(buf,mi.rest,n*3),near=new Uint16Array(buf,mi.near,n*4),
  j0=new Uint8Array(n),j1=new Uint8Array(n),a0=new Float32Array(n),a1=new Float32Array(n),blend=new Float32Array(n),pad=new Float32Array(n);
  for(let i=0;i<n;i++){const x=rest[i*3],y=rest[i*3+1],z=rest[i*3+2],reg=proxy.regions[near[i*4]];
   if(reg==='leftScarf'||reg==='rightScarf'){j0[i]=255;continue;}
   if(reg==='leftSleeve'||reg==='rightSleeve'){const a=reg==='leftSleeve'?1:3,v=axes[a],el=axes[a+1],ey=el.o[1],mix=clamp((ey+.040-y)/.080,0,1);
    j0[i]=a;j1[i]=a+1;blend[i]=mix;a0[i]=angle(v,x,y,z);a1[i]=angle(el,x,y,z);pad[i]=.005;
   }else{j0[i]=0;a0[i]=angle(axes[0],x,y,z);pad[i]=reg==='band'?.0055:.008;}
  }
  parts.push({m,n,j0,j1,a0,a1,blend,pad});
 });
 for(const [n,q] of Object.entries(q0))bones[n].quaternion.copy(q);actor.updateWorldMatrix(true,true);
 const d0=[0,0,0],d1=[0,0,0],protect=[0,0,0];const stats={skinSamples:skinPts.length,vertices:parts.reduce((a,m)=>a+m.n,0),modified:0,peakM:0,applyMs:0};
 function apply(){
  const t=performance.now();updateProfiles();let modified=0,peak2=0;
  for(const p of parts){const pos=p.m.geometry.attributes.position,arr=pos.array;
   for(let i=0,j=0;i<p.n;i++,j+=3){const k=p.j0[i];if(k===255)continue;
    let x=arr[j],y=arr[j+1],z=arr[j+2];const ox=x,oy=y,oz=z;
    if(!k){projection(axes[0],x,y,z,p.a0[i],p.pad[i],d0,.32);x+=d0[0];y+=d0[1];z+=d0[2];}
    else{
     const t=p.blend[i];projection(axes[k],x,y,z,p.a0[i],p.pad[i],d0,.11);projection(axes[k+1],x,y,z,p.a1[i],p.pad[i],d1,.11);
     x+=d0[0]*(1-t)+d1[0]*t;y+=d0[1]*(1-t)+d1[1]*t;z+=d0[2]*(1-t)+d1[2]*t;
     // Incidental contact with the torso, using the current sleeve side for cross-body gestures.
     const core=axes[0],r=Math.hypot(x-core.o[0],z-core.o[2]);if(r<.25&&y>core.o[1]-.02){
       projection(core,x,y,z,angle(core,x,y,z),.004,d1,.06);x+=d1[0];y+=d1[1];z+=d1[2];
     }
    }
    if(y>axes[0].o[1]-.03){
     const core=axes[0],dx=x-core.o[0],dz=z-core.o[2],rr=Math.hypot(dx,dz)||1;protect[0]=dx/rr;protect[1]=0;protect[2]=dz/rr;
     // A torso-only envelope misses a sleeve brushing the face, or an arm brushing the band.
     for(let m=1;m<=5;m++){
      const box=axes[m].box;if(x<box[0]||y<box[1]||z<box[2]||x>box[3]||y>box[4]||z>box[5])continue;
      separate(axes[m],x,y,z,.005,m===5?.18:.13,protect,d1);x+=d1[0];y+=d1[1];z+=d1[2];
     }
    }
    const dd=(x-ox)**2+(y-oy)**2+(z-oz)**2;if(dd>1e-10){modified++;peak2=Math.max(dd,peak2);arr[j]=x;arr[j+1]=y;arr[j+2]=z;}
   }pos.needsUpdate=true;
  }
  stats.modified=modified;stats.peakM=Math.sqrt(peak2);stats.applyMs=performance.now()-t;return stats;
 }
 return {apply,stats};
}
