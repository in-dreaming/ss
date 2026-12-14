// Pose-dependent enclosing contours. The same skirt must enclose BOTH legs even when either leg
// leaves its old position between frames. Per-vertex capsule projection alone has no such topology.
export function buildEnvelope(T,actor,proxy) {
 const {rest,pins,regions,sections}=proxy,bn=n=>actor.getObjectByName(n),bones=[];
 actor.traverse(o=>{if(o.isBone)bones.push(o);});
 const pelvis=bn('pelvis'),chest=bn('spine_05'),vec=()=>new T.Vector3(),quat=()=>new T.Quaternion();
 const bindP=pelvis.getWorldQuaternion(quat()).invert(),bindC=chest.getWorldQuaternion(quat()).invert();
 const qP=quat(),qC=quat(),qR=quat(),v=vec(),aX=vec(),aY=vec(),aZ=vec(),basis=quat(),yawAxis=new T.Vector3(0,1,0);
 const refs=[],seen=new Set();actor.traverse(m=>{
  if(!m.isSkinnedMesh||!['Body skin','Face skin'].includes(m.material.name))return;
  const pos=m.geometry.attributes.position,si=m.geometry.attributes.skinIndex,sw=m.geometry.attributes.skinWeight;
  for(let i=0;i<pos.count;i++){m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld);
   if(v.y>1.51||Math.abs(v.x)>.23&&v.y>1.04)continue;
   let ar=0;for(let k=0;k<4;k++){const name=m.skeleton.bones[si.getComponent(i,k)].name.toLowerCase();
   if(/arm|hand|finger|thumb|pinky|index|middle|ring|wrist|clavicle_out/.test(name))ar+=sw.getComponent(i,k);}
   if(ar>.32)continue;
   const key=[v.x,v.y,v.z].map(x=>Math.round(x*52)).join(',');if(seen.has(key))continue;seen.add(key);refs.push([m,i]);
  }
 });
 if(refs.length<300)throw Error('Insufficient posed skin for torso/skirt envelope');
 const points=new Float32Array(refs.length*3),rows=[];
 for(const part of ['band','skirt']){const [start,end]=sections[part];const count=(end-start)/28;
 for(let k=0;k<count;k++){const lo=start+28*k;let rx=0,rz=0;for(let j=0;j<28;j++){rx+=rest[3*(lo+j)]/28;rz+=rest[3*(lo+j)+2]/28;}
 const rad=Array.from({length:28},(_,j)=>Math.hypot(rest[3*(lo+j)]-rx,rest[3*(lo+j)+2]-rz));
 rows.push({lo,k,f:k/(count-1),part,rad});
 }}
 const F=rest.length/3,axes=new Float32Array(3*F),xcent=new Float32Array(F*3),radius=new Float32Array(F),clear=new Float32Array(F),selected=new Uint32Array(refs.length),target=new Float32Array(F*3);
 function evaluate(kin) {
  for(let i=0;i<refs.length;i++){const [m,j]=refs[i];m.getVertexPosition(j,v).applyMatrix4(m.matrixWorld);v.toArray(points,3*i);}
  pelvis.getWorldQuaternion(qP).multiply(bindP);chest.getWorldQuaternion(qC).multiply(bindC);
  v.set(0,0,1).applyQuaternion(qP);basis.setFromAxisAngle(yawAxis,Math.atan2(v.x,v.z));
  target.set(kin);
  let topWorldY=0;const top=sections.skirt[0];for(let j=0;j<28;j++)topWorldY+=kin[3*(top+j)+1]/28;
  for(const row of rows){const {lo,f,part}=row,s=part==='skirt';const grav=s?Math.min(1,f*3):0;
   qR.copy(qC).slerp(basis,grav);aX.set(1,0,0).applyQuaternion(qR);aY.set(0,1,0).applyQuaternion(qR);aZ.set(0,0,1).applyQuaternion(qR);
   let meanX=0,meanY=0,meanZ=0,loH=1e9,hiH=-1e9;const heights=[];
   for(let j=0;j<28;j++){const k=3*(lo+j);let x=kin[k],y=kin[k+1],z=kin[k+2];
    if(s){const foot=.022+Math.max(0,Math.min(.22,topWorldY-1.245));const expected=topWorldY*(1-f)+foot*f;
      y+=grav*(expected-y)*.89;}
    const h=x*aY.x+y*aY.y+z*aY.z;heights.push(h);loH=Math.min(loH,h);hiH=Math.max(hiH,h);meanY+=h/28;
    meanX+=(x*aX.x+y*aX.y+z*aX.z)/28;meanZ+=(x*aZ.x+y*aZ.y+z*aZ.z)/28;
   }
   const pad=s?.085:.024;
   let ns=0,xmin=1e9,zmin=1e9,xmax=-1e9,zmax=-1e9;
   for(let i=0;i<points.length;i+=3){const x=points[i],y=points[i+1],z=points[i+2],h=x*aY.x+y*aY.y+z*aY.z;
    if(h<loH-pad||h>hiH+pad)continue;selected[ns++]=i;const xx=x*aX.x+y*aX.y+z*aX.z,zz=x*aZ.x+y*aZ.y+z*aZ.z;
    xmin=Math.min(xmin,xx);xmax=Math.max(xmax,xx);zmin=Math.min(zmin,zz);zmax=Math.max(zmax,zz);}
   if(ns>0){const blend=s?.68:.65;meanX+=((xmin+xmax)*.5-meanX)*blend;meanZ+=((zmin+zmax)*.5-meanZ)*blend;}
   for(let j=0;j<28;j++){const id=lo+j,k=3*id,h=heights[j],angle=2*Math.PI*j/28,si=Math.sin(angle),co=Math.cos(angle);
    const nx=aX.x*si+aZ.x*co,ny=aX.y*si+aZ.y*co,nz=aX.z*si+aZ.z*co;
    const cx=aX.x*meanX+aY.x*h+aZ.x*meanZ,cy=aX.y*meanX+aY.y*h+aZ.y*meanZ,cz=aX.z*meanX+aY.z*h+aZ.z*meanZ;
    let support=-1;for(let l=0;l<ns;l++){const a=selected[l],x=points[a]-cx,y=points[a+1]-cy,z=points[a+2]-cz;
      if(Math.abs(x*aY.x+y*aY.y+z*aY.z)>pad)continue;support=Math.max(support,x*nx+y*ny+z*nz);}
    const gap=s?.011+.011*f:.010;
    const minR=Math.max(.02,support+gap)/Math.cos(Math.PI/28);
    const original=row.rad[j],r=Math.max(minR,original*(s?1.01:.99));
    axes.set([nx,ny,nz],k);xcent.set([cx,cy,cz],k);radius[id]=minR;clear[id]=r;
    target[k]=cx+nx*r;target[k+1]=Math.max(.004,cy+ny*r);target[k+2]=cz+nz*r;
   }
  }
  return {target:target.slice(),axes:axes.slice(),centers:xcent.slice(),safety:radius.slice()};
 }
 function correct(sol,guide,frame){
  // Free vertices retain all solver displacement outside the enclosing tangent plane.
  // Limit angular shear in tight bands so ring indices keep their circular order.
  for(const {lo,part} of rows){for(let j=0;j<28;j++){const i=lo+j,k=i*3,b=i*4,nx=frame.axes[k],ny=frame.axes[k+1],nz=frame.axes[k+2],t=frame.target,
    cx=frame.centers[k],cy=frame.centers[k+1],cz=frame.centers[k+2],rad=frame.safety[i];
   let x=sol[b]-t[k],y=sol[b+1]-t[k+1],z=sol[b+2]-t[k+2],dot=x*nx+y*ny+z*nz;
   const tx=x-dot*nx,ty=y-dot*ny,tz=z-dot*nz,ld=Math.hypot(tx,ty,tz),limit=part==='band'?.014:.043;
   const scale=Math.min(1,limit/Math.max(ld,1e-9));x=t[k]+dot*nx+tx*scale;y=t[k+1]+dot*ny+ty*scale;z=t[k+2]+dot*nz+tz*scale;
   const r=(x-cx)*nx+(y-cy)*ny+(z-cz)*nz,bias=Math.max(0,rad-r);
   sol[b]=x+bias*nx;sol[b+1]=Math.max(.004,y+bias*ny);sol[b+2]=z+bias*nz;
  }}
 }
 return {evaluate,correct,samples:refs.length};
}
