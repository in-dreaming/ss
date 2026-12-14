import {shoulderBridge} from './shoulder-bridge.js';
// Additional contact guides for the open skirt and continuous shoulder ribbon.
// All arrays use the same fitted-world metre coordinates as the cloth solver.
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
export function createContactGuides(T,actor,proxy,fit={}){
 const bridge=shoulderBridge(T,actor,proxy,fit);
 const {rest,regions,pins}=proxy;
 const start=regions.indexOf('skirt'),count=regions.filter(x=>x==='skirt').length, cols=proxy.layout?.skirt?.columns||33,rows=count/cols;
 const rs=regions.indexOf('ribbon'),rc=regions.filter(x=>x==='ribbon').length, rw=proxy.layout?.ribbon?.columns||3,rr=rc/rw;
 if(!Number.isInteger(rows)||!Number.isInteger(rr)||rows<3||rr<5||regions.slice(start,start+count).some(n=>n!=='skirt')||regions.slice(rs,rs+rc).some(n=>n!=='ribbon'))throw Error('Unexpected free skirt/ribbon layout');
 const vec=()=>new T.Vector3(),v=vec(),b=n=>actor.getObjectByName(n),skinRefs=[],seen=new Set(),sc=[];
 const lower=/pelvis|thigh|calf|foot|ball|spine_01/;
 actor.traverse(m=>{if(!m.isSkinnedMesh||m.material?.name!=='Body skin')return;
   const si=m.geometry.attributes.skinIndex,sw=m.geometry.attributes.skinWeight;
   for(let i=0;i<si.count;i++){let weight=0;
     for(let k=0;k<4;k++){if(lower.test(m.skeleton.bones[si.getComponent(i,k)].name))weight+=sw.getComponent(i,k);}
     if(weight<.44)continue;
     m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld);const key=[v.x,v.y,v.z].map(x=>Math.round(x*67)).join('_');
     if(!seen.has(key)){seen.add(key);skinRefs.push([m,i,v.y]);}
   }
 });
 if(skinRefs.length<300)throw Error('Not enough Aera lower-body skin vertices');
 const cloud=new Float32Array(skinRefs.length*3),binScale=32;
 for(const side of ['l','r']){
   const n=stem=>b(stem+'_'+side);sc.push([n('upperarm'),n('lowerarm'),.060],[n('lowerarm'),n('hand'),.048]);
   for(const finger of ['index','middle','pinky','thumb']){const tip=n(finger+'_03');if(tip)sc.push([n('hand'),tip,.034]);}
 }
 const pinWeight=r=>{const d=Math.min(...pinRows.map(x=>Math.abs(r-x)));const t=clamp(d/6,0,1);return t*t*(3-2*t);};
 const pinsRow=Array.from({length:rr},(_,r)=>Array.from(pins.slice(rs+r*rw,rs+(r+1)*rw)).some(Boolean));
 const pinRows=pinsRow.map((pin,i)=>pin?i:-1).filter(i=>i>=0);
 const centered=(p,c,ids,o)=>{let x=0,y=0,z=0;for(let j=0;j<c;j++){const a=3*(ids+j);x+=p[a];y+=p[a+1];z+=p[a+2];}o[0]=x/c;o[1]=y/c;o[2]=z/c;};
 // Keep both free tails on their original side of each moving arm. A variable-radius
 // tube around each ribbon centre-line span protects the strip's face interior.
 function clearRibbon(p,stride,arms,sideAxes) {
   const rc0=new Float64Array(rr*3),width=new Float64Array(rr),delta=new Float64Array(rr*3);
   for(let run=0;run<2;run++){
     for(let r=0;r<rr;r++){
       const o=3*r;for(let k=0;k<3;k++){let x=0;for(let j=0;j<rw;j++)x+=p[stride*(rs+r*rw+j)+k];rc0[o+k]=x/rw;}
       let w=0;for(let j=0;j<rw;j++){const a=stride*(rs+r*rw+j);w=Math.max(w,Math.hypot(p[a]-rc0[o],p[a+1]-rc0[o+1],p[a+2]-rc0[o+2]));}width[r]=w;
     }
     delta.fill(0);let changed=false;
     for(let r=0;r<rr-1;r++){const o=3*r,h=o+3;
       if(pinsRow[r]&&pinsRow[r+1])continue;
       const ax=rc0[o],ay=rc0[o+1],az=rc0[o+2],dx=rc0[h]-ax,dy=rc0[h+1]-ay,dz=rc0[h+2]-az,dd=dx*dx+dy*dy+dz*dz;
       let best=0,nx=0,ny=0,nz=0;
       for(const [x,y,z,radius] of arms){
         const t=clamp(((x-ax)*dx+(y-ay)*dy+(z-az)*dz)/Math.max(1e-8,dd),0,1),vx=ax+t*dx-x,vy=ay+t*dy-y,vz=az+t*dz-z,l=Math.hypot(vx,vy,vz);
         const weight=pinWeight(r+t);const depth=radius*weight+.006+(width[r]*(1-t)+width[r+1]*t)*weight-l;
         if(depth<=best)continue;
         best=depth;const inv=1/Math.max(1e-7,l);nx=vx*inv;ny=vy*inv;nz=vz*inv;
         // Degenerate centred spans have no nearest side. Prefer the back of the dancer.
         if(l<.002){[nx,ny,nz]=sideAxes;}
       }
       if(best<=.0003)continue;changed=true;
       for(const u of [r,r+1]){
         if(pinsRow[u])continue;const k=3*u,prior=Math.hypot(delta[k],delta[k+1],delta[k+2]);if(prior>=best)continue;
         delta[k]=best*nx;delta[k+1]=best*ny;delta[k+2]=best*nz;
       }
     }
     if(!changed)break;
     for(let r=0;r<rr;r++){const o=3*r;if(pinsRow[r])continue;
       for(let j=0;j<rw;j++){const k=stride*(rs+r*rw+j);p[k]+=delta[o];p[k+1]+=delta[o+1];p[k+2]+=delta[o+2];}
     }
   }
 }
 function evaluate(raw){
   const bonesA=b('upperarm_l').getWorldPosition(vec()),bonesB=b('upperarm_r').getWorldPosition(vec()),up=b('neck_01').getWorldPosition(vec()).sub(b('pelvis').getWorldPosition(vec())).normalize();
   const back=bonesA.sub(bonesB).cross(up).normalize().negate().toArray(),arms=[];
   for(const [a0,b0,r] of sc){const a=a0.getWorldPosition(vec()),b1=b0.getWorldPosition(vec()),d=a.distanceTo(b1),n=Math.max(1,Math.ceil(d/.024));for(let j=0;j<=n;j++){const t=j/n;arms.push([a.x+(b1.x-a.x)*t,a.y+(b1.y-a.y)*t,a.z+(b1.z-a.z)*t,r]);}}
   const bins=new Map(),target=raw.slice(),axis=new Float32Array(3*count),bound=new Float32Array(count);
   for(let i=0;i<skinRefs.length;i++){const [m,j]=skinRefs[i];m.getVertexPosition(j,v).applyMatrix4(m.matrixWorld);v.toArray(cloud,i*3);const bin=Math.floor(v.y*binScale);if(!bins.has(bin))bins.set(bin,[]);bins.get(bin).push(3*i);}
   for(let r=0;r<rows;r++){
     const lo=start+r*cols,C=[0,0,0];centered(raw,cols,lo,C);
     for(let j=0;j<cols;j++){
       const i=lo+j,a=i*3,z=i-start,k=z*3;const x=raw[a],y=raw[a+1],zz=raw[a+2],cx=x-C[0],cz=zz-C[2],len=Math.max(.001,Math.hypot(cx,cz)),nx=cx/len,nz=cz/len;
       axis[k]=nx;axis[k+2]=nz;let support=-Infinity;
       const pad=.18,first=Math.floor((y-pad)*binScale),last=Math.floor((y+pad)*binScale);
       for(let bin=first;bin<=last;bin++){const pts=bins.get(bin);if(!pts)continue;for(const q of pts){
         const vertical=Math.abs(cloud[q+1]-y),anatomy=Math.abs(skinRefs[q/3][2]-rest[a+1]);
         // A raised foot can be level with the waist and physically clear of the skirt. Limit the
         // support of each patch to the matching part of the body with a continuous falloff.
         const transverse=Math.abs((cloud[q]-C[0])*(-nz)+(cloud[q+2]-C[2])*nx);
         const pen=2*Math.max(0,vertical-.044)+2.25*Math.max(0,anatomy-.14)+1.05*Math.max(0,transverse-.19);
         support=Math.max(support,cloud[q]*nx+cloud[q+2]*nz-pen);}}
       const plane=x*nx+zz*nz,headroom=.025+.14*Math.min(1,r/5);
       const S=Number.isFinite(support)?Math.min(plane+headroom,support+.022+Math.min(.006,.0007*r)):-Infinity;
       // Preserve the true waist seam. All other rows can enclose both legs, including a lifted thigh.
       bound[z]=pins[i]?-1e9:S;
       if(!pins[i]&&S>plane){target[a]+=(S-plane)*nx;target[a+2]+=(S-plane)*nz;}
     }
   }
   clearRibbon(target,3,arms,back);
   return {target,axis,bound,arms,back,bridge:bridge.evaluate(target)};
 }
 const E=[],set=new Set();
 for(let t=0;t<proxy.indices.length;t+=3){for(let j=0;j<3;j++){let a=proxy.indices[t+j],b=proxy.indices[t+(j+1)%3];if(a>b)[a,b]=[b,a];const key=a*(rest.length/3)+b;if(set.has(key))continue;set.add(key);const rl=Math.hypot(rest[3*a]-rest[3*b],rest[3*a+1]-rest[3*b+1],rest[3*a+2]-rest[3*b+2]);E.push([a,b,rl]);}}
 function lengths(sol,frame){for(let it=0;it<44;it++){for(let k=0;k<E.length;k++){const [i,j,l]=E[it%2?k:E.length-k-1],a=i*4,b=j*4,wi=+!pins[i],wj=+!pins[j];if(wi+wj===0)continue;const dx=sol[b]-sol[a],dy=sol[b+1]-sol[a+1],dz=sol[b+2]-sol[a+2],len=Math.hypot(dx,dy,dz);const limit=clamp(len,l*.68,l*1.18);if(limit===len)continue;const step=.93*(len-limit)/(len*(wi+wj));for(const [h,w] of [[a,wi],[b,-wj]]){sol[h]+=step*dx*w;sol[h+1]+=step*dy*w;sol[h+2]+=step*dz*w;}}
    // Keep track of the actual collision plane along a stretch correction, with diminishing
    // support for extreme motions where both legs cannot be enclosed by the cut of the skirt.
    if(it<40)for(let i=start;i<start+count;i++){if(pins[i])continue;const a=4*i,z=i-start,nx=frame.axis[3*z],nz=frame.axis[3*z+2],d=clamp(frame.bound[z]-(sol[a]*nx+sol[a+2]*nz),0,.05)*.27;sol[a]+=d*nx;sol[a+2]+=d*nz;}
 }}
 function correct(sol,_raw,frame){
   // Project only the inward part of the result, leaving the elastic outward swing intact.
   for(let i=start;i<start+count;i++){if(pins[i])continue;const k=4*i,z=i-start,a=3*z,b=3*i,nx=frame.axis[a],nz=frame.axis[a+2],t=frame.target;
     const dx=sol[k]-t[b],dy=sol[k+1]-t[b+1],dz=sol[k+2]-t[b+2],radial=dx*nx+dz*nz,tx=dx-radial*nx,tz=dz-radial*nz;
     const factor=Math.min(1,.045/Math.max(.000001,Math.hypot(tx,dy,tz)));let x=t[b]+nx*radial+tx*factor,y=t[b+1]+dy*factor,zz=t[b+2]+nz*radial+tz*factor;
     const bias=Math.max(0,frame.bound[z]-(x*nx+zz*nz));sol[k]=x+bias*nx;sol[k+1]=Math.max(.006,y);sol[k+2]=zz+bias*nz;
   }
   clearRibbon(sol,4,frame.arms,frame.back);
   lengths(sol,frame);
   bridge.finish(sol,frame.bridge);
 }
 return {evaluate,correct,samples:skinRefs.length};
}
