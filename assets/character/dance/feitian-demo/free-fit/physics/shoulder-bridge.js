// Fit the narrow bridge between the two shoulder pins on actual Aera back/shoulder skin.
// A width vector pointing through the surface drives one edge under the shoulder.
export function shoulderBridge(T,actor,proxy,fit={}){
 const {regions,rest}=proxy,rs=regions.indexOf('ribbon'),{rows,columns}=proxy.layout.ribbon,mid=(rows-1)/2;
 const pinned=Array.from({length:rows},(_,r)=>proxy.pins[rs+r*columns]).flatMap((v,i)=>v?[i]:[]);
 if(pinned.length!==2)throw Error('Expected two shoulder anchor rows');
 const P=(i)=>new T.Vector3().fromArray(rest,i*3),u=new T.Vector3(),v=new T.Vector3(),w=new T.Vector3();
 const saved=[];for(const [name,q] of Object.entries(fit)){const b=actor.getObjectByName(name);saved.push([b,b.quaternion.clone()]);b.quaternion.fromArray(q);}actor.updateWorldMatrix(true,true);
 let m;actor.traverse(o=>{if(o.isSkinnedMesh&&o.material?.name==='Body skin')m=o;});if(!m)throw Error('Missing Aera shoulder skin');
 const geom=m.geometry,index=geom.index.array,count=geom.attributes.position.count,pts=[],tris=[],tri=new T.Triangle(),a=new T.Vector3(),b=new T.Vector3(),c=new T.Vector3(),n=new T.Vector3(),cj=new T.Vector3(),bc=new T.Vector3();
 const sampler=i=>m.getVertexPosition(i,new T.Vector3()).applyMatrix4(m.matrixWorld);
 for(let i=0;i<count;i++)pts.push(sampler(i));
 for(let k=0;k<index.length;k+=3){const ids=[index[k],index[k+1],index[k+2]],p=pts[ids[0]];
  if(Math.abs(p.x)>.24||p.y<1.14||p.y>1.46||p.z>.055)continue;tris.push(ids);}
 const refs=[];
 for(let r=pinned[0]-3;r<=pinned[1]+3;r++){
  const distance=Math.max(0,pinned[0]-r,r-pinned[1]),blend=[1,.94,.58,.17][distance];
  const off=rs+r*columns,center=P(off+1),tangent=P(off+columns+1).sub(P(off-columns+1)).normalize();
  // Towards each pin the back turns up onto the shoulder. Across mid-back the
  // width therefore runs mainly up/down, changing to near front/back over the shoulder.
  const x=Math.min(1,Math.abs(r-mid)/((pinned[1]-pinned[0])/2)),smooth=x*x*(3-2*x),norm=new T.Vector3(0,.22+.77*smooth,-1+.70*smooth).normalize(),wide=new T.Vector3().crossVectors(norm,tangent).normalize(),width=P(off).distanceTo(P(off+columns-1));
  for(let j=0;j<columns;j++){
   const ideal=center.clone().addScaledVector(wide,width*(j/(columns-1)-.5)),dest=new T.Vector3(),weights=new T.Vector3();let best=1e9,ids=null;
   for(const row of tris){tri.set(pts[row[0]],pts[row[1]],pts[row[2]]);tri.getNormal(n);const d=n.dot(norm);if(d<.18)continue;tri.closestPointToPoint(ideal,cj);const score=cj.distanceToSquared(ideal)+.00010*(1-d)*(1-d);
    if(score<best){best=score;ids=row;dest.copy(cj);tri.getBarycoord(cj,weights);}}
   if(!ids)throw Error('No body triangle for shoulder ribbon');refs.push({id:off+j,vids:ids,weights:weights.toArray(),w:blend,pin:!!proxy.pins[off+j]});
  }
 }
 // Cache actual body and lower face/neck primitives near the shoulder departure.
 // The exported body is open at the neck; using just that open primitive can
 // report misleading 4-5 cm distances for points beside the neck seam.
 const patches=[];let spine=actor.getObjectByName('spine_05');
 const fromBind=spine.matrixWorld.clone().invert();
 for(const mesh of [m,...(()=>{const q=[];actor.traverse(o=>{if(o.isSkinnedMesh&&o.material?.name==='Face skin')q.push(o);});return q;})()]){
  const ix=mesh.geometry.index.array,vs=mesh===m?pts:[];
  if(mesh!==m)for(let i=0;i<mesh.geometry.attributes.position.count;i++)vs.push(mesh.getVertexPosition(i,new T.Vector3()).applyMatrix4(mesh.matrixWorld));
  const local=new Map(),ids=[],faces=[];
  function localID(k){if(!local.has(k)){local.set(k,ids.length);ids.push(k);}return local.get(k);}
  for(let k=0;k<ix.length;k+=3){const f0=ix[k],f1=ix[k+1],f2=ix[k+2],q=vs[f0];
   if(Math.abs(q.x)>.26||q.y<1.14||q.y>1.46||q.z>.07)continue;
   faces.push(localID(f0),localID(f1),localID(f2));}
  patches.push({mesh,ids,faces,pos:new Float32Array(ids.length*3),packed:new Float32Array(15*faces.length/3)});
 }
 const firstOuter=pinned[0]-7,lastOuter=pinned[1]+7,backDirs=[];
 for(let r=firstOuter;r<=lastOuter;r++){
  const side=Math.sign(mid-r),dist=Math.max(0,pinned[0]-r,r-pinned[1]);const outward=new T.Vector3(side*(.14+.10*dist),.30,-1).normalize().transformDirection(fromBind);
  backDirs.push(outward);
 }
 const curPoint=new T.Vector3();
 function prepareSurfaces(){
  for(const patch of patches){const {mesh,ids,faces,pos,packed}=patch;
   for(let i=0;i<ids.length;i++)mesh.getVertexPosition(ids[i],curPoint).applyMatrix4(mesh.matrixWorld).toArray(pos,3*i);
   for(let h=0,k=0;h<faces.length;h+=3,k+=15){const A=3*faces[h],B=3*faces[h+1],C=3*faces[h+2];
    for(let j=0;j<3;j++){const x=pos[A+j],b=pos[B+j],c=pos[C+j];packed[k+j]=x;packed[k+3+j]=b-x;packed[k+6+j]=c-x;packed[k+9+j]=Math.min(x,b,c);packed[k+12+j]=Math.max(x,b,c);}
   }
  }
 }
 let guardPatches=[];
 const directionNow=new Float32Array(backDirs.length*3);
 function bodySupport(x,y,z,di){
  const dx=directionNow[3*di],dy=directionNow[3*di+1],dz=directionNow[3*di+2],margin=.010,limit=.115;
  const minX=Math.min(x-dx*margin,x+dx*limit),minY=Math.min(y-dy*margin,y+dy*limit),minZ=Math.min(z-dz*margin,z+dz*limit);
  const maxX=Math.max(x-dx*margin,x+dx*limit),maxY=Math.max(y-dy*margin,y+dy*limit),maxZ=Math.max(z-dz*margin,z+dz*limit);
  let max=0;
  for(const g of guardPatches)for(let k=0;k<g.length;k+=15){if(g[k+9]>maxX||g[k+10]>maxY||g[k+11]>maxZ||g[k+12]<minX||g[k+13]<minY||g[k+14]<minZ)continue;
   const ex=g[k+3],ey=g[k+4],ez=g[k+5],fx=g[k+6],fy=g[k+7],fz=g[k+8];const hx=dy*fz-dz*fy,hy=dz*fx-dx*fz,hz=dx*fy-dy*fx,det=ex*hx+ey*hy+ez*hz;
   // Positive outward facing ray hits the back of the triangle, hence negative determinant.
   if(det>=-1.e-10)continue;const sx=x-g[k],sy=y-g[k+1],sz=z-g[k+2],inv=1/det,weight=(sx*hx+sy*hy+sz*hz)*inv;if(weight<-.0001||weight>1.0001)continue;
   const qx=sy*ez-sz*ey,qy=sz*ex-sx*ez,qz=sx*ey-sy*ex,beta=(dx*qx+dy*qy+dz*qz)*inv;if(beta<-.0001||beta+weight>1.0001)continue;
   const t=(fx*qx+fy*qy+fz*qz)*inv;if(t>=-margin&&t<limit)max=Math.max(max,t+margin);
  }return max;
 }
 function guardShoulders(sol,frame){
  // Test each full cloth width and the intervening row midpoints. Offset each
  // row together so the purple ribbon does not collapse into a thin twisted edge.
  for(let i=0;i<backDirs.length;i++)frame.dirs[i].toArray(directionNow,3*i);
  const push=new Float32Array(backDirs.length),isTransition=r=>r<pinned[0]||r>pinned[1];
  for(let r=firstOuter;r<=lastOuter;r++)if(isTransition(r)){
   const i=r-firstOuter,j0=4*(rs+r*columns);
   for(let k=0;k<=4;k++){let col=k>>1,frac=(k%2)*.5;const a=j0+4*col,b=j0+4*Math.min(columns-1,col+1);
    const x=sol[a]*(1-frac)+sol[b]*frac,y=sol[a+1]*(1-frac)+sol[b+1]*frac,z=sol[a+2]*(1-frac)+sol[b+2]*frac;
    push[i]=Math.max(push[i],bodySupport(x,y,z,i));
    if(r<lastOuter&&isTransition(r+1)){
     const step=4*columns,xx=(x+sol[a+step]*(1-frac)+sol[b+step]*frac)*.5,yy=(y+sol[a+step+1]*(1-frac)+sol[b+step+1]*frac)*.5,zz=(z+sol[a+step+2]*(1-frac)+sol[b+step+2]*frac)*.5;
     const vv=bodySupport(xx,yy,zz,i);push[i]=Math.max(push[i],vv);push[i+1]=Math.max(push[i+1],vv);
    }
   }
  }
  for(let i=0;i<push.length;i++){const r=i+firstOuter;if(!isTransition(r))continue;
   const delta=Math.max(push[i],.55*(push[i-1]||0),.55*(push[i+1]||0));if(!delta)continue;
   for(let c=0;c<columns;c++){const h=4*(rs+r*columns+c);for(let j=0;j<3;j++)sol[h+j]+=delta*directionNow[3*i+j];}
  }
 }
 // Free scarf tips occasionally meet the rear of a flexed knee. They have no
 // attachment here: apply only local outward corrections inside a moving leg envelope.
 const joints=['l','r'].map(side=>['thigh','calf','foot','ball'].map(k=>actor.getObjectByName(k+'_'+side)));
 function legCaps(){
  const caps=[];for(const leg of joints){let [h,k,a,t]=leg.map(b=>b?.getWorldPosition(new T.Vector3()));
   if(!h||!k||!a)throw Error('Missing Aera leg joints for ribbon contact');
   // Taper radii along the limb; avoid inflating the ankle or knee to thigh girth.
   const top=h.clone().lerp(k,.16),q1=h.clone().lerp(k,.48),q2=k.clone().lerp(a,.32),q3=k.clone().lerp(a,.76);
   for(const [x,y,r0,r1] of [[top,q1,.116,.093],[q1,k,.093,.077],[k,q2,.077,.075],[q2,q3,.075,.047],[q3,a,.047,.038],...(t?[[a,t,.041,.034]]:[])])caps.push([x.x,x.y,x.z,y.x-x.x,y.y-x.y,y.z-x.z,r0,r1,1/Math.max(.000001,x.distanceToSquared(y))]);
  }return caps;
 }
 function guardTips(sol,caps){
  for(let iter=0;iter<2;iter++)for(let r=0;r<rows;r++)if(r<firstOuter||r>lastOuter){
   let max=0,dx=0,dy=0,dz=0;const st=4*(rs+r*columns);
   for(let k=0;k<=4;k++){const j=k>>1,w=(k%2)*.5,a=st+4*j,b=st+4*Math.min(j+1,columns-1);
    const x=sol[a]*(1-w)+sol[b]*w,y=sol[a+1]*(1-w)+sol[b+1]*w,z=sol[a+2]*(1-w)+sol[b+2]*w;
    for(const c of caps){const t=Math.max(0,Math.min(1,((x-c[0])*c[3]+(y-c[1])*c[4]+(z-c[2])*c[5])*c[8])),X=x-c[0]-c[3]*t,Y=y-c[1]-c[4]*t,Z=z-c[2]-c[5]*t,dist=Math.hypot(X,Y,Z),over=c[6]+(c[7]-c[6])*t-dist;
     if(over>max&&dist>1e-7){max=over;const f=over/dist;dx=X*f;dy=Y*f;dz=Z*f;}
    }
   }
   if(max)for(let j=0;j<columns;j++){const h=st+4*j;sol[h]+=dx;sol[h+1]+=dy;sol[h+2]+=dz;}
  }
 }
 for(const [bone,q] of saved)bone.quaternion.copy(q);actor.updateWorldMatrix(true,true);
 const unique=[...new Set(refs.flatMap(x=>x.vids))],map=new Map(unique.map((x,i)=>[x,i]));for(const ref of refs)ref.ids=ref.vids.map(i=>map.get(i));
 function evaluate(target){
  const posed=unique.map(sampler),frame=[];
  for(const {id,ids:[i,j,k],weights:[wa,wb,wc],w:blend,pin} of refs){
   tri.set(posed[i],posed[j],posed[k]);tri.getNormal(n);cj.copy(posed[i]).multiplyScalar(wa).addScaledVector(posed[j],wb).addScaledVector(posed[k],wc).addScaledVector(n,pin?.0055:.007);
   const h=3*id;for(let q=0;q<3;q++)target[h+q]+=blend*(cj.getComponent(q)-target[h+q]);frame.push([id,blend,pin,...cj.toArray(),...n.toArray()]);
  }prepareSurfaces();frame.legs=legCaps();frame.surfaces=patches.map(p=>p.packed.slice());frame.dirs=backDirs.map(v=>v.clone().transformDirection(spine.matrixWorld));return frame;
 }
 function finish(sol,frame){for(const [i,blend,pin,x,y,z,nx,ny,nz] of frame){
  const h=4*i,dx=sol[h]-x,dy=sol[h+1]-y,dz=sol[h+2]-z,r=dx*nx+dy*ny+dz*nz;
  const tx=dx-r*nx,ty=dy-r*ny,tz=dz-r*nz,ts=pin?0:Math.min(1,.003/Math.max(.000001,Math.hypot(tx,ty,tz))),rad=pin?0:Math.min(.007,Math.max(0,r));
  sol[h]+=blend*(x+rad*nx+tx*ts-sol[h]);sol[h+1]+=blend*(y+rad*ny+ty*ts-sol[h+1]);sol[h+2]+=blend*(z+rad*nz+tz*ts-sol[h+2]);
 }guardPatches=frame.surfaces;guardShoulders(sol,frame);guardTips(sol,frame.legs);}
 return {evaluate,finish};
}
