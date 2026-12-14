/* High-res transfer. Dynamic garment triangles follow fixed material coordinates on the
   simulated sheets. Fitted pieces are mounted on barycentric Aera skin triangles. */
export async function buildRenderParts(T,actor,srcScene,group,read,proxy){
 if(!srcScene)throw Error('Feitian source mesh is required');
 const [meta,buf]=await Promise.all([read('transfer.json'),read('transfer.bin','buffer')]);
 let body;actor.traverse(o=>{if(o.isSkinnedMesh&&o.material?.name==='Body skin')body=o;});if(!body)throw Error('Cannot find full Aera body skin');
 // These four stitched vertices end under the waistband. Their free-edge neighbors
 // below the stitch still follow the left lip. The bind triangle is sampled on
 // the independent 66-point waist guide, so opening the right panel cannot
 // drag these stitches across the slit or leave the skirt unsupported.
 const sewnWaistCorners=new Map([[185,[32,65,64,0.16656266152858734,0.0]],[334,[31,32,64,0.9999997019767761,0.0]],[454,[31,32,64,0.9999997019767761,0.0]],[455,[32,65,64,0.16656266152858734,0.0]]]);
 const parts=[],needed=new Set(),tmp=new T.Vector3(),matCache=new Map();
 function mesh(name,geo,mat){
  const out=new T.Mesh(geo,mat);out.name=name;out.frustumCulled=false;group.add(out);
  const xyz=new T.BufferAttribute(new Float32Array(geo.attributes.position.count*3),3);xyz.setUsage(T.DynamicDrawUsage);geo.setAttribute('position',xyz);
  geo.setAttribute('normal',new T.BufferAttribute(new Float32Array(xyz.array.length),3).setUsage(T.DynamicDrawUsage));return out;
 }
 srcScene.traverse(src=>{
  if(!src.isMesh)return;const m=meta[src.name],q=src.geometry.attributes.position;if(!m||m.n!==q.count)throw Error('Fitting transfer does not match '+src.name);
  const mat=src.material.clone();mat.side=src.name==='split-skirt'?T.FrontSide:T.DoubleSide;matCache.set(src.name,mat);
  const out=mesh(src.name,src.geometry.clone(),mat);
  if(m.kind==='belt'){
   parts.push({kind:'belt',mesh:out,n:m.n,ind:new Uint16Array(buf,m.ind,m.n),w:new Float32Array(buf,m.w,m.n),height:new Float32Array(buf,m.height,m.n),offset:new Float32Array(buf,m.distance,m.n)});return;
  }
  const type=m.kind==='body'?Uint32Array:Uint16Array,ind=new type(buf,m.ind,m.n*3);
  if(m.kind==='body') for(const v of ind)needed.add(v);
  parts.push({kind:m.kind,mesh:out,n:m.n,ind,w:new Float32Array(buf,m.w,m.n*3),offset:new Float32Array(buf,m.distance,m.n)});
 });
 if(parts.length!==4)throw Error('Expected four pieces of the CC BY Feitian costume');
 const lin=meta.lining,lid=new Uint32Array(buf,lin.ind,lin.n),ltri=new Uint32Array(buf,lin.faces,lin.ixCount);
 for(const v of lid)needed.add(v);
 const lgeom=new T.BufferGeometry();lgeom.setAttribute('position',new T.Float32BufferAttribute(new Float32Array(lin.n*3),3));lgeom.setIndex(new T.BufferAttribute(ltri,1));
 const lmat=new T.MeshStandardMaterial({color:0x422744,roughness:.88,metalness:.02,side:T.DoubleSide});const lining=mesh('dance-lining',lgeom,lmat);
 const active=Array.from(needed),ai=new Map(active.map((v,i)=>[v,i]));const bodyPositions=new Float32Array(active.length*3);
 for(const p of parts)if(p.kind==='body')p.ind=Uint32Array.from(p.ind,i=>ai.get(i));const lidx=Uint32Array.from(lid,i=>ai.get(i));
 // Use the same joint palette as the body shader, per active joint each frame rather
 // than recomputing a four-by-four matrix for every triangle attachment.
 const bind=body.bindMatrix,geom=body.geometry,base=new Float32Array(active.length*3),si=new Uint16Array(active.length*4),sw=new Float32Array(si.length);
 const skin=body.skeleton;const used=new Set(),matrix=new T.Matrix4(),palette=new Float64Array(16*skin.bones.length);
 for(let i=0;i<active.length;i++){const v=active[i];tmp.fromBufferAttribute(geom.attributes.position,v).applyMatrix4(bind).toArray(base,3*i);
  for(let j=0;j<4;j++){const k=4*i+j;si[k]=geom.attributes.skinIndex.getComponent(v,j);sw[k]=geom.attributes.skinWeight.getComponent(v,j);if(sw[k])used.add(si[k]);}}
 function sampleBody(){for(const i of used)matrix.multiplyMatrices(skin.bones[i].matrixWorld,skin.boneInverses[i]).toArray(palette,16*i);
  for(let i=0,h=0,k=0;i<active.length;i++,h+=4,k+=3){const x=base[k],y=base[k+1],z=base[k+2];let X=0,Y=0,Z=0;
   for(let j=0;j<4;j++){const w=sw[h+j];if(!w)continue;let b=si[h+j]*16;X+=w*(palette[b]*x+palette[b+4]*y+palette[b+8]*z+palette[b+12]);Y+=w*(palette[b+1]*x+palette[b+5]*y+palette[b+9]*z+palette[b+13]);Z+=w*(palette[b+2]*x+palette[b+6]*y+palette[b+10]*z+palette[b+14]);}
   bodyPositions[k]=X;bodyPositions[k+1]=Y;bodyPositions[k+2]=Z;}}
 function apply(targets,solved=targets,beltSupport=solved){
  if(solved.length!==proxy.rest.length)throw Error('Unexpected simulated garment vertex count');sampleBody();
  for(const p of parts){const g=p.mesh.geometry,d=g.attributes.position.array,v=p.kind==='proxy'?solved:bodyPositions;
   if(p.kind==='belt'){
    const cols=proxy.layout.skirt.columns;
    for(let i=0,k=0;i<p.n;i++,k+=3){const A=p.ind[i]*3,B=A+3,C=A+cols*3,D=C+3,w=p.w[i];
     const x=beltSupport[A]*(1-w)+beltSupport[B]*w,y=beltSupport[A+1]*(1-w)+beltSupport[B+1]*w,z=beltSupport[A+2]*(1-w)+beltSupport[B+2]*w;
     let ux=x-beltSupport[C]*(1-w)-beltSupport[D]*w,uy=y-beltSupport[C+1]*(1-w)-beltSupport[D+1]*w,uz=z-beltSupport[C+2]*(1-w)-beltSupport[D+2]*w;
     const tx=beltSupport[B]-beltSupport[A],ty=beltSupport[B+1]-beltSupport[A+1],tz=beltSupport[B+2]-beltSupport[A+2],rx=ty*uz-tz*uy,ry=tz*ux-tx*uz,rz=tx*uy-ty*ux;
     const ln=Math.hypot(rx,ry,rz)||1,ul=Math.hypot(ux,uy,uz)||1,h=p.height[i]/ul,r=p.offset[i]/ln;
     d[k]=x+ux*h+rx*r;d[k+1]=y+uy*h+ry*r;d[k+2]=z+uz*h+rz*r;
    }
    g.attributes.position.needsUpdate=true;g.computeVertexNormals();continue;
   }
   const waistStitches=p.mesh.name==='split-skirt'?sewnWaistCorners:null;
   for(let i=0,k=0;i<p.n;i++,k+=3){
    const stitch=waistStitches?.get(i),src=stitch?beltSupport:v;
    const A=(stitch?stitch[0]:p.ind[k])*3,B=(stitch?stitch[1]:p.ind[k+1])*3,C=(stitch?stitch[2]:p.ind[k+2])*3,b=stitch?stitch[3]:p.w[k+1],c=stitch?stitch[4]:p.w[k+2];
    const x=src[A],y=src[A+1],z=src[A+2],bx=src[B]-x,by=src[B+1]-y,bz=src[B+2]-z,cx=src[C]-x,cy=src[C+1]-y,cz=src[C+2]-z;
    const nx=by*cz-bz*cy,ny=bz*cx-bx*cz,nz=bx*cy-by*cx,h=p.offset[i]/(Math.hypot(nx,ny,nz)||1);
    d[k]=x+b*bx+c*cx+nx*h;d[k+1]=y+b*by+c*cy+ny*h;d[k+2]=z+b*bz+c*cz+nz*h;}
   g.attributes.position.needsUpdate=true;g.computeVertexNormals();
  }
  const d=lgeom.attributes.position.array;for(let i=0;i<lidx.length;i++){const a=lidx[i]*3,b=i*3;d[b]=bodyPositions[a];d[b+1]=bodyPositions[a+1];d[b+2]=bodyPositions[a+2];}
  lgeom.computeVertexNormals();const n=lgeom.attributes.normal.array;for(let i=0;i<d.length;i++)d[i]+=.0018*n[i];lgeom.attributes.position.needsUpdate=true;
 }
 function dispose(){for(const p of parts)p.mesh.geometry.dispose();for(const m of matCache.values())m.dispose();lgeom.dispose();lmat.dispose();}
 return {apply,dispose};
}
