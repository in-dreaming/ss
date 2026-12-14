import * as T from 'three';

// Reversible display mask based on the upper edge of the actual garment.
// The mesh inside the GLB stays intact, including all skin weights.
export function garmentMask(cloth,meshes,pivot) {
  const bins=360,map=new Float32Array(bins),v=new T.Vector3();
  const polar=(x,z)=>(Math.round((Math.atan2(x-pivot.x,z-pivot.z)+Math.PI)/(2*Math.PI)*bins)+bins)%bins;
  cloth.updateWorldMatrix(true,true);
  cloth.traverse(m=>{if(!m.isMesh)return;const p=m.geometry.attributes.position;
    for(let i=0;i<p.count;i++){v.fromBufferAttribute(p,i).applyMatrix4(m.matrixWorld);if(v.y<1.00)continue;
      const j=polar(v.x,v.z);map[j]=Math.max(map[j],v.y);
    }
  });
  const edge=Array.from(map,(_,i)=>Math.max(...Array.from({length:9},(_,j)=>map[(i+j-4+bins)%bins])));
  const changed=[];
  for(const m of meshes){
    if(!m.isSkinnedMesh||!/skin/i.test(m.material?.name||'')||!m.geometry.index)continue;
    const g=m.geometry,count=g.attributes.position.count,hide=new Uint8Array(count),w=g.attributes.skinWeight,idx=g.attributes.skinIndex;
    const isHand=m.skeleton.bones.map(b=>/^(hand|thumb|index|middle|ring|pinky|little|wrist)(_|[0-9])/i.test(b.name));
    for(let i=0;i<count;i++){
      m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld);
      if(v.y>1.48)continue;
      if(Math.abs(v.x)>.12 && v.y<.97 && [0,1,2,3].some(c=>w.getComponent(i,c)>.09&&isHand[idx.getComponent(i,c)]))continue;
      const r=Math.hypot(v.x-pivot.x,v.z-pivot.z);
      const anterior=v.z>-.022;
      if(Math.abs(v.x)<.052 && v.z<-.054 && v.y<1.441){hide[i]=1;continue;}
      // Preserve the exposed chest between the two lapels, and the neck above the rear collar.
      if(anterior && v.y>1.24 && Math.abs(v.x-pivot.x)<.100)continue;
      if(!anterior && v.y>1.465 && r<.060)continue;
      hide[i]=+(v.y<edge[polar(v.x,v.z)]-.0005||v.y<1.15);
    }
    const original=g.index,keep=[],ind=original.array;
    for(let k=0;k<ind.length;k+=3){const a=ind[k],b=ind[k+1],c=ind[k+2];if(hide[a]+hide[b]+hide[c]<2)keep.push(a,b,c);}
    if(keep.length!==ind.length)changed.push({g,original,clipped:new T.BufferAttribute(new ind.constructor(keep),1),name:m.name,removed:(ind.length-keep.length)/3});
  }
  return {counts:changed.map(({name,removed})=>({name,removed})),apply:on=>{for(const q of changed)q.g.setIndex(on?q.clipped:q.original);}};
}
