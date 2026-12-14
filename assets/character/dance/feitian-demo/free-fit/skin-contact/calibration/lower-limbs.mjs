// Compact world-space triangles of the actual Aera skin used to render both lower limbs.
// The topology uses original mesh vertices; both the collider and the dancer may be transformed.
export async function createLowerLimbCollider(T, actor, { topologyURL=new URL('./topology.json',import.meta.url) }={}) {
  const response=await fetch(topologyURL);if(!response.ok)throw Error(`Lower-limb topology unavailable (${response.status})`);
  const map=await response.json();if(map.schema!=='ss-aera-lower-limb-skin/1')throw Error('Unexpected lower-limb surface format');
  const bodyList=[];actor.traverse(o=>{if(o.isSkinnedMesh&&o.material?.name===map.material)bodyList.push(o)});
  if(bodyList.length!==1)throw Error('Expected exactly one Aera Body skin mesh');
  const body=bodyList[0],g=body.geometry,skin=body.skeleton,index=g.index,p=g.attributes.position,j=g.attributes.skinIndex,w=g.attributes.skinWeight;
  if(!index||!j||!w||p.count!==map.bodyVertexCount||index.count!==3*map.bodyTriangleCount)throw Error('Actor skin topology differs from Aera calibration');
  const sourceVertexIds=Uint32Array.from(map.sourceVertexIds),sourceFaceIds=Uint32Array.from(map.sourceFaceIds),indices=Uint32Array.from(map.indices),regions=Uint8Array.from(map.regions),regionNames=Object.freeze(map.regionNames.slice());
  if(indices.length!==3*sourceFaceIds.length||regions.length!==sourceFaceIds.length)throw Error('Invalid lower-limb face table');
  for(let i=0;i<indices.length;i++)if(index.getX(3*sourceFaceIds[i/3|0]+i%3)!==sourceVertexIds[indices[i]])throw Error('Aera surface indices have changed');
  const n=sourceVertexIds.length,base=new Float64Array(3*n),js=new Uint16Array(4*n),ws=new Float64Array(4*n),boneIds=new Set();
  const mat=new T.Matrix4(),world=new T.Matrix4(),tmp=new T.Vector3(),palette=new Float64Array(16*skin.bones.length),positions=new Float32Array(3*n),previousPositions=new Float32Array(3*n);
  for(let i=0;i<n;i++){const id=sourceVertexIds[i];tmp.fromBufferAttribute(p,id).applyMatrix4(body.bindMatrix).toArray(base,3*i);for(let k=0;k<4;k++){const a=4*i+k;js[a]=j.getComponent(id,k);ws[a]=w.getComponent(id,k);if(ws[a])boneIds.add(js[a]);}}
  const active=Array.from(boneIds),sets=regionNames.map(()=>new Set());for(let i=0;i<indices.length;i++)sets[regions[i/3|0]].add(indices[i]);
  const regionVertices=sets.map(s=>Uint32Array.from(s)),bounds=regionNames.map(()=>new T.Box3());let initialized=false;
  function sample({reset=false,updateWorld=true}={}){
    if(initialized&&!reset)previousPositions.set(positions);
    if(updateWorld){actor.updateWorldMatrix(true,false);actor.updateMatrixWorld(true);}
    // Use Three's authoritative sampling when animated blend shapes supply an additional displacement.
    if(body.morphTargetInfluences?.some(x=>x!==0)){
      for(let i=0;i<n;i++)body.getVertexPosition(sourceVertexIds[i],tmp).applyMatrix4(body.matrixWorld).toArray(positions,3*i);
    }else{
      for(const k of active)mat.multiplyMatrices(skin.bones[k].matrixWorld,skin.boneInverses[k]).toArray(palette,16*k);
      world.multiplyMatrices(body.matrixWorld,body.bindMatrixInverse);const e=world.elements;
      for(let i=0,h=0,v=0;i<n;i++,h+=4,v+=3){const x=base[v],y=base[v+1],z=base[v+2];let X=0,Y=0,Z=0;
        for(let k=0;k<4;k++){const weight=ws[h+k];if(!weight)continue;const b=16*js[h+k];X+=weight*(palette[b]*x+palette[b+4]*y+palette[b+8]*z+palette[b+12]);Y+=weight*(palette[b+1]*x+palette[b+5]*y+palette[b+9]*z+palette[b+13]);Z+=weight*(palette[b+2]*x+palette[b+6]*y+palette[b+10]*z+palette[b+14]);}
        positions[v]=e[0]*X+e[4]*Y+e[8]*Z+e[12];positions[v+1]=e[1]*X+e[5]*Y+e[9]*Z+e[13];positions[v+2]=e[2]*X+e[6]*Y+e[10]*Z+e[14];
      }
    }
    for(let k=0;k<regionNames.length;k++){const box=bounds[k];box.makeEmpty();for(const i of regionVertices[k])box.expandByPoint(tmp.fromArray(positions,3*i));}
    if(!initialized||reset)previousPositions.set(positions);initialized=true;return positions;
  }
  sample({reset:true});return {sourceVertexIds,sourceFaceIds,indices,regions,regionNames,regionVertices,bounds,positions,previousPositions,sample};
}