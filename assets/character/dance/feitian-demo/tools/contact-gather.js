// Browser side of the independent contact audit. Save the exact renderer skinning inputs and
// the deformed high-resolution garment samples. The audit never uses solver capsules for depth.
function base64(bytes){let s='';for(let i=0;i<bytes.byteLength;i+=24576)s+=String.fromCharCode(...bytes.subarray(i,i+24576));return btoa(s);}
function toBytes(arr){return new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);}
export function mount(app){
  const {actor,garment,T,step}=app, ms=[];actor.traverse(m=>{if(m.isSkinnedMesh && /^(Body|Face) skin$/.test(m.material?.name))ms.push(m);});
  if(ms.length!==2)throw Error('Expected both skin surfaces, got '+ms.length);
  if(ms[0].skeleton!==ms[1].skeleton && !ms[0].skeleton.bones.every((b,i)=>b===ms[1].skeleton.bones[i]))throw Error('Different skeletons');
  const sk=ms[0].skeleton, regions=['band','leftSleeve','rightSleeve'], transforms=()=>ms.map(m=>Array.from(new T.Matrix4().multiplyMatrices(m.matrixWorld,m.bindMatrixInverse).elements));
  function staticData(){
    app.seek(0);const samples=garment.getAuditSamples();
    return {joints:sk.bones.length,counts:regions.map(k=>samples[k].length/3),regions,meshes:ms.map(m=>{
      const attr=(k,n,C)=>{const a=m.geometry.attributes[k],out=new C(a.count*n);for(let i=0;i<a.count;i++)for(let j=0;j<n;j++)out[i*n+j]=a.getComponent(i,j);return base64(toBytes(out));};
      const probes=[0,123,3653,12345].filter(i=>i<m.geometry.attributes.position.count).map(i=>[i,...m.getVertexPosition(i,new T.Vector3()).applyMatrix4(m.matrixWorld).toArray()]);return {name:m.name,probes,base:attr('position',3,Float32Array),w:attr('skinWeight',4,Float32Array),j:attr('skinIndex',4,Uint16Array),i:base64(toBytes(new Uint32Array(m.geometry.index.array))),bind:Array.from(m.bindMatrix.elements)};
    })};
  }
  function batch(frames){
    const parts=[];for(const frame of frames){
      app.apply(frame*step,false);sk.update();const a=garment.getAuditSamples();parts.push(sk.boneMatrices.slice(0,sk.bones.length*16));parts.push(...transforms().map(x=>new Float32Array(x)));parts.push(...regions.map(k=>new Float32Array(a[k])));
    }
    const bytes=new Uint8Array(parts.reduce((n,a)=>n+a.byteLength,0));let off=0;for(const a of parts){bytes.set(toBytes(a),off);off+=a.byteLength;}return base64(bytes);
  }
  return {staticData,batch};
}


