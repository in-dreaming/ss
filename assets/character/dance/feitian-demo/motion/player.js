// Sample the baked Aera-local tracks without touching the character's outer fitting transform.
const here=new URL('.',import.meta.url);
export async function loadFeitian(actor, base=here){
  const url=(name)=>new URL(name,base);
  const read=async(path)=>{const r=await fetch(url(path));if(!r.ok)throw new Error('Cannot load Feitian motion '+path+' (HTTP '+r.status+')');return r;};
  const [meta,buffer]=await Promise.all([read('clip.json').then(r=>r.json()),read('feitian.bin').then(r=>r.arrayBuffer())]);
  return bindFeitian(actor,meta,buffer);
}
export function bindFeitian(actor,meta,buffer){
  const data=new Float32Array(buffer),step=3+4*meta.joints.length;
  if(meta.version!==1||data.length!==meta.frames*step)throw Error('Invalid Feitian track buffer.');
  const bones=meta.joints.map(n=>{const b=actor.getObjectByName(n);if(!b?.isBone)throw Error('Missing Aera joint '+n);return b;});
  const pelvis=bones[meta.joints.indexOf(meta.root)], q=bones[0].quaternion.clone();
  function apply(seconds){
    if(!Number.isFinite(seconds))throw TypeError('Expected a finite motion time.');
    const f=Math.min(meta.frames-1,Math.max(0,seconds/meta.frameTime)),i=Math.floor(f),u=f-i;
    const a=i*step,b=Math.min(i+1,meta.frames-1)*step;
    pelvis.position.set(...[0,1,2].map(j=>data[a+j]+u*(data[b+j]-data[a+j])));
    for(let j=0;j<bones.length;j++){
      const k=3+4*j,t=bones[j].quaternion;
      t.fromArray(data,a+k);if(u>0)t.slerp(q.fromArray(data,b+k),u);t.normalize();
    }
    actor.updateWorldMatrix(true,true);
    return f;
  }
  // Standard Three AnimationClip export for users of AnimationMixer, including other ss scenes.
  // Parsing the compact shared-time buffer is optional for the normal deterministic demo path.
  function asAnimationClip(THREE){
    const times=Float32Array.from({length:meta.frames},(_,i)=>i*meta.frameTime);
    const copy=(start,count)=>{const out=new Float32Array(meta.frames*count);for(let f=0;f<meta.frames;f++)out.set(data.subarray(f*step+start,f*step+start+count),f*count);return out;};
    const tracks=[new THREE.VectorKeyframeTrack(meta.root+'.position',times,copy(0,3))];
    meta.joints.forEach((name,i)=>tracks.push(new THREE.QuaternionKeyframeTrack(name+'.quaternion',times,copy(3+4*i,4))));
    return new THREE.AnimationClip('Feitian – Aera',meta.duration,tracks);
  }
  return {duration:meta.duration,frameCount:meta.frames,fps:1/meta.frameTime,frameTime:meta.frameTime,apply,asAnimationClip,joints:meta.joints.slice()};
}
