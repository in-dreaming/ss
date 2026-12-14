/** Apply baked contact displacement after NeDO, wrapping, stretch restoration and render transfer.
 * Offsets are world vectors on the original render vertices. The caller first rewrites their
 * base positions on every pose, so seeking, pausing or changing cloth mode never accumulates offsets. */
const digest=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),x=>x.toString(16).padStart(2,'0')).join('');
async function get(u){const r=await fetch(u);if(!r.ok)throw Error('Cannot load skin contact '+u);return r;}
export async function loadSkinContact(T,mesh,base,root=new URL('./',import.meta.url)){
 const m=await (await get(new URL('cache.json',root))).json();
 const g=mesh.geometry,p=g.attributes.position,n=p.count,F=m.sampleCount;
 if(m.schema!=='ss-skinned-skirt/1'||m.target!==mesh.name||m.baseSha256!==base.sha256||!base.v3Active||
    m.vertexCount!==n||m.frameCount!==base.frameCount||m.frameTime!==base.frameTime||
    !Number.isInteger(m.subdivisions)||m.subdivisions<1||F!==(base.frameCount-1)*m.subdivisions+1||
    !(m.metresPerUnit>0&&m.metresPerUnit<.01))throw Error('Skin-contact track does not match the garment or motion');
 const idx=Uint32Array.from(g.index.array),buf=await (await get(new URL(m.file,root))).arrayBuffer();
 if(await digest(idx)!==m.trianglesSha256||await digest(buf)!==m.sha256)throw Error('Skin-contact topology or file hash mismatch');
 const head=4*(F+1);
 if(buf.byteLength<head||(buf.byteLength-head)%8)throw Error('Truncated skin-contact track');
 const offsets=new Uint32Array(buf,0,F+1),words=new Int16Array(buf,head),ids=new Uint16Array(buf,head);
 if(offsets[0]||offsets[F]!==words.length/4)throw Error('Invalid skin-contact index');
 for(let i=0;i<F;i++){if(offsets[i]>offsets[i+1])throw Error('Invalid skin-contact span');let last=-1;for(let j=offsets[i];j<offsets[i+1];j++){const id=ids[4*j];if(id<=last||id>=n)throw Error('Invalid skirt vertex');last=id;}}
 const inv=new T.Matrix4(),v=new T.Vector3();
 function apply(time){
  let f=Math.max(0,Math.min(F-1,time/base.frameTime*m.subdivisions));if(Math.abs(f-Math.round(f))<1e-8)f=Math.round(f);
  const a=Math.floor(f),b=Math.min(F-1,a+1),s=f-a;if(offsets[a]===offsets[a+1]&&(!s||offsets[b]===offsets[b+1])) return;
  mesh.updateWorldMatrix(true,false);inv.copy(mesh.matrixWorld).invert();const e=inv.elements;
  // Merge both sparse rows so Float32 rounding happens just once per vertex.
  let i=offsets[a],j=offsets[b],ie=offsets[a+1],je=s?offsets[b+1]:j;
  while(i<ie||j<je){const l=i<ie?ids[4*i]:Infinity,r=j<je?ids[4*j]:Infinity,k=Math.min(l,r);
   const L=4*i,R=4*j,wl=l===k?(1-s)*m.metresPerUnit:0,wr=r===k?s*m.metresPerUnit:0;
   const x=(wl?wl*words[L+1]:0)+(wr?wr*words[R+1]:0),y=(wl?wl*words[L+2]:0)+(wr?wr*words[R+2]:0),z=(wl?wl*words[L+3]:0)+(wr?wr*words[R+3]:0);
   if(l===k)i++;if(r===k)j++;v.set(e[0]*x+e[4]*y+e[8]*z,e[1]*x+e[5]*y+e[9]*z,e[2]*x+e[6]*y+e[10]*z);
   const o=3*k;p.array[o]+=v.x;p.array[o+1]+=v.y;p.array[o+2]+=v.z;
  }
  p.needsUpdate=true;g.computeVertexNormals();
 }
 return {apply,sha256:m.sha256,subdivisions:m.subdivisions,sampleCount:F};
}
