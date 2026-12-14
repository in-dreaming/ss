// Apply once, after the garment's original NeDO and contact-finish updates for this pose.
// Surface normals rotate with the patch. Body mesh, UVs and material visibility are untouched.
async function unpack(bytes){
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 return new Uint16Array(await new Response(stream).arrayBuffer());
}
export async function loadContactRepair(garment,base=new URL('.',import.meta.url)){
 const get=async name=>{const r=await fetch(new URL(name,base));if(!r.ok)throw Error('Missing contact repair asset '+name);return r;};
 const m=await(await get('cache.json')).json();if(m.schema!=='feitian-render-contact/1'||!m.frameCount||!m.nodes?.length)throw Error('Invalid contact repair manifest');
 const bytes=new Uint8Array(await(await get(m.file)).arrayBuffer());
 if(crypto.subtle){const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),hex=Array.from(digest,v=>v.toString(16).padStart(2,'0')).join('');
   if(hex!==m.sha256)throw Error('Contact repair manifest/cache checksum mismatch');}
 async function decode(blocks){const chunks=[];for(let start=0;start<blocks.length;start+=4)chunks.push(...await Promise.all(blocks.slice(start,start+4).map(async b=>{
   if(b.offset+b.size>bytes.length)throw Error('Truncated contact repair cache');
   const words=await unpack(bytes.subarray(b.offset,b.offset+b.size)),records=b.frameOffsets.at(-1);
   if(words.length!==records*4)throw Error('Invalid contact repair block length');const signed=new Int16Array(words.buffer,words.byteOffset,words.length);
   return {b,records,words,signed};
 })));return chunks;}
 const chunks=await decode(m.blocks),extra=m.fractional,knots=extra?await decode(extra.blocks):[],intervals=new Map();
 if(extra)for(const [i,t] of extra.frames.entries()){
   const l=Math.floor(t);if(!Number.isFinite(t)||l<0||l>=m.frameCount-1||l===t||(i&&extra.frames[i-1]>=t))throw Error('Invalid fractional contact key');
   if(!intervals.has(l))intervals.set(l,[]);intervals.get(l).push({i,t});
 }
 const n=m.vertexCount,parts=[],part=new Uint16Array(n),index=new Uint32Array(n),adj=Array.from({length:n},()=>[]),faces=[];
 let k=0;
 for(const [pi,item] of m.nodes.entries()){
   const mesh=garment.group.getObjectByName(item.name),pos=mesh?.geometry?.attributes.position,nor=mesh?.geometry?.attributes.normal;
   if(!pos||!nor||!mesh.geometry.index)throw Error('Missing repaired garment part '+item.name);
   const inv=new Int32Array(pos.count).fill(-1);
   for(const vi of item.vertices){if(!Number.isInteger(vi)||vi<0||vi>=pos.count||inv[vi]>=0)throw Error('Invalid render vertex ID');
     inv[vi]=k;part[k]=pi;index[k]=vi;k++;}
   const ix=mesh.geometry.index.array;
   for(let f=0;f<ix.length;f+=3){const a=ix[f],b=ix[f+1],c=ix[f+2],va=inv[a],vb=inv[b],vc=inv[c];if(va<0&&vb<0&&vc<0)continue;
     const id=faces.length;faces.push([pi,a,b,c,va,vb,vc]);if(va>=0)adj[va].push(id);if(vb>=0)adj[vb].push(id);if(vc>=0)adj[vc].push(id);}
   parts.push({pos,nor});
 }
 if(k!==n)throw Error('Repair map vertex count mismatch');
 const dx=new Float32Array(n*3),dmark=new Int32Array(n),fmark=new Int32Array(faces.length),nmark=new Int32Array(n),normalA=new Float32Array(n*3),normalB=new Float32Array(n*3);
 let stamp=0;const active=[],activeFaces=[],normalIds=[];
 function add(frame,weight,source=chunks){if(weight<.0000001)return;const c=source[Math.floor(frame/m.blockFrames)],i=frame-c.b.start,r=c.records;
   let id=0;const factor=m.unit*weight;for(let t=c.b.frameOffsets[i],end=c.b.frameOffsets[i+1];t<end;t++){
     id+=c.words[t];if(dmark[id]!==stamp){dmark[id]=stamp;active.push(id);dx[id*3]=dx[id*3+1]=dx[id*3+2]=0;}
     dx[id*3]+=c.signed[t+r]*factor;dx[id*3+1]+=c.signed[t+2*r]*factor;dx[id*3+2]+=c.signed[t+3*r]*factor;
   }
 }
 function apply(seconds){
   if(!Number.isFinite(seconds))throw Error('Invalid contact sample time');stamp++;active.length=activeFaces.length=normalIds.length=0;
   const f=Math.max(0,Math.min(m.frameCount-1,seconds/m.frameTime)),l=Math.floor(f),frac=f-l;add(l,1-frac);if(frac)add(Math.min(l+1,m.frameCount-1),frac);
   if(frac&&intervals.has(l)){
     const span=intervals.get(l);let j=0;while(j<span.length&&span[j].t<=f)j++;
     const a=span[j-1],b=span[j],ta=a?a.t:l,tb=b?b.t:l+1,w=(f-ta)/(tb-ta);
     if(a)add(a.i,1-w,knots);if(b)add(b.i,w,knots);
   }
   for(const id of active){for(const fi of adj[id])if(fmark[fi]!==stamp){fmark[fi]=stamp;activeFaces.push(fi);}}
   for(const fi of activeFaces){const a=faces[fi];for(let j=4;j<=6;j++){const vi=a[j];if(vi>=0&&nmark[vi]!==stamp){nmark[vi]=stamp;normalIds.push(vi);const z=vi*3;normalA[z]=normalA[z+1]=normalA[z+2]=normalB[z]=normalB[z+1]=normalB[z+2]=0;}}}
   function sumNormals(array){for(const fi of activeFaces){const a=faces[fi],p=parts[a[0]].pos.array,ka=a[1]*3,kb=a[2]*3,kc=a[3]*3;
     const ux=p[kb]-p[ka],uy=p[kb+1]-p[ka+1],uz=p[kb+2]-p[ka+2],vx=p[kc]-p[ka],vy=p[kc+1]-p[ka+1],vz=p[kc+2]-p[ka+2];
     const x=uy*vz-uz*vy,y=uz*vx-ux*vz,z=ux*vy-uy*vx;for(let j=4;j<=6;j++){const v=a[j]*3;if(v>=0){array[v]+=x;array[v+1]+=y;array[v+2]+=z;}}
   }}
   sumNormals(normalA);
   for(const id of active){const p=parts[part[id]].pos.array,vi=index[id]*3,di=id*3;p[vi]+=dx[di];p[vi+1]+=dx[di+1];p[vi+2]+=dx[di+2];}
   sumNormals(normalB);
   for(const id of normalIds){const a=id*3,la=Math.hypot(normalA[a],normalA[a+1],normalA[a+2]),lb=Math.hypot(normalB[a],normalB[a+1],normalB[a+2]);if(Math.min(la,lb)<1e-10)continue;
     const ax=normalA[a]/la,ay=normalA[a+1]/la,az=normalA[a+2]/la,bx=normalB[a]/lb,by=normalB[a+1]/lb,bz=normalB[a+2]/lb;
     const u=ay*bz-az*by,v=az*bx-ax*bz,w=ax*by-ay*bx,h=1+ax*bx+ay*by+az*bz;if(h<.02)continue;
     const no=parts[part[id]].nor.array,vi=index[id]*3,x=no[vi],y=no[vi+1],z=no[vi+2],cx=v*z-w*y,cy=w*x-u*z,cz=u*y-v*x;
     no[vi]=x+cx+(v*cz-w*cy)/h;no[vi+1]=y+cy+(w*cx-u*cz)/h;no[vi+2]=z+cz+(u*cy-v*cx)/h;
   }
   if(active.length)for(const q of parts){q.pos.needsUpdate=true;q.nor.needsUpdate=true;}
   return active.length;
 }
 return {apply,meta:m};
}
