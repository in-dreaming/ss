// Positions are a residual against this frame's animated garment guides, in world metres.
export async function loadClothCache(base=new URL('./',import.meta.url)){
 const meta=await fetch(new URL('cache.json',base)).then(r=>{if(!r.ok)throw Error('Missing NeDO bake manifest');return r.json()});
 const data=await fetch(new URL(meta.file,base)).then(r=>{if(!r.ok)throw Error('Missing NeDO vertex cache');return r.arrayBuffer()});
 if(meta.schema!=='ss-feitian-nedo/1'||data.byteLength!==meta.frameCount*meta.vertexCount*3*2)throw Error('Invalid NeDO bake');
 const values=new Int16Array(data),stride=meta.vertexCount*3;
 return {...meta,apply(time,targets,out){
   if(targets.length!==stride||out.length!==stride)throw Error('Proxy does not match cache');
   const f=Math.max(0,Math.min(meta.frameCount-1,time/meta.frameTime)),a=Math.floor(f),b=Math.min(a+1,meta.frameCount-1),w=f-a;
   for(let i=0;i<stride;i++)out[i]=targets[i]+(values[a*stride+i]*(1-w)+values[b*stride+i]*w)*meta.metresPerUnit;
   return out;
 }};
}
