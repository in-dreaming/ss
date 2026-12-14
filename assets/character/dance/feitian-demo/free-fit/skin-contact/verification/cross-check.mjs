// Independent double-precision segment/triangle test on the calibrated render surface.
import fs from 'node:fs';import p from 'node:path';import {fileURLToPath} from 'node:url';const __dirname=p.dirname(fileURLToPath(import.meta.url));
export function run(dir,out,target="lower"){const m=JSON.parse(fs.readFileSync(p.join(dir,'meta.json'))),cal=JSON.parse(fs.readFileSync(p.join(__dirname,'../calibration/topology.json'))),blob=fs.readFileSync(p.join(dir,'capture.bin')),raw=new Float32Array(blob.buffer,blob.byteOffset,blob.byteLength/4);
const unpack=(b,T)=>{const v=Buffer.from(b,'base64');return new T(v.buffer,v.byteOffset,v.byteLength/T.BYTES_PER_ELEMENT)};
const pos=unpack(m.base,Float32Array),j=unpack(m.j,Uint16Array),w=unpack(m.w,Float32Array),bind=m.bind;
if(target==='thigh'){
 const codes=m.boneNames.map(b=>{b=b.toLowerCase();const side=b.endsWith('_l')?0:b.endsWith('_r')?1:-1;if(side<0)return 0;if(['upperarm','lowerarm','hand','wrist','pinky','middle','index','ring','thumb'].some(s=>b.includes(s)))return 1+side;if(b.includes('thigh'))return 3+side;return 0;});
 const weights=new Float32Array(pos.length/3*5);for(let i=0;i<j.length;i++)weights[5*(i>>2)+codes[j[i]]]+=w[i];let idx=unpack(m.i,Uint32Array);const v=new Map,verts=[],indices=[],region=[];for(let i=0;i<idx.length;i+=3){let best=-1,tag=-1;for(let k=0;k<5;k++){let val=weights[idx[i]*5+k]+weights[idx[i+1]*5+k]+weights[idx[i+2]*5+k];if(val>best){best=val;tag=k;}}if(tag!==3&&tag!==4)continue;region.push(tag===3?0:5);for(const b of [idx[i],idx[i+1],idx[i+2]]){if(!v.has(b)){v.set(b,verts.length);verts.push(b)}indices.push(v.get(b));}}
 cal.indices=indices;cal.sourceVertexIds=verts;cal.regions=region;
}
const btri=cal.indices,bs=cal.sourceVertexIds,st=unpack(m.parts[1].idx,Uint32Array),ll=cal.regions,nb=m.boneNames.length,n=bs.length,ts=m.times,stride=raw.length/ts.length,world=nb*16,cloth=nb*16+16+3*m.jointNames.length+3*m.parts[0].n;
const xy=new Float64Array(n*3),bb=new Float64Array((btri.length/3)*6),rowCli=[];
function segTri(x,ia,ib,y,ia0,ib0,ic0){
 const a=ia*3,b=ib*3,o=ia0*3,u=ib0*3,v=ic0*3,dx=x[b]-x[a],dy=x[b+1]-x[a+1],dz=x[b+2]-x[a+2],ex=y[u]-y[o],ey=y[u+1]-y[o+1],ez=y[u+2]-y[o+2],fx=y[v]-y[o],fy=y[v+1]-y[o+1],fz=y[v+2]-y[o+2],px=dy*fz-dz*fy,py=dz*fx-dx*fz,pz=dx*fy-dy*fx,D=ex*px+ey*py+ez*pz;
 if(Math.abs(D)<1e-14)return false;const sx=x[a]-y[o],sy=x[a+1]-y[o+1],sz=x[a+2]-y[o+2],b1=(sx*px+sy*py+sz*pz)/D;if(b1 < -1e-8 ||b1>1+1e-8)return false;
 const qx=sy*ez-sz*ey,qy=sz*ex-sx*ez,qz=sx*ey-sy*ex,b2=(dx*qx+dy*qy+dz*qz)/D;if(b2< -1e-8 ||b1+b2>1+1e-8)return false;const th=(fx*qx+fy*qy+fz*qz)/D,el=Math.hypot(dx,dy,dz)*1000;return el>.1&&th>.05/el&&th<1-.05/el;
}
function code(a,b){return Math.min(a,b)*65536+Math.max(a,b)}
for(let f=0;f<ts.length;f++){const base=f*stride,bm=raw.subarray(base,base+nb*16),wm=raw.subarray(base+world,base+world+16),sk=raw.subarray(base+cloth,base+stride);
 for(let ci=0;ci<n;ci++){const id=bs[ci],x=pos[3*id],y=pos[3*id+1],z=pos[3*id+2],X=x*bind[0]+y*bind[4]+z*bind[8]+bind[12],Y=x*bind[1]+y*bind[5]+z*bind[9]+bind[13],Z=x*bind[2]+y*bind[6]+z*bind[10]+bind[14];let u=0,v=0,h=0,W=0;for(let k=id*4;k<id*4+4;k++){let wj=w[k];if(!wj)continue;const b=16*j[k];u+=wj*(X*bm[b]+Y*bm[b+4]+Z*bm[b+8]+bm[b+12]);v+=wj*(X*bm[b+1]+Y*bm[b+5]+Z*bm[b+9]+bm[b+13]);h+=wj*(X*bm[b+2]+Y*bm[b+6]+Z*bm[b+10]+bm[b+14]);W+=wj*(X*bm[b+3]+Y*bm[b+7]+Z*bm[b+11]+bm[b+15]);}
 xy[3*ci]=u*wm[0]+v*wm[4]+h*wm[8]+W*wm[12];xy[3*ci+1]=u*wm[1]+v*wm[5]+h*wm[9]+W*wm[13];xy[3*ci+2]=u*wm[2]+v*wm[6]+h*wm[10]+W*wm[14];}
 for(let k=0;k<btri.length;k+=3){let o=2*k,a=btri[k]*3,b=btri[k+1]*3,c=btri[k+2]*3;for(let z=0;z<3;z++){bb[o+z]=Math.min(xy[a+z],xy[b+z],xy[c+z]);bb[o+3+z]=Math.max(xy[a+z],xy[b+z],xy[c+z]);}}
 const buckets=new Map, hcell=.035, key=(a,b,c)=>a*16777216+b*4096+c, nbt=btri.length/3, seen=new Int32Array(nbt); let stamp=0;
 for(let i=0;i<nbt;i++){let k=6*i;for(let x=Math.floor(bb[k]/hcell);x<=Math.floor(bb[k+3]/hcell);x++)for(let y=Math.floor(bb[k+1]/hcell);y<=Math.floor(bb[k+4]/hcell);y++)for(let z=Math.floor(bb[k+2]/hcell);z<=Math.floor(bb[k+5]/hcell);z++){let id=key(x,y,z),v=buckets.get(id);if(v)v.push(i);else buckets.set(id,[i]);}}
 const hbody=[new Set,new Set],hcloth=[new Set,new Set];
 for(let q=0;q<st.length;q+=3){const c1=st[q],c2=st[q+1],c3=st[q+2],a=3*c1,b=3*c2,c=3*c3;const x1=Math.min(sk[a],sk[b],sk[c])-.000001,x2=Math.max(sk[a],sk[b],sk[c])+.000001,y1=Math.min(sk[a+1],sk[b+1],sk[c+1])-.000001,y2=Math.max(sk[a+1],sk[b+1],sk[c+1])+.000001,z1=Math.min(sk[a+2],sk[b+2],sk[c+2])-.000001,z2=Math.max(sk[a+2],sk[b+2],sk[c+2])+.000001;
 const cand=[];++stamp;for(let x=Math.floor(x1/hcell);x<=Math.floor(x2/hcell);x++)for(let y=Math.floor(y1/hcell);y<=Math.floor(y2/hcell);y++)for(let z=Math.floor(z1/hcell);z<=Math.floor(z2/hcell);z++){let arr=buckets.get(key(x,y,z));if(arr)for(const i of arr)if(seen[i]!==stamp){seen[i]=stamp;cand.push(i);}}
 for(const i of cand){let d=6*i;if(bb[d]>x2||bb[d+3]<x1||bb[d+1]>y2||bb[d+4]<y1||bb[d+2]>z2||bb[d+5]<z1)continue;const sd=ll[i]<5?0:1,i3=3*i,e=btri[i3],g=btri[i3+1],h=btri[i3+2];for(const [u,v] of [[c1,c2],[c2,c3],[c3,c1]])if(segTri(sk,u,v,xy,e,g,h))hcloth[sd].add(code(u,v));for(const [u,v] of [[e,g],[g,h],[h,e]])if(segTri(xy,u,v,sk,c1,c2,c3))hbody[sd].add(code(u,v));}}
 rowCli.push({t:ts[f],skirt:{left:{garmentEdges:hcloth[0].size,skinEdges:hbody[0].size},right:{garmentEdges:hcloth[1].size,skinEdges:hbody[1].size}}});}
fs.writeFileSync(out,JSON.stringify({sourceSha256:m.manifest,target,triangles:btri.length/3,method:'Independent double-precision Möller–Trumbore bounded segment intersections, real source lower-limb triangles on both sides. Does not test occupancy or depth.',rows:rowCli}));
}
if(typeof process!=='undefined' && process.argv?.[1] && p.resolve(process.argv[1])===fileURLToPath(import.meta.url))run(...process.argv.slice(2));
