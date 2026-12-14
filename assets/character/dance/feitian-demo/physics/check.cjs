// Inspect an existing full bake, reject stale motion/garment data and test arbitrary sampling.
const path=require('node:path'),fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const d=__dirname,m=JSON.parse(fs.readFileSync(path.join(d,'cache.json'))),data=fs.readFileSync(path.join(d,m.file)),h=x=>crypto.createHash('sha256').update(x).digest('hex');
assert.equal(h(data),m.sha256);assert.equal(data.length,m.vertexCount*m.frameCount*6);assert.equal(m.fixture,false);assert.equal(m.v3Active,true);
for(const [file,hash] of Object.entries(m.inputs||{}))assert.equal(h(fs.readFileSync(path.resolve(d,file))),hash,'Cache is stale for '+file);
const proxy=JSON.parse(fs.readFileSync(path.resolve(d,'../garment/proxy.json'))),clip=JSON.parse(fs.readFileSync(path.resolve(d,'../motion/clip.json')));
assert.equal(m.frameCount,clip.frames);assert.equal(m.vertexCount,proxy.rest.length/3);
assert.equal(h(new Float32Array(proxy.rest)),m.restSha256);assert.equal(h(new Uint32Array(proxy.indices)),m.indicesSha256);
const n=m.vertexCount,stride=n*3,res=new Int16Array(data.buffer,data.byteOffset,data.byteLength/2);
let free=0,movement=0,pins=0,maxPinnedUnits=0;
for(let f=0;f<m.frameCount;f++)for(let i=0;i<n;i++){
 const k=f*stride+3*i,v=Math.hypot(res[k],res[k+1],res[k+2])*m.metresPerUnit;
 if(proxy.pins[i]){maxPinnedUnits=Math.max(maxPinnedUnits,v/m.metresPerUnit);pins++;}
 else{free++;if(v>.001)movement++;}
}
if(!m.bodyContourSampleVertices)assert.equal(maxPinnedUnits,0);for(const s of Object.values(m.stats))assert.ok(s.pinMaxError<.00011);assert.ok(movement>free*.25);console.log(JSON.stringify({model:m.model,frames:m.frameCount,vertices:n,sha256:m.sha256,pinSamples:pins,freeSamples:free,freeSamplesMovedOver1mm:movement}));
