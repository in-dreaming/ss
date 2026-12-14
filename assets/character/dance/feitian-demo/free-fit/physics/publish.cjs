// Publish a complete staged fit back into THIS directory. The old Hanfu cache is never addressed.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const source=path.resolve(process.argv[2]||''),dst=__dirname,hash=b=>crypto.createHash('sha256').update(b).digest('hex');
if(!process.argv[2]||source===dst)throw Error('Usage: node publish.cjs STAGED_CACHE_DIRECTORY');
const js=fs.readFileSync(path.join(source,'cache.json')),m=JSON.parse(js);
assert.equal(m.file,'positions.i16.bin');assert.equal(m.model,'tiny_nedo_v3_w32');assert.equal(m.frameCount,745);assert.equal(m.fixture,false);
assert.deepEqual(m.regions,['skirt','ribbon']);assert.ok(m.surfaceFinish);assert.ok(m.surfaceFinish.maxAdditionalOffsetMm<=120.2);
const b=fs.readFileSync(path.join(source,m.file));assert.equal(b.byteLength,m.frameCount*m.vertexCount*6);assert.equal(hash(b),m.sha256);
for(const [file,digest] of Object.entries(m.inputs)){assert.equal(hash(fs.readFileSync(path.resolve(dst,file))),digest,'Stale bake: '+file);}
for(const key of ['positions.i16.bin','cache.json'])fs.writeFileSync(path.join(dst,key+'.new'),key==='cache.json'?js:b);
for(const key of ['positions.i16.bin','cache.json'])fs.renameSync(path.join(dst,key+'.new'),path.join(dst,key));
console.log(m.sha256);
