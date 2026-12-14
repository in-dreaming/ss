const path=require('node:path'),fs=require('node:fs');const root=path.resolve(__dirname,'../../../../../..');const {chromium}=require(path.resolve(__dirname,'../../../../../node_modules/playwright-core'));
(async()=>{const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});try{
 const p=await b.newPage();await p.route('**/garment-test.html',r=>r.fulfill({contentType:'text/html',body:'<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>'}));
 const base=process.env.PREVIEW_URL||'http://127.0.0.1:5237/assets/character/dance/feitian-demo/';await p.goto(base+'garment-test.html');
 const re=await p.evaluate(async()=>{
 const T=await import('three'),{GLTFLoader}=await import('three/addons/loaders/GLTFLoader.js'),{createGarment}=await import('./garment/garment.mjs'),{loadFeitian}=await import('./motion/player.js');const l=new GLTFLoader();
 const [a,c,f]=await Promise.all([l.loadAsync('../../body/metahuman_hanfu/hanfu-dancer.glb'),l.loadAsync('../../cloth/tang_dynasty_chest-high_hanfu.glb'),fetch('../../body/metahuman_hanfu/verification/fitting.json').then(r=>r.json())]);
 const root=new T.Group();root.scale.setScalar(f.fittingActorScale);root.position.fromArray(f.fittingActorOffset);root.add(a.scene);root.updateMatrixWorld(true);
 const g=await createGarment(T,a.scene,c.scene),motion=await loadFeitian(a.scene);
 for(const [n,q] of Object.entries(f.fittingArmLocalRotations))a.scene.getObjectByName(n).quaternion.fromArray(q);
 let t=g.sampleTargets(),max=0;for(let i=0;i<t.length;i++)max=Math.max(max,Math.abs(t[i]-g.proxy.rest[i]));
 const fn=ar=>Object.fromEntries(Object.entries(ar).map(([k,d])=>[k,d.length/3]));const n=fn(g.getAuditSamples());
 const frames=[];for(const sec of [0,6.499935,9.899901,11.599884,motion.duration]){motion.apply(sec);t=g.sampleTargets();g.apply(t);let finite=true;for(const m of g.group.children)for(const x of m.geometry.attributes.position.array)if(!Number.isFinite(x))finite=false;frames.push({sec,finite});}
 const sourceFaces=g.group.children.reduce((n,m)=>n+m.geometry.index.count/3,0),restoredMax=max;
 if(max>.00002 ||!frames.every(x=>x.finite))throw Error('Garment binding validation failed');
 // Perturb all low-res sleeve positions by +3 cm to independently check high-resolution coupling.
 const baseline=Object.fromEntries(Object.entries(g.getAuditSamples()).map(([k,p])=>[k,p.slice()]));
 const changed=t.slice();for(let i=0;i<g.proxy.regions.length;i++)if(g.proxy.regions[i]==='leftSleeve')changed[3*i]+=.03;g.apply(t,changed);
 let mx=0,rm=0,other=0;const after=g.getAuditSamples();for(const [k,ps] of Object.entries(after))for(let i=0;i<ps.length;i+=3){const d=ps[i]-baseline[k][i];if(k==='leftSleeve'){mx=Math.max(mx,d);rm+=d*d;}else other=Math.max(other,Math.abs(d));}
 if(mx<.029||other>.00001)throw Error('Sleeve transfer failed');
 return {sourceFaces,renderMeshes:g.group.children.length,renderVertices:g.group.children.reduce((n,m)=>n+m.geometry.attributes.position.count,0),lowVertices:t.length/3,pinned:g.proxy.pins.reduce((a,x)=>a+x,0),auditUniqueSamples:n,fitBindMaxAxisError_m:restoredMax,frames,leftSleeveTransfer3cm:{max_m:mx,rms_m:Math.sqrt(rm/n.leftSleeve),otherRegionsMax_m:other}};
 });console.log(JSON.stringify(re));fs.writeFileSync(path.join(__dirname,'binding-check.json'),JSON.stringify(re,null,2)+'\n');}finally{await b.close();}})().catch(e=>{console.error(e);process.exitCode=1});
