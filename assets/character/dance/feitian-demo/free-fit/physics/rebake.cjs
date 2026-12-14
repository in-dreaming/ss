// Rebuild the GPU cache. Use --fixture to test WebGPU without changing the real cache.
// Node >=18, ss's installed playwright-core, and desktop Chrome with WebGPU.
const fs=require('node:fs'),path=require('node:path'),http=require('node:http'),os=require('node:os'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../../../../../..'),{chromium}=require(path.join(root,'node_modules/playwright-core'));
const fixture=process.argv.includes('--fixture'),limit=Number(process.argv.find(x=>x.startsWith('--limit='))?.split('=')[1]||0);
const stage=process.argv.find(x=>x.startsWith('--stage='))?.slice(8);
if(stage&&!/^[a-z0-9_-]+$/i.test(stage))throw Error('Invalid stage name');
const target=stage?path.join(os.tmpdir(),'ss-freefit-'+stage):fixture||limit?fs.mkdtempSync(path.join(os.tmpdir(),'feitian-freefit-test-')):__dirname;
fs.mkdirSync(target,{recursive:true});
const temp=path.join(target, 'bake-'+process.pid+'.tmp'),jsonTemp=temp+'.json';
const types={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.json':'application/json','.wgsl':'text/plain'};
const server=http.createServer((req,res)=>{const pathname=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
 const f=path.resolve(root,'.'+pathname);if(!f.startsWith(root+path.sep)){res.writeHead(403);return res.end();}
 fs.stat(f,(e,s)=>{if(e||!s.isFile()){res.writeHead(404);return res.end('Missing '+pathname);}
 res.writeHead(200,{'content-type':types[path.extname(f)]||'application/octet-stream','content-length':s.size});
 const stream=fs.createReadStream(f);stream.on('error',()=>res.destroy());stream.pipe(res);});
});
(async()=>{let browser,fd;try{
 await new Promise(r=>server.listen(0,'127.0.0.1',r));fd=fs.openSync(temp,'wx');
 browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless:true,args:['--enable-unsafe-webgpu','--disable-background-timer-throttling','--disable-renderer-backgrounding']});
 const p=await browser.newPage();p.on('pageerror',console.error);p.on('console',m=>{if(m.type()!=='debug')console.log(m.text().slice(0,700));});
 await p.exposeFunction('writeBakeChunk',value=>{const bytes=Buffer.from(value,'base64');fs.writeFileSync(fd,bytes);});
 await p.goto('http://127.0.0.1:'+server.address().port+'/assets/character/dance/feitian-demo/free-fit/physics/bake.html');
 await p.waitForFunction(()=>typeof window.bake==='function');const meta=await p.evaluate(opts=>window.bake(opts),{fixture,limit});
 fs.closeSync(fd);fd=null;
 const data=fs.readFileSync(temp);if(data.length!==meta.vertexCount*meta.frameCount*6)throw Error('Truncated results');
 meta.sha256=crypto.createHash('sha256').update(data).digest('hex');meta.browser=browser.version();
 fs.writeFileSync(jsonTemp,JSON.stringify(meta,null,2)+'\n');fs.renameSync(temp,path.join(target,meta.file));fs.renameSync(jsonTemp,path.join(target,'cache.json'));
 console.log(target,JSON.stringify({frames:meta.frameCount,points:meta.vertexCount,stats:meta.stats}));
 }finally{if(fd!=null)fs.closeSync(fd);if(fs.existsSync(temp))fs.unlinkSync(temp);if(fs.existsSync(jsonTemp))fs.unlinkSync(jsonTemp);if(browser)await browser.close();server.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
