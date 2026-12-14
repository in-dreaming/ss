// Coordinates are attached once to the existing garment vertices. The NeDO
// transfer keeps updating their positions and normals throughout the dance.
const bindingRoot = new URL('../../assets/character/dance/feitian-demo/free-fit/garment/', import.meta.url);

function clothCanvas(width, height, paint) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.scale(width, height);
  paint(ctx);
  return canvas;
}

function band(c, y, height, color) {
  c.fillStyle = color;
  c.fillRect(0, y, 1, height);
}

function gildedLotus(c, x, y, width, height, color) {
  c.save();
  c.translate(x, y);
  c.scale(width, height);
  c.fillStyle = color;
  for (const angle of [-.91,-.47,0,.47,.91]) {
    c.save();
    c.rotate(angle);
    c.beginPath();
    c.moveTo(0,0);
    c.bezierCurveTo(-.20,-.23,-.16,-.61,0,-.94);
    c.bezierCurveTo(.16,-.61,.20,-.23,0,0);
    c.fill();
    c.restore();
  }
  c.restore();
}

// Continuous woven stems with paired tapering leaves, joined at the two
// selvedges; the brocade reads as one border as it rounds the bust or hem.
function scrollBorder(c, y, height, repeats, gold, lineWidth) {
  const w=1/repeats;
  c.strokeStyle=gold; c.fillStyle=gold; c.lineWidth=lineWidth;
  c.beginPath(); c.moveTo(0,y);
  for(let i=0;i<repeats;i++) {
    const x=i*w;
    c.bezierCurveTo(x+w*.19,y-height,x+w*.31,y-height,x+w*.5,y);
    c.bezierCurveTo(x+w*.69,y+height,x+w*.81,y+height,x+w,y);
  }
  c.stroke();
  for(let i=0;i<repeats;i++) {
    for(const [u,dir] of [[.12,1],[.62,-1]]) {
      const x=(i+u)*w, base=y-dir*.48*height;
      c.beginPath(); c.moveTo(x,base);
      c.bezierCurveTo(x+w*.06,base-dir*.25*height,x+w*.11,base+dir*.56*height,x+w*.17,base+dir*.60*height);
      c.bezierCurveTo(x+w*.09,base+dir*.85*height,x+w*.035,base+dir*.25*height,x,base);
      c.fill();
    }
  }
}

function skirtCanvas() {
  return clothCanvas(1024,768,c => {
    const dye = c.createLinearGradient(0,0,0,1);
    dye.addColorStop(0,'#599c93'); dye.addColorStop(.55,'#398984'); dye.addColorStop(1,'#316e74');
    band(c,0,1,dye);
    // Broad tonal repeats remain legible when the full dancer is small.
    for (let i=0;i<10;i++) {
      const x = (i+.5)/10;
      c.fillStyle = '#b3d2b3';
      c.globalAlpha = .11;
      c.beginPath();
      c.moveTo(x-.026,0); c.quadraticCurveTo(x-.025,.30,x-.044,.78);
      c.quadraticCurveTo(x-.024,.63,x-.014,.37); c.closePath(); c.fill();
      c.globalAlpha = 1;
    }
    band(c,.846,.005,'#b79f73'); band(c,.86,.105,'#356568');
    scrollBorder(c,.915,.036,8,'#b7a780',.0025);
    for (let i=0;i<8;i++) {
      gildedLotus(c,(i+.25)/8,.892,.012,.025,'#a3b39b');
    }
    band(c,.965,.012,'#c2a271'); band(c,.985,.015,'#a57857');
    for (const x of [0,.985]) {
      c.fillStyle='#c29c63';c.fillRect(x,0,.015,1);
      c.fillStyle='#745f4a';c.fillRect(x+.005,0,.003,1);
    }
  });
}

function bodiceCanvas() {
  return clothCanvas(768,256,c => {
    const dye = c.createLinearGradient(0,0,0,1);
    dye.addColorStop(0,'#c77c55'); dye.addColorStop(.46,'#bd664d'); dye.addColorStop(1,'#9e533f');
    band(c,0,1,dye);
    band(c,0,.20,'#a05b47'); band(c,.024,.017,'#d5ac75');
    scrollBorder(c,.12,.071,5,'#d9b681',.005);
    band(c,.805,.195,'#96523e'); band(c,.94,.019,'#ca9c6c');
    scrollBorder(c,.867,.048,5,'#c79b71',.004);
  });
}

function ribbonCanvas() {
  return clothCanvas(128,1024,c => {
    const silk=c.createLinearGradient(0,0,1,0);
    silk.addColorStop(0,'#ae8158'); silk.addColorStop(.12,'#d8b681');
    silk.addColorStop(.45,'#efdab0'); silk.addColorStop(.8,'#e7cea2'); silk.addColorStop(1,'#bd925d');
    band(c,0,1,silk);
    for (const x of [.058,.925]) { c.fillStyle='#9e7956'; c.fillRect(x,0,.017,1); }
    for(const edge of [0,1]) {
      c.save(); c.translate(0,edge); c.scale(1,edge?-1:1);
      band(c,.005,.008,'#986850'); band(c,.019,.004,'#b58959'); band(c,.053,.004,'#b58959');
      gildedLotus(c,.5,.052,.31,.030,'#bc8f5a'); c.restore();
    }
  });
}

function beltCanvas() {
  return clothCanvas(512,128,c => {
    band(c,0,1,'#8e704e'); band(c,.06,.13,'#d9b579');
    band(c,.27,.46,'#a68558'); band(c,.81,.13,'#cfac71');
    for(let i=0;i<14;i++) {
      const x=(i+.5)/14;
      c.fillStyle='#dec28b';c.beginPath();
      c.moveTo(x,.26); c.lineTo(x+.012,.5); c.lineTo(x,.74); c.lineTo(x-.012,.5); c.closePath();c.fill();
    }
  });
}

function proxyUV(part, data, offset, columns, rows) {
  const indices = new Uint16Array(data,part.ind,part.n*3);
  const weights = new Float32Array(data,part.w,part.n*3);
  const result = new Float32Array(part.n*2);
  for (let i=0;i<part.n;i++) {
    for(let j=0;j<3;j++) {
      const k=i*3+j, index=indices[k]-offset;
      result[i*2] += weights[k]*(index%columns)/(columns-1);
      result[i*2+1] += weights[k]*Math.floor(index/columns)/(rows-1);
    }
  }
  return result;
}

// Mirror the brocade repeat around the bust to avoid a longitudinal UV seam.
// Measure the top and bottom cut line at each angle so the embroidered border
// follows the neckline as it slopes down under the arm.
function bodiceUV(position) {
  const angle=new Float32Array(position.count), sectors=48;
  const lower=new Float32Array(sectors).fill(Infinity), upper=new Float32Array(sectors).fill(-Infinity);
  let minX=Infinity,maxX=-Infinity,minZ=Infinity,maxZ=-Infinity;
  for(let i=0;i<position.count;i++) {
    const x=position.getX(i),z=position.getZ(i);
    minX=Math.min(minX,x);maxX=Math.max(maxX,x); minZ=Math.min(minZ,z);maxZ=Math.max(maxZ,z);
  }
  for(let i=0;i<position.count;i++) {
    const x=(2*position.getX(i)-minX-maxX)/(maxX-minX),z=(2*position.getZ(i)-minZ-maxZ)/(maxZ-minZ);
    angle[i]=(Math.atan2(x,z)/(Math.PI*2)+1)%1;
    const center=Math.round(angle[i]*sectors)%sectors, y=position.getY(i);
    for(let j=-1;j<=1;j++) {
      const k=(center+j+sectors)%sectors; lower[k]=Math.min(lower[k],y);upper[k]=Math.max(upper[k],y);
    }
  }
  const result=new Float32Array(position.count*2);
  for(let i=0;i<position.count;i++) {
    const a=angle[i]*sectors,k=Math.floor(a)%sectors,l=(k+1)%sectors,t=a-Math.floor(a);
    const top=upper[k]*(1-t)+upper[l]*t,bottom=lower[k]*(1-t)+lower[l]*t;
    result[i*2]=2*Math.min(angle[i],1-angle[i]);
    result[i*2+1]=Math.max(0,Math.min(1,(top-position.getY(i))/Math.max(1e-5,top-bottom)));
  }
  return result;
}

export async function applyFeitianLook(T, garment) {
  const [meta,data] = await Promise.all(['transfer.json','transfer.bin'].map(async name=>{
    const response=await fetch(new URL(name,bindingRoot));
    if (!response.ok) throw Error('无法读取飞天衣装材质坐标 '+name);
    return name.endsWith('.bin')?response.arrayBuffer():response.json();
  }));
  const layout=garment.proxy.layout;
  const fabrics=[
    ['split-skirt',skirtCanvas,.79,0],
    ['long-ribbon',ribbonCanvas,.64,0],
    ['bandeau',bodiceCanvas,.77,0],
    ['belt',beltCanvas,.69,.15],
    ['dance-lining',null,.89,0],
  ];
  const swaps=[];
  function restore() {
    for(const {mesh,original,uv,material} of swaps.splice(0)) {
      mesh.material=original;
      if(uv) mesh.geometry.setAttribute('uv',uv);
      material.map?.dispose(); material.dispose();
    }
  }
  try {
    for(const [name,paint,roughness,metalness] of fabrics) {
      const mesh=garment.group.getObjectByName(name),geo=mesh.geometry,original=mesh.material;
      const part=meta[name],uv=geo.getAttribute('uv');
      let clothUV;
      if(name==='split-skirt'||name==='long-ribbon') {
        const section=name==='split-skirt'?'skirt':'ribbon';
        clothUV=proxyUV(part,data,garment.proxy.sections[section][0],layout[section].columns,layout[section].rows);
      } else if(name==='bandeau') {
        clothUV=bodiceUV(geo.getAttribute('position'));
      } else if(name==='belt') {
        const ids=new Uint16Array(data,part.ind,part.n),w=new Float32Array(data,part.w,part.n);
        const h=new Float32Array(data,part.height,part.n),low=Math.min(...h),high=Math.max(...h);
        clothUV=new Float32Array(part.n*2);
        for(let i=0;i<part.n;i++) {
          clothUV[2*i]=(ids[i]+w[i])/(layout.skirt.columns-1);
          clothUV[2*i+1]=(high-h[i])/Math.max(high-low,1e-5);
        }
      }
      const material=new T.MeshStandardMaterial({color:paint?0xffffff:0x294e50,roughness,metalness,side:original.side});
      material.name='Feitian silk / '+name;
      swaps.push({mesh,original,uv,material});
      if (clothUV) geo.setAttribute('uv',new T.BufferAttribute(clothUV,2));
      if(paint) {
        const texture=new T.CanvasTexture(paint());
        texture.flipY=false; texture.colorSpace=T.SRGBColorSpace; texture.anisotropy=4;
        material.map=texture;
      }
      mesh.material=material;
    }
  } catch(error) { restore(); throw error; }
  return restore;
}
