import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const vertexShader = /* glsl */`
varying vec2 at;
void main() {
  at = uv;
  gl_Position = vec4(position.xy, 0., 1.);
}`;

function screenMaterial(uniforms, fragmentShader) {
  return new THREE.ShaderMaterial({
    uniforms, vertexShader, fragmentShader: 'varying vec2 at;\n' + fragmentShader,
    depthTest: false, depthWrite: false, toneMapped: false, blending: THREE.NoBlending,
  });
}

const reconstruct = /* glsl */`
uniform mat4 inverseProjection;
vec3 unproject(vec2 uv, float hardwareZ) {
  vec4 p = inverseProjection * vec4(uv * 2. - 1., hardwareZ * 2. - 1., 1.);
  return p.xyz / p.w;
}
vec3 viewRay(vec2 uv) {
  vec3 ray = unproject(uv, .5);
  return ray / -ray.z;
}`;

// The depth buffer contains the animated pose, deformed cloth, planted grass
// and the registered pass terrain. Choose the shorter derivative at a silhouette.
const normalShader = reconstruct + /* glsl */`
uniform sampler2D hardwareDepth;
uniform vec2 pixel;
void main() {
  float d = texture2D(hardwareDepth, at).x;
  vec3 p = unproject(at, d);
  if (d >= .999999) { gl_FragColor = vec4(0.); return; }
  vec2 dx = vec2(pixel.x,0.), dy = vec2(0.,pixel.y);
  vec3 l = p - unproject(at-dx,texture2D(hardwareDepth,at-dx).x);
  vec3 r = unproject(at+dx,texture2D(hardwareDepth,at+dx).x) - p;
  vec3 b = p - unproject(at-dy,texture2D(hardwareDepth,at-dy).x);
  vec3 t = unproject(at+dy,texture2D(hardwareDepth,at+dy).x) - p;
  vec3 n = cross(dot(l,l)<dot(r,r)?l:r, dot(b,b)<dot(t,t)?b:t);
  n = length(n) > 1.e-8 ? normalize(n) : normalize(-p);
  gl_FragColor = vec4(n, -p.z);
}`;

// Cosine-distributed directions sample outgoing radiance from the first visible
// surface along each ray. Misses contribute zero local bounce; TOD supplies sky.
const gatherShader = reconstruct + /* glsl */`
uniform sampler2D frameHDR;
uniform sampler2D normalDepth;
uniform sampler2D donorMask;
uniform bool restrictDonors;
uniform mat4 projection;
const float radius = 3.2;
vec2 projectPoint(vec3 p) {
  vec4 clip = projection * vec4(p,1.);
  return clip.xy / clip.w * .5 + .5;
}
vec3 trace(vec3 start, vec3 direction) {
  float last = 0.;
  for(int stepIndex = 0; stepIndex < 12; ++stepIndex) {
    float t = .045 + .026 * float(stepIndex*stepIndex);
    vec3 q = start + t * direction;
    if (q.z >= -.05) break;
    vec2 uv = projectPoint(q);
    if (any(greaterThanEqual(abs(uv-.5),vec2(.5)))) break;
    vec4 hit = texture2D(normalDepth,uv);
    if (hit.a > 0. && -q.z > hit.a) {
      // Refine the crossing before testing thickness; a near-depth edge can
      // intercept a ray even though the sampled foreground lies metres away.
      float a = last, b = t;
      for(int j=0; j<4; ++j) {
        float mid = .5*(a+b);
        vec3 test = start + mid*direction;
        vec4 z = texture2D(normalDepth,projectPoint(test));
        if(z.a>0. && -test.z >= z.a) b=mid; else a=mid;
      }
      vec3 entry = start + b*direction;
      uv = projectPoint(entry);
      hit = texture2D(normalDepth,uv);
      if (hit.a<=0. || abs(-entry.z-hit.a) > .035 + .018*b) return vec3(0.);
      float facing = smoothstep(.0,.22,dot(hit.xyz,-direction));
      float fade = 1.-smoothstep(radius*.65,radius,b);
      float allowed = restrictDonors ? texture2D(donorMask,uv).r : 1.;
      return min(texture2D(frameHDR,uv).rgb,vec3(16.)) * facing * fade * allowed;
    }
    last=t;
  }
  return vec3(0.);
}
void main() {
  vec4 nd = texture2D(normalDepth,at);
  if (nd.a <= 0.) { gl_FragColor=vec4(0.); return; }
  vec3 n = normalize(nd.xyz);
  vec3 p = nd.a * viewRay(at);
  vec3 tangent = normalize(cross(abs(n.y) < .88 ? vec3(0.,1.,0.) : vec3(1.,0.,0.), n));
  vec3 across = cross(n,tangent);
  // Four repeating rotations increase coverage for the edge-aware resolve.
  float tile = mod(gl_FragCoord.x,2.) + mod(gl_FragCoord.y,2.)*2.;
  float rotation = tile * 1.19998;
  vec3 incoming = vec3(0.);
  for(int ring=0; ring<3; ++ring) {
    float sinTheta = sqrt((float(ring)+.5)/3.);
    float cosTheta = sqrt(1.-sinTheta*sinTheta);
    for(int sector=0; sector<8; ++sector) {
      float azimuth = (float(sector)+.5)*.78539816 + rotation + float(ring)*2.39996;
      vec3 direction = cosTheta*n + sinTheta*(cos(azimuth)*tangent + sin(azimuth)*across);
      incoming += trace(p + n*max(.022, .0035*nd.a), direction);
    }
  }
  // Cosine weighting cancels the Lambertian 1/pi under this sampling PDF.
  gl_FragColor=vec4(incoming / 24., 1.);
}`;

const compositeShader = /* glsl */`
uniform sampler2D frameHDR, indirect, normalDepth, diffuse;
uniform vec2 gatherSize;
uniform bool enabled;
void main(){
  vec4 base = texture2D(frameHDR,at);
  vec3 light=vec3(0.);
  if(enabled){
    vec4 center = texture2D(normalDepth,at);
    if(center.a > 0.){
      vec2 coord=at*gatherSize-.5, nearest=floor(coord+.5);
      float sum=0.;
      for(int j=-1;j<=1;++j) for(int i=-1;i<=1;++i){
        vec2 tap=nearest+vec2(float(i),float(j)), offset=tap-coord;
        vec2 uv=(tap+.5)/gatherSize;
        vec4 field=texture2D(normalDepth,uv);
        float w=exp(-dot(offset,offset)*.8-abs(center.a-field.a)/(.017+.012*center.a));
        w*=pow(max(0.,dot(center.xyz,field.xyz)),6.);
        light+=w*texture2D(indirect,uv).rgb; sum+=w;
      }
      light=texture2D(diffuse,at).rgb*light/max(.0001,sum);
    }
  }
  gl_FragColor=vec4(base.rgb+light,base.a);
  #include <colorspace_fragment>
}`;

function target(type, depthBuffer=false) {
  const rt = new THREE.WebGLRenderTarget(1,1,{
    type, format:THREE.RGBAFormat, depthBuffer, stencilBuffer:false,
    minFilter:THREE.NearestFilter, magFilter:THREE.NearestFilter, generateMipmaps:false,
  });
  return rt;
}

export function createPassSSGI(renderer, { surface, albedo }) {
  const gl=renderer.getContext();
  if (typeof gl.getInternalformatParameter!=='function' || !renderer.extensions.has('EXT_color_buffer_float')) {
    return {
      available: false,
      get enabled(){return false;},
      set enabled(value){if(value) throw new Error('当前显卡无法渲染 SSGI 的 HDR 缓冲');},
      render(scene,camera){renderer.render(scene,camera);},
      dispose(){},
    };
  }
  const source=target(THREE.HalfFloatType,true), field=target(THREE.HalfFloatType);
  const gathered=target(THREE.HalfFloatType), reflectance=target(THREE.UnsignedByteType,true);
  const supportedCounts=format=>Array.from(gl.getInternalformatParameter(gl.RENDERBUFFER,format,gl.SAMPLES) ?? []);
  const depthCounts=supportedCounts(gl.DEPTH_COMPONENT24);
  source.samples=Math.max(0,...supportedCounts(gl.RGBA16F).filter(k=>k<=4 && depthCounts.includes(k)));
  source.depthTexture=new THREE.DepthTexture(1,1,THREE.UnsignedIntType);
  const inverseProjection={value:new THREE.Matrix4()}, projection={value:new THREE.Matrix4()};
  const frameHDR={value:source.texture}, normalDepth={value:field.texture};
  const normal=screenMaterial({
    inverseProjection, hardwareDepth:{value:source.depthTexture}, pixel:{value:new THREE.Vector2()},
  },normalShader);
  const gather=screenMaterial({
    inverseProjection,projection,frameHDR,normalDepth,donorMask:{value:null},restrictDonors:{value:false},
  },gatherShader);
  const compose=screenMaterial({
    frameHDR,normalDepth,diffuse:{value:reflectance.texture},indirect:{value:gathered.texture},
    enabled:{value:false},gatherSize:{value:new THREE.Vector2()},
  },compositeShader);
  const quad=new FullScreenQuad(compose), size=new THREE.Vector2();
  const backdropMaterial=new THREE.MeshBasicMaterial({map:albedo,side:THREE.DoubleSide,toneMapped:false});
  const cache=new Map(), oldClear=new THREE.Color(), black=new THREE.Color(0);
  const restore=[];
  function albedoMaterial(src){
    if(cache.has(src)) return cache.get(src);
    let mat=null;
    if(src.isShaderMaterial && src.vertexShader.includes('varying vec3 vColour;')){
      // The custom vegetation is batched. Its original vertex shader supplies
      // both the wind-deformed position and the actual linear tissue colour.
      mat=new THREE.ShaderMaterial({
        uniforms:src.uniforms, vertexShader:src.vertexShader, lights:src.lights, side:src.side,
        fragmentShader:'varying vec3 vColour; void main(){gl_FragColor=vec4(vColour,1.);}',
      });
    } else if(src.isMeshStandardMaterial){
      // Use the actual glTF diffuse/baseColor texture and ORM blue channel.
      // A metallicFactor of 1 commonly means "use the texture", even on cloth.
      mat=src.clone();
      mat.toneMapped=false;
      mat.fog=false;
      mat.onBeforeCompile=shader=>{
        shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',
          'outgoingLight = diffuseColor.rgb * (1.0 - metalnessFactor);\n#include <opaque_fragment>');
      };
    } else if(src.color && !src.isShadowMaterial) {
      mat=new THREE.MeshBasicMaterial({
        color:src.color.clone(),map:src.map ?? null,
        side:src.side,vertexColors:src.vertexColors,alphaTest:src.alphaTest,
        alphaMap:src.alphaMap ?? null, toneMapped:false,
      });
    }
    cache.set(src, mat);
    return mat;
  }
  function captureAlbedo(scene,camera) {
    const background=scene.background, shadows=renderer.shadowMap.enabled;
    const previousAlpha=renderer.getClearAlpha();
    renderer.getClearColor(oldClear);
    try {
      scene.background=black;
      renderer.shadowMap.enabled=false;
      renderer.setClearColor(black,1.);
      scene.traverseVisible(object=>{
        if(!object.isMesh) return;
        let mat;
        if(object.geometry===surface) mat=backdropMaterial;
        else if(Array.isArray(object.material)) mat=object.material.map(albedoMaterial);
        else mat=albedoMaterial(object.material);
        restore.push([object,object.material,object.visible]);
        if(!mat || (Array.isArray(mat) && mat.some(m=>!m)) || object.material.depthWrite===false) object.visible=false;
        else object.material=mat;
      });
      renderer.setRenderTarget(reflectance);
      renderer.render(scene,camera);
    } finally {
      for(const [o,mat,visible] of restore){o.material=mat;o.visible=visible;}
      restore.length=0;
      scene.background=background;
      renderer.setClearColor(oldClear,previousAlpha);
      renderer.shadowMap.enabled=shadows;
    }
  }
  function pass(material,dest){
    quad.material=material;
    renderer.setRenderTarget(dest);
    quad.render(renderer);
  }
  let enabled=false;
  return {
    available: true,
    get samples(){return source.samples;},
    get enabled(){return enabled;},
    set enabled(value){enabled=Boolean(value);},
    // Verification can restrict emitter pixels while keeping every direct-light
    // and material pixel fixed. The application uses all visible emitters.
    render(scene,camera,donorMask=null){
      if(!enabled && !source.samples){
        renderer.render(scene,camera);
        return;
      }
      const previous=renderer.getRenderTarget();
      if(previous) size.set(previous.width,previous.height); else renderer.getDrawingBufferSize(size);
      const w=size.x,h=size.y, hw=Math.max(1,Math.ceil(w/2)),hh=Math.max(1,Math.ceil(h/2));
      if(w!==source.width || h!==source.height) source.setSize(w,h);
      try {
        renderer.setRenderTarget(source);
        renderer.render(scene,camera);
        if(enabled){
          field.setSize(w,h);
          reflectance.setSize(w,h);
          gathered.setSize(hw,hh);
          inverseProjection.value.copy(camera.projectionMatrixInverse);
          projection.value.copy(camera.projectionMatrix);
          normal.uniforms.pixel.value.set(1/w,1/h);
          compose.uniforms.gatherSize.value.set(hw,hh);
          gather.uniforms.donorMask.value=donorMask;
          gather.uniforms.restrictDonors.value=donorMask!==null;
          captureAlbedo(scene,camera);
          pass(normal,field);
          pass(gather,gathered);
        }
        compose.uniforms.enabled.value=enabled;
        pass(compose,previous);
      } finally {renderer.setRenderTarget(previous);}
    },
    dispose(){
      for(const item of [source,field,gathered,reflectance,normal,gather,compose,backdropMaterial,quad,...cache.values()]) item?.dispose();
      cache.clear();
    },
  };
}
