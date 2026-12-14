export const alpineCloudLayer = {
  altitude: 252, originX: 66, originZ: -322,
  velocityX: -6.4, velocityZ: 2.8, spacingX: 338, spacingZ: 270,
} as const;
export const alpineLightningPosition = [-46, 124, -195] as const;

export function alpineCloudCell(
  position: readonly number[], sun: readonly number[], time: number,
) {
  if (position.length !== 3 || sun.length !== 3 || !(sun[1]! > 0)) return null;
  const c = alpineCloudLayer;
  const distance = (c.altitude-position[1]!)/sun[1]!;
  if (distance < 0) return null;
  const x = position[0]!+sun[0]!*distance;
  const z = position[2]!+sun[2]!*distance;
  const dx = x-(c.originX+c.velocityX*time);
  const dz = z-(c.originZ+c.velocityZ*time);
  return { projected: [x,z], cell: [Math.floor(dx/c.spacingX+0.5),Math.floor(dz/c.spacingZ+0.5)] };
}

// The visible cloud and the shadow ray integrate the same advected 3D density.
// Distances use the registered alpine camera's scene metres. The photographed
// valley floor lies close to the pass's height, so mist has a finite footprint.
export const alpineWeatherShader = /* wgsl */ `
fn alpineWeather(
  nativeColor: vec3f, nativeDirect: vec3f, nativeDiffuse: vec3f, material: vec4f, normalIn: vec3f,
  camera: vec3f, ray: vec3f, rayDistance: f32, surface: f32,
  plate: vec3f, originalSky: vec3f, usePlate: f32, horizon: f32,
  sun: vec3f, sunlight: vec3f, skylight: vec3f, atmosphereTint: vec3f,
  weather: vec4f, control: vec4f, ground: vec4f, deposit: vec4f, sea: vec4f
) -> vec4f {
  let progress = weather.x;
  let snow = weather.y;
  let seconds = weather.z;
  let flash = weather.w;
  let clouds = smoothstep(0.0, 1.0, progress);
  let mist = smoothstep(1.0, 2.0, progress);
  let rain = smoothstep(2.0, 3.0, progress);
  let storm = smoothstep(3.0, 4.0, progress);
  let pos = camera + ray * rayDistance;
  let daylight = smoothstep(-0.055, 0.24, sun.y);
  let normal = normalize(normalIn + vec3f(0.0, 0.00001, 0.0));
  let isSurface = surface > 0.5;
  let limit = select(3700.0, rayDistance, isSurface);
  let lamp = vec3f(${alpineLightningPosition.join(', ')});
  let flashColor = vec3f(0.78, 0.87, 1.0);
  let luma = vec3f(0.2126,0.7152,0.0722);
  let air = mix(atmosphereTint,vec3f(dot(atmosphereTint,luma)),0.13+0.22*storm)*(1.0-0.12*storm);
  let lightDir = normalize(lamp - pos);
  let albedo = mix(material.rgb, plate, usePlate);
  var color = nativeColor;
  var shadow = 1.0;
  var wet = 0.0;
  var snowCover = 0.0;
  var localMm = 0.0;
  let snowCap = deposit.z > 1.5 && isSurface;
  let receiver = deposit.z > 0.0 && !snowCap && isSurface;
  let leaf = deposit.z > 0.0 && deposit.z < 0.75;
  let opening = clamp(deposit.x,0.0,1.0);
  let up = clamp(deposit.y,0.0,1.0);
  if (control.x > 4.5 && control.x < 5.5) {
    return vec4f(select(0.0,1.0,snowCap),select(0.0,1.0,leaf),
                 select(0.0,1.0,receiver && !leaf),1.0);
  }
  let wetMaterialActive = ground.y > 0.0001 || ground.z > 0.0001;
  let wetNative = select(0.0,deposit.w,wetMaterialActive);
  if (isSurface) {
    if (clouds > 0.0 && sun.y > 0.005) {
      shadow = cloudSunTransmission(pos, sun, seconds, clouds, storm);
    }
    let directional = min(max(nativeDirect,vec3f(0.0)), color);
    color -= directional * (1.0 - shadow * horizon);
    if (usePlate > 0.5) { color = albedo * sunlight * max(0.0,dot(normal,sun)) * shadow * horizon; }
    // The calibrated hemisphere is the pass's sky irradiance. No HDR probe
    // is installed in this camera; native and repaired depth edges share it.
    color += albedo * skylight * (0.75 + 0.25 * normal.y);
    // GBuffer surface wetness is already applied by the main opaque pass.
    // Limit the additional water-film flash lobe to exposed measured surfaces.
    wet = rain * control.z * smoothstep(-0.2, 0.75, normal.y) * select(1.0,opening,receiver) * select(1.0,0.0,snowCap);
    let localMelt = select(0.0,ground.y*opening*up,receiver);
    wet = max(wet,localMelt);
    if (usePlate > 0.5) { color *= 1.0 - 0.26 * wet; }
    if (flash > 0.0) {
      let lightDist = distance(lamp,pos);
      let power = flash * 8.5 / (1.0 + lightDist*lightDist / 11500.0);
      let nDotL = max(dot(normal,lightDir), 0.0);
      let halfDir = normalize(lightDir-ray);
      let nDotH = max(dot(normal,halfDir), 0.0);
      let r = clamp(mix(material.a, 0.22, wet), 0.10, 0.95);
      let rough2 = r*r*r*r;
      let denom = nDotH*nDotH * (rough2 - 1.0) + 1.0;
      let distribution = rough2 / max(0.0001, 3.14159*denom*denom);
      let fresnel = 0.025 + 0.975 * pow(1.0-max(dot(halfDir,-ray),0.0), 5.0);
      color += flashColor * power * (albedo * (0.075 + nDotL * 0.75) +
        vec3f(wet * nDotL * fresnel * min(distribution, 40.0)));
    }
    if (receiver && ground.x > 0.0) {
      // Millimetres retained on this face. Vertical projected area limits
      // catch, with a second loss on steep rock where loose grains slide off.
      // Tuft stems retain a small load in the interstices between blades.
      let slope = up * smoothstep(0.06,0.81,up) * up;
      let catchRate = select(slope,0.07+0.49*slope,leaf);
      localMm = ground.x * catchRate * opening;
      // Vary subpixel fill depth over centimetre and decimetre features.
      // Grain structure remains attached to the surface throughout a pause,
      // a weather seek or a switch from snow to rain.
      let hollow = weatherNoise(pos*8.0+vec3f(0.2,2.9,1.1));
      let grain = weatherNoise(pos*43.0);
      let atSurface = 1.4 + 12.0*hollow*hollow + 2.8*grain;
      let width = 2.3 + 3.8*hollow;
      snowCover = smoothstep(atSurface-1.3,atSurface+width,localMm);
      // Recover irradiance from the native diffuse lobe so the actual sun
      // shadow of Aera, grass and the ledges still falls on the snow layer.
      let meshSun = min(max(nativeDiffuse,vec3f(0.0))/max(material.rgb,vec3f(0.0015)),sunlight*1.12);
      let plateSun = sunlight*max(0.0,dot(normal,sun));
      let diffuseSnow = mix(meshSun,plateSun,usePlate)*shadow*horizon + skylight*(0.75+0.25*up);
      let snowReflectance = vec3f(0.82,0.87,0.91)*(0.94+0.075*grain+0.02*hollow);
      let strikePower = flash*8.5/(1.0+dot(lamp-pos,lamp-pos)/11500.0);
      let snowLit = snowReflectance*(diffuseSnow + flashColor*strikePower*(0.075+0.75*max(0.0,dot(normal,lightDir))));
      color = mix(color,snowLit,snowCover);
    }
    if (snowCap) {
      // P02 and native lighting have already resolved the snow as first surface.
      // A wind ripple modulates direct light; grains also vary in the shade.
      let drift = pos * vec3f(4.6,1.7,2.8);
      let upSun = vec3f(sun.x,0.0,sun.z)*0.32;
      let ripple = weatherNoise(drift-upSun)-weatherNoise(drift+upSun);
      let grain = weatherNoise(pos*37.0);
      color = color*(0.958+0.067*grain)+max(nativeDiffuse,vec3f(0))*ripple*0.22*shadow*horizon;
      // Retained stock here uses the same substrate catch estimate as a thin coat.
      snowCover = 1.0;
      localMm = ground.x * up * up * smoothstep(0.06,0.81,up) * opening;
    }
  } else {
    // Same Hillaire tint, horizon gradient, circumsolar glow and solar disk as
    // the calibrated pass. The residual cloud pattern fades as the advected
    // world volume takes over the sky and optically attenuates the solar disk.
    let skyHorizon = pow(1.0-clamp(ray.y,0.0,1.0),3.0);
    let clearSky = mix(atmosphereTint*vec3f(0.73,0.90,1.26),atmosphereTint*1.47,skyHorizon);
    let pattern = (1.0-clouds)*smoothstep(0.34,0.97,dot(originalSky,luma));
    let facingSun = max(dot(ray,sun),0.0);
    let haloDisk = 0.065*pow(facingSun,10.0)+3.0*smoothstep(0.99990,0.99997,facingSun);
    color = mix(clearSky,vec3f(dot(atmosphereTint,luma)*1.72),pattern*0.67) +
            sunlight*haloDisk*(1.0-0.8*pattern);
  }
  var cloudOpticalDepth = 0.0;
  if (clouds > 0.0 && ray.y > 0.012) {
    let start = max(0.0, (222.0-camera.y)/ray.y);
    let stop = min(limit, (287.0-camera.y)/ray.y);
    if (stop > start) {
      let ds = (stop-start)/14.0;
      var transmit = 1.0;
      var scatter = vec3f(0.0);
      for (var ix=0; ix<14; ix++) {
        let p = camera + ray * (start+(f32(ix)+0.5)*ds);
        let dens = cloudDensity(p,seconds,storm) * 0.067 * clouds;
        let dt = exp(-dens*ds);
        let neighbor = cloudDensity(p+sun*19.0,seconds,storm);
        let cloudLight = exp(-neighbor * 1.6) * daylight;
        let nearFlash = 1.0 / (1.0 + dot(p-lamp,p-lamp)/48000.0);
        let source = air*mix(0.42,0.17,storm) + sunlight*cloudLight*(0.9-0.50*storm) +
                     flashColor * flash * (0.18 + 2.4*nearFlash);
        scatter += transmit * (1.0-dt) * source;
        transmit *= dt;
      }
      color = color*transmit + scatter;
      cloudOpticalDepth = 1.0-transmit;
    }
  }
  if (flash>0.001) {
    color += flashColor * flash * boltAlongRay(camera,ray,limit);
  }
  var lowCloud = vec4f(0.0);
  if (sea.x > 0.0) {
    lowCloud = valleyCloudSea(camera,ray,limit,sea.xy,seconds,
      sun,sunlight,skylight,air,clouds,storm,flash);
    color = color * (1.0-lowCloud.a) + lowCloud.rgb;
  }
  var fogOpacity = 0.0;
  if (mist > 0.0) {
    let ds = min(limit, 150.0)/14.0;
    var trans = 1.0;
    var scatter = vec3f(0.0);
    for (var ix=0; ix<14; ix++) {
      let p = camera + ray*((f32(ix)+0.5)*ds);
      let across = (p.x+0.10*p.z)/26.0;
      let along = (p.z+66.0)/51.0;
      let height = (p.y-1.5)/10.5;
      let nearGate = smoothstep(10.0,25.0,-p.z);
      let noise = 0.75+0.25*sin(0.17*p.x-0.11*p.z+0.15*seconds);
      let density = nearGate * exp(-across*across - along*along - height*height) *
                    noise * mist*(0.022 + 0.014*storm);
      let dt = exp(-density*ds);
      // Both flash terms are evaluated from the position of the same channel.
      let nearFlash = 1.0/(1.0+dot(lamp-p,lamp-p)/22000.0);
      let source = air*(0.60+0.18*max(dot(sun,ray),0.0)) +
                   flashColor * flash*(0.16+1.8*nearFlash);
      scatter += trans*(1.0-dt)*source;
      trans *= dt;
    }
    color = color*trans + scatter;
    fogOpacity = 1.0-trans;
  }
  var rainAlpha = 0.0;
  var snowAlpha = 0.0;
  if (rain>0.0) { rainAlpha = precipitation(camera,ray,limit,seconds,false,control.y) * rain; }
  if (snow>0.0) { snowAlpha = precipitation(camera,ray,limit,seconds,true,control.y) * snow; }
  color = mix(color,air*0.72+flashColor*flash*0.65+0.15*color, rainAlpha);
  color = mix(color,air*1.65+vec3f(0.08)+flashColor*flash*1.2, snowAlpha);
  if (control.x>5.5) { return vec4f(lowCloud.a,dot(lowCloud.rgb,luma),limit,1.0); }
  if (control.x>3.5) { return vec4f(select(0.0,opening,receiver || snowCap),select(0.0,up,receiver || snowCap),deposit.z,material.a); }
  if (control.x>2.5) {
    let substrateWet = select(wetNative,0.72*wet,usePlate>0.5);
    return vec4f(snowCover,select(0.0,substrateWet*(1.0-snowCover),receiver),localMm,1.0);
  }
  if (control.x>1.5) { return vec4f(rainAlpha, snowAlpha, wet, 1.0); }
  if (control.x>0.5) { return vec4f(shadow, fogOpacity, cloudOpticalDepth, 1.0); }
  return vec4f(max(color,vec3f(0.0)),1.0);
}

// Piecewise cubic value noise for the condensed-water boundary. Periodic cloud
// centres move in XZ, never in image UV. The body is vertically tapered.
fn weatherHash(q: vec3f) -> f32 {
  var p = fract(q * vec3f(0.1031,0.1173,0.1379));
  p += vec3f(dot(p,p.yzx+33.33));
  return fract((p.x+p.y)*p.z);
}
fn weatherNoise(p: vec3f) -> f32 {
  let c = floor(p);
  let a = fract(p);
  let w = a*a*(3.0-2.0*a);
  let x = vec3f(1,0,0); let y = vec3f(0,1,0); let z = vec3f(0,0,1);
  return mix(mix(mix(weatherHash(c),weatherHash(c+x),w.x),mix(weatherHash(c+y),weatherHash(c+x+y),w.x),w.y),
    mix(mix(weatherHash(c+z),weatherHash(c+x+z),w.x),mix(weatherHash(c+y+z),weatherHash(c+x+y+z),w.x),w.y),w.z);
}
fn cloudDensity(p: vec3f, seconds: f32, storm: f32) -> f32 {
  let advected = p - vec3f(${alpineCloudLayer.velocityX},0.0,${alpineCloudLayer.velocityZ})*seconds;
  let cell = vec2f(${alpineCloudLayer.spacingX},${alpineCloudLayer.spacingZ});
  let tiled = (fract((advected.xz-vec2f(${alpineCloudLayer.originX},${alpineCloudLayer.originZ}))/cell + 0.5)-0.5)*cell;
  let q = tiled / mix(vec2f(83.0,53.0),vec2f(161.0,123.0),storm);
  let vertical = (p.y-${alpineCloudLayer.altitude}.0)/32.0;
  let n = weatherNoise(advected*0.038) + 0.48*weatherNoise(advected*0.091 + seconds*0.007);
  let shape = 1.06-dot(q,q)-vertical*vertical + (n-0.71)*1.12;
  let stratus = 0.18 * storm * max(0.0,1.0-vertical*vertical) * smoothstep(0.46,0.80,n);
  return smoothstep(0.01,0.72,shape) * (0.65+0.45*n) + stratus;
}
fn cloudSunTransmission(p: vec3f, sun: vec3f, seconds: f32, clouds: f32, storm: f32) -> f32 {
  let lower = max(0.0,(222.0-p.y)/max(sun.y,0.005));
  let upper = max(0.0,(287.0-p.y)/max(sun.y,0.005));
  let ds = (upper-lower)/8.0;
  var tau = 0.0;
  for (var i=0;i<8;i++) {
    tau += cloudDensity(p+sun*(lower+(f32(i)+0.5)*ds), seconds,storm)*ds;
  }
  return exp(-tau*0.067*clouds);
}

// A low inversion in the reconstructed basin. The distant valley rises toward
// the glacier, so the bank climbs gently with it. Its toes stay below the pass.
// Noise advects in scene metres, and the opaque ray endpoint clips every step.
fn seaNoise(q: vec2f) -> f32 {
  let i = floor(q); let a = fract(q); let w = a*a*(3.0-2.0*a);
  return mix(mix(weatherHash(vec3f(i,7)),weatherHash(vec3f(i+vec2f(1,0),7)),w.x),
             mix(weatherHash(vec3f(i+vec2f(0,1),7)),weatherHash(vec3f(i+vec2f(1,1),7)),w.x),w.y);
}
// Upper envelope of overlapping, unevenly spaced cloud lobes. Domain
// warping below breaks up the lattice and neighbouring lobes share a rim.
fn seaLobes(q: vec2f) -> f32 {
  let cell=floor(q); let uv=fract(q);
  var top=0.0;
  for(var iy=0; iy<2; iy++) {
    for(var ix=0; ix<2; ix++) {
      let corner=vec2f(f32(ix),f32(iy));
      let id=cell+corner;
      let jitter=vec2f(weatherHash(vec3f(id,13)),weatherHash(vec3f(id,19)))-0.5;
      let delta=uv-corner-0.27*jitter;
      let h=sqrt(max(0.0,0.73-dot(delta,delta))) * (0.68+0.52*weatherHash(vec3f(id,29)));
      let overlap=max(0.12-abs(h-top),0.0);
      top=max(h,top)+overlap*overlap/0.48;
    }
  }
  return top;
}
fn seaHeadwallRise(height: f32) -> f32 {
  // A fuller bank reaches up the rising head of the calibrated valley.
  // Height remains the reference elevation at its nearest edge.
  return 5.0 + 11.0*smoothstep(-2.5,0.7,height) + 18.0*smoothstep(0.58,1.25,height);
}
fn seaRoof(xz: vec2f, height: f32, rise: f32, seconds: f32) -> f32 {
  let reach = smoothstep(30.0,126.0,-xz.y);
  // The cloud field grades into broader billows at the glacier. Integrating
  // its longitudinal frequency keeps the motion continuous down the valley.
  let wide = sqrt(1.0+0.018*max(0.0,-xz.y));
  let q = vec2f(xz.x/wide,-2.0*(wide-1.0)/0.018) + vec2f(-0.12,0.057)*seconds;
  let broad = seaNoise(q*0.069);
  let warp = vec2f(broad,seaNoise(q*0.073+vec2f(8.1,3.6)))-0.5;
  let curved = q + 3.7*warp;
  let large = seaLobes(curved*0.172);
  let tufts = seaLobes(vec2f(curved.x*0.8-curved.y*0.6,curved.x*0.6+curved.y*0.8)*0.442+11.3);
  return height-1.65 + 1.55*smoothstep(13.0,36.0,-xz.y) + rise*reach + (1.0+1.65*reach)*
    (4.6*(large-0.63) + 1.3*(tufts-0.63) + 2.1*(broad-0.5));
}
fn seaTuft(p: vec3f) -> f32 {
  return (weatherNoise(p*0.93)-0.5)*1.20 + (weatherNoise(p*2.61+6.2)-0.5)*0.41;
}
fn valleyCloudSea(eye: vec3f, ray: vec3f, limit: f32, sea: vec2f, seconds: f32,
  sun: vec3f, sunlight: vec3f, skylight: vec3f, air: vec3f, clouds: f32, storm: f32, flash: f32) -> vec4f {
  if (ray.z >= -0.001) { return vec4f(0.0); }
  let start = max(0.0,(-13.0-eye.z)/ray.z);
  let bankEnd = (-202.0-eye.z)/ray.z;
  var stop = min(limit,bankEnd);
  let rise = seaHeadwallRise(sea.y);
  if (ray.y>0.0001) { stop = min(stop,(sea.y+rise+14.0-eye.y)/ray.y); }
  if (ray.y< -0.0001) { stop = min(stop,(-13.0-eye.y)/ray.y); }
  if (stop <= start) { return vec4f(0.0); }
  var trans = 1.0;
  var scatter = vec3f(0.0);
  var highCloudSun = 1.0;
  if (clouds>0.0 && sun.y>0.005) {
    highCloudSun = cloudSunTransmission(eye+ray*mix(start,stop,0.40),sun,seconds,clouds,storm);
  }
  // Keep sample planes fixed in the volume. The surface depth clips the
  // last interval only. Stretching the step grid to the opaque endpoint
  // would transfer depth-map contours to a fully opaque cloud bank.
  let strata = 104.0;
  for (var ix=0; ix<104; ix++) {
    let k0 = f32(ix)/strata; let k1 = f32(ix+1)/strata;
    let front = mix(start,bankEnd,k0*(0.50+0.50*k0));
    if (front>=stop) { break; }
    let back = min(stop,mix(start,bankEnd,k1*(0.50+0.50*k1)));
    let ds = back-front;
    let p = eye + ray*((front+back)*0.5);
    let z = -p.z;
    let reach = smoothstep(30.0,126.0,z);
    if (p.y > sea.y+rise*reach+5.3*(1.0+1.65*reach)) { continue; }
    let across = abs(p.x + 0.10*p.z);
    let span = 16.0 + 0.41*z;
    let edge = smoothstep(13.0,23.0,z) * (1.0-smoothstep(span,span+13.0,across))
      * (1.0-smoothstep(160.0,202.0,z));
    if (edge<0.001) { continue; }
    let advected = (p + vec3f(-0.12,0.0,0.057)*seconds) * (1.0-0.60*reach);
    let roof = seaRoof(p.xz,sea.y,rise,seconds) + seaTuft(advected);
    let below = roof-p.y;
    let body = smoothstep(-0.32,0.95+1.48*reach,below) * smoothstep(-12.0,-7.0,p.y);
    if (body<0.001) { continue; }
    let dens = body * edge * sea.x * 0.65;
    let extinction = exp(-dens*ds);
    // The neighbouring column toward the sun shades the back of each billow.
    // Skylight and transmitted sunlight retain their TOD hues inside the bank.
    let towardSun = seaRoof(p.xz+sun.xz*1.05,sea.y,rise,seconds)+seaTuft(advected+sun*1.05*(1.0-0.60*reach));
    let rim = clamp(0.63*sun.y+(roof-towardSun)*1.05,0.018,1.0);
    let shadowDepth = max(0.0,towardSun - (p.y+1.05*sun.y));
    let direct = rim * exp(-0.73*max(0.0,below)-0.55*shadowDepth) * highCloudSun;
    let toFlash = p-vec3f(${alpineLightningPosition.join(', ')});
    let nearFlash = 1.0/(1.0+dot(toFlash,toFlash)/24000.0);
    let source = skylight*1.8 + air*0.20 + sunlight*(0.055+mix(1.13*direct,0.37*highCloudSun,0.30*reach)) +
      vec3f(0.78,0.87,1.0)*flash*(0.25+1.7*nearFlash);
    scatter += trans*(1.0-extinction)*source;
    trans *= extinction;
    if (trans<0.005) { break; }
  }
  return vec4f(scatter,1.0-trans);
}
fn boltVertex(i: i32) -> vec3f {
  let k=f32(i)/14.0;
  let jitter=vec2f(weatherHash(vec3f(f32(i),3,2)),weatherHash(vec3f(1,7,f32(i))))-0.5;
  let base=mix(vec3f(-26.0,3.0,-110.0),vec3f(-64.0,246.0,-311.0),k);
  return base+vec3f(jitter.x,0.0,jitter.y)*13.0*sin(3.14159*k);
}
fn boltAlongRay(eye: vec3f, ray: vec3f, limit: f32) -> f32 {
  var result=0.0;
  for(var i=0;i<14;i++) {
    let a=boltVertex(i)-eye; let b=boltVertex(i+1)-eye;
    let line=b-a; let aperp=a-dot(a,ray)*ray; let lperp=line-dot(line,ray)*ray;
    let t=clamp(-dot(aperp,lperp)/max(dot(lperp,lperp),0.00001),0.0,1.0);
    let p=a+line*t; let z=dot(p,ray);
    if(z>0.0 && z<limit) {
      let d=length(p-z*ray); let w=0.12+0.0011*z;
      result=max(result,6.5*exp(-d*d/(w*w))+0.43*exp(-d/(w*5.0)));
    }
  }
  return result;
}
// World-space particle slices. Opaque camera-ray distances clip each stratum,
// including at sleeves, shoes, flags and stones; rain and snow are independent.
fn precipitation(eye: vec3f, ray: vec3f, limit: f32, seconds: f32, snow: bool, focalPixels: f32) -> f32 {
  var trans=1.0;
  for(var i=0;i<10;i++) {
    let index=f32(i);
    let z=select(0.9+index*index*0.15, 0.7+index*index*0.19,snow);
    let t=-z/min(ray.z,-0.001);
    if (t>=limit) { break; }
    let p=eye+ray*t;
    let scale=select(0.28,0.34,snow);
    let wind=select(vec2f(1.65,-12.0),vec2f(0.45,-0.82),snow);
    var advect=p.xy-wind*seconds;
    if(snow) { advect.x+=sin(seconds*0.81+z+p.y*1.9)*0.085; }
    let q=advect/scale + vec2f(index*14.41,index*9.13);
    let cell=floor(q);
    let occupancy=select(0.19+0.012*index,0.20+0.014*index,snow);
    if (weatherHash(vec3f(cell+vec2f(41.0,29.0),index+17.0))>occupancy) { continue; }
    let jitter=vec2f(weatherHash(vec3f(cell,index)),weatherHash(vec3f(cell+51.7,index+5.0)))-0.5;
    let d=(fract(q)-0.5-0.5*jitter)*scale;
    let aa=t/max(focalPixels,200.0);
    var opacity=0.0;
    if(snow) {
      let radius=0.004+0.008*weatherHash(vec3f(cell+12.5,index));
      opacity=(1.0-smoothstep(max(0.0,radius-aa),radius+aa,length(d)))*0.68;
    } else {
      let speed=normalize(wind);
      let halfLength=0.025+0.0018*index;
      let streak=d-speed*clamp(dot(d,speed),-halfLength,halfLength);
      opacity=(1.0-smoothstep(0.0007,0.0025+aa,length(streak)))*0.25;
    }
    trans*=1.0-opacity*min(1.0,0.028/max(aa,0.001));
  }
  return 1.0-trans;
}
`;
