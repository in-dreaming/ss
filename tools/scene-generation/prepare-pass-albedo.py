"""Build the registered albedo plate from the two successful NB3 diffuse-light edits.
Run in the ss checkout: python tools/scene-generation/prepare-pass-albedo.py
The full and cropped Flow receipts keep the original edit prompts and media IDs.
"""
import cv2
import json
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCENE=ROOT/'scenes/meadow_dance'
REPORT=ROOT/'reports/meadow-dance/relight/source'
RGB_WEIGHTS=np.float32([.2126,.7152,.0722])

def read(path):
    rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)

def image_from_receipt(name):
    record=json.loads((REPORT/name).read_text('utf8'))
    return read(REPORT/Path(record['image']).name)

def ramp(a,b,x):
    v=np.clip((x-a)/(b-a),0,1)
    return v*v*(3-2*v)

def blur(i,r):
    return cv2.GaussianBlur(i,(0,0),r)

def build(path):
    photo=read(SCENE/'backgrounds/mani-pass-valley.jpg')
    cloudy=image_from_receipt('overcast-gflow.json')
    closeup=image_from_receipt('cairn-gflow.json')
    x,y,w,h=json.loads((REPORT/'cairn-gflow.json').read_text())['originalRect']
    H,W=photo.shape[:2]; scale=W/1440
    patch=cv2.resize(closeup,(w,h),interpolation=cv2.INTER_AREA)
    # Return the edited crop to the exact same camera rays. Match diffuse
    # exposure along the two internal edges before feathering the overlap.
    over=cloudy[y:y+h,x:x+w]
    yy,xx=np.mgrid[:h,:w]
    rim=((xx<40)|(yy<35))
    correction=np.exp(np.median(np.log(np.maximum(over[rim],.008))-
                                np.log(np.maximum(patch[rim],.008)),axis=0))
    patch=np.clip(patch*np.clip(correction,.65,1.22),0,1)
    alpha=ramp(8,100,np.minimum(xx,yy)).astype(np.float32)[:,:,None]
    base=cloudy.copy()
    base[y:y+h,x:x+w]=over*(1-alpha)+patch*alpha

    # Where a diffuse edit consistently raised radiance relative to the sunny
    # plate, extrapolate the remaining illumination change rather than repaint
    # ground. Use a smoothed luminance gain; chroma and engraved detail stay put.
    originalY=photo @ RGB_WEIGHTS
    editedY=base @ RGB_WEIGHTS
    delta=np.log((blur(editedY,2*scale)+.002)/(blur(originalY,2*scale)+.002))
    delta=blur(delta,.8*scale)
    gain=np.exp(.29*np.clip(delta,-.3,2.25))
    # The sky is a separate lighting input; changing the texture of clouds is
    # not a material observation. Preserve the full-frame NB3 sky as supplied.
    depth=np.fromfile(SCENE/'calibration/pass-depth.f32','<f4').reshape(432,768)
    finite=cv2.resize((depth>0).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    base*= (1+(gain-1)*finite)[:,:,None]

    # Detect coherent narrow sun shadows on near terrain. The original photo
    # supplies geometric edge detail. Vertical closing supplies a local
    # same-ground illumination estimate for long, nearly horizontal flag shadows.
    model=json.loads((SCENE/'calibration/camera.json').read_text())
    vv,uu=np.mgrid[:432,:768]; u=(uu+.5)/768; v=(vv+.5)/432
    extr=np.array(model['cameraToWorld'])
    elevation=(extr[1,0]*(u*W-model['cx'])/model['fx']+
               extr[1,1]*(model['cy']-v*H)/model['fy']-extr[1,2])*depth+extr[1,3]
    ground=(1-ramp(.24,.47,np.abs(elevation)))*((depth>0)&(depth<11))
    ground=cv2.resize(ground.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    # Direction of fixed sunlight on this plate, measured from the cairn base
    # and shadow tip supplied in the camera calibration.
    foot,tip=[model['shadowLandmarks'][k] for k in ['foot','shadowTip']]
    slope=(tip[1]-foot[1])/(tip[0]-foot[0])
    yr,xr=np.mgrid[:H,:W].astype(np.float32)
    sourceLog=np.log(blur(originalY,1.25*scale)+.002)
    close=lambda field: cv2.morphologyEx(field,cv2.MORPH_CLOSE,
                          np.ones((round(19*scale)|1,1),np.uint8))
    darkness=close(sourceLog)-sourceLog
    evidence=ramp(.45,1.45,darkness)
    coherence=np.zeros_like(evidence)
    for dx in np.linspace(-13,13,19)*scale:
        coherence+=cv2.remap(evidence,xr+float(dx),yr+float(slope*dx),cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    line=ramp(.24,.61,coherence/19)*ramp(.25,.84,darkness)*ground
    local=blur(np.log((base @ RGB_WEIGHTS)+.002),.62*scale)
    correction=np.clip(close(local)-local,0,2.65)
    base*=np.exp(1.06*line*correction)[:,:,None]

    # Neutralize the broad residual cast on the floor from measured shadow
    # evidence, without shifting or painting any stones, engraving or grass.
    # Estimate nearby lit radiance separately for cool gravel and warm grass.
    # All weights are derived from linear radiance changes and reconstructed
    # height; the diagnostic cross-sections are completely independent.
    strength=ramp(.40,1.22,blur(delta,1.3*scale))*ground
    material=(np.sqrt(base[:,:,1])-np.sqrt(base[:,:,2]))/(np.sqrt(base[:,:,0])+.008)
    turf=ramp(.14,.37,blur(material,1.2*scale))
    logY=np.log((base @ RGB_WEIGHTS)+.002)
    expected=np.zeros_like(logY)
    observed=np.zeros_like(logY)
    for weight in [1-turf,turf]:
        outside=(1-strength)**2*ground*weight
        inside=strength*ground*weight
        expected+=weight*blur(logY*outside,32*scale)/np.maximum(.003,blur(outside,32*scale))
        observed+=weight*blur(logY*inside,7*scale)/np.maximum(.003,blur(inside,7*scale))
    base*=np.exp(.66*strength*np.clip(expected-observed,-.52,.52))[:,:,None]

    # Overcast NB3 edits retain directional shading on the sides of the rocks
    # and ridges. Divide out a bounded Lambertian illumination field. Use dense
    # same-plate NB3 normals for detail and MoGe camera normals for confidence.
    # Normalizing the gain locally preserves broad changes of material colour.
    from_source=json.loads((ROOT/'reports/meadow-dance/perception/normal-source.json').read_text())
    normal_file=ROOT/'reports/meadow-dance/perception'/from_source['path']
    detail=cv2.imread(str(normal_file))[:,:,::-1].astype(np.float32)/127.5-1
    detail[:,:,0]*=-1
    detail/=np.maximum(.001,np.linalg.norm(detail,axis=2,keepdims=True))
    coarse=np.fromfile(SCENE/'calibration/pass-normal.i8','i1').reshape(432,768,3).astype(np.float32)/127
    coarse=cv2.resize(coarse,(W,H),interpolation=cv2.INTER_LINEAR)
    coarse/=np.maximum(.001,np.linalg.norm(coarse,axis=2,keepdims=True))
    confidence=ramp(-.05,.60,(detail*coarse).sum(axis=2))
    sun=json.loads((ROOT/'reports/meadow-dance/perception/normal-alignment.json').read_text())['cameraSun']
    cosine=np.maximum(0,detail @ np.array(sun,dtype=np.float32))
    lighting=np.log(.20+cosine)
    # Ground and sky have independent exposure. Limit amplitude on distant
    # slopes because their estimated normals and daylight are less constrained.
    relief=cv2.resize((ramp(.07,.27,elevation)*((depth>0)&(depth<18))).astype(np.float32),(W,H))
    weight=finite*confidence*(.24+.61*relief)*(1-ground)
    smooth=blur(lighting*finite,60*scale)/np.maximum(.05,blur(finite,60*scale))
    base*=np.exp(weight*np.clip(smooth-lighting,-1.4,1.2))[:,:,None]

    rgb=np.clip(base,0,1)
    encoded=np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
    cv2.imwrite(str(path),cv2.cvtColor(np.uint8(np.round(encoded*255)),cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=SCENE/'backgrounds/mani-pass-albedo.jpg')
    build(parser.parse_args().out)
