"""Verify the displayed same-camera relight against the original 1440 x 810 plate."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'reports/meadow-dance/relight/tod'
ROIS = {'engraving':(998,568,1110,634),'prayerFlags':(910,345,1400,640)}
# Fixed reference polygons keep mountains and nearby gravel from accounting
# for a successful feature match on cloth or on the lettering.
PATCHES = {
    'engraving':[[(1019,583),(1060,577),(1091,590),(1082,618),(1020,613)]],
    'prayerFlags':[[(925,602),(1245,350),(1242,379),(927,628)],
                   [(1101,573),(1241,357),(1237,397),(1112,590)],
                   [(1251,349),(1394,460),(1396,490),(1260,383)],
                   [(1252,356),(1366,610),(1349,599),(1247,392)]]}
TRANSECTS = [(1240,731,785),(1280,736,793),(1320,747,792),(1360,757,795)]


def linear_luma(bgr):
    rgb = bgr[:,:,::-1].astype(np.float32)/255
    rgb = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return rgb @ np.array([.2126,.7152,.0722])


def shadow_samples(image):
    luma=linear_luma(image)
    result=[]
    for x,top,bottom in TRANSECTS:
        xs=slice(x-7,x+8)
        # Nearby ground on both sides, one sample per transect. Leave the shadow boundary out.
        core=np.median(luma[top+7:bottom-6,xs])
        above=np.median(luma[top-13:top-4,xs])
        below=np.median(luma[bottom+4:bottom+13,xs])
        result.append(float(core / np.sqrt(max(1e-10,above*below))))
    return result


def landmarks(reference,render,roi):
    box=ROIS[roi]
    x0,y0,x1,y1=box
    region=np.zeros((y1-y0,x1-x0),np.uint8)
    for poly in PATCHES[roi]:
        cv2.fillPoly(region,[np.int32(poly)-[x0,y0]],255)
    # Compare independently detected surface features in common image coordinates.
    sift=cv2.SIFT_create(contrastThreshold=.009)
    def points(image):
        gray=cv2.cvtColor(image[y0:y1,x0:x1], cv2.COLOR_BGR2GRAY)
        return sift.detectAndCompute(cv2.createCLAHE(2.,(5,5)).apply(gray),region)
    k1,d1=points(reference);k2,d2=points(render)
    matches=cv2.BFMatcher().knnMatch(d1,d2,k=2)
    accepted=[a for a,b in matches if a.distance < .79*b.distance]
    if len(accepted)<4: return {'matches':len(accepted),'inliers':0}
    p=np.float32([k1[m.queryIdx].pt for m in accepted])
    q=np.float32([k2[m.trainIdx].pt for m in accepted])
    _,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.4)
    if mask is None:return {'matches':len(accepted),'inliers':0}
    use=mask.ravel().astype(bool)
    # Keep a single orientation per distinct landmark. Report unwarped offsets.
    _,ids=np.unique(np.round(p[use]/1.4),axis=0,return_index=True)
    disp=(q-p)[use][ids]
    mag=np.linalg.norm(disp,axis=1)
    return {'matches':len(accepted),'inliers':len(ids),'medianPx':float(np.median(mag)),
            'p90Px':float(np.percentile(mag,90)),'medianOffsetXY':np.median(disp,axis=0).tolist()}

def detail_sheet(folder,imgs):
    # Keep identical crops, scaling and exposure across all four columns.
    result=Image.new('RGB',(4*280,355),'#202820')
    draw=ImageDraw.Draw(result)
    try: font=ImageFont.truetype('msyh.ttc',18)
    except OSError: font=ImageFont.load_default()
    labels=['原图','只开天光','原晨光','太阳换边']
    for i,(label,frame) in enumerate(zip(labels,imgs.values())):
        draw.text((i*280+9,7),label,fill='white',font=font)
        view=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        for y,box,size in [(39,(1005,565,1117,627),(280,155)),(198,(1127,348,1341,468),(280,157))]:
            result.paste(view.crop(box).resize(size,Image.Resampling.LANCZOS),(i*280,y))
    result.save(folder/'engraving-flags.jpg',quality=96,subsampling=0)


def main(folder):
    ref=cv2.resize(cv2.imread(str(ROOT/'scenes/meadow_dance/backgrounds/mani-pass-valley.jpg')),(1440,810),interpolation=cv2.INTER_AREA)
    imgs={name:cv2.imread(str(folder/(name+'.png'))) for name in ('original','skyOnly-terrain','morning-terrain','reverse-terrain')}
    if any(im is None or im.shape!=ref.shape for im in imgs.values()):raise ValueError('Missing/invalid capture for the calibrated plate')
    detail_sheet(folder,imgs)
    vals={name:shadow_samples(im) for name,im in imgs.items()}
    geometry={name:{roi:landmarks(ref,im,roi) for roi in ROIS} for name,im in imgs.items()}
    recovered={key:cv2.imread(str(folder/(key+'-recovered-material.png'))) for key in ('skyOnly','morning','reverse')}
    materialGeometry={name:{roi:landmarks(ref,im,roi) for roi in ROIS} for name,im in recovered.items()}
    def registered(d): return d['inliers']>=8 and d['p90Px']<=2
    def consistent(mode,roi):
        # Where both light directions expose enough image features, a wrong
        # raw correspondence must fail too. Keep low-observability counts.
        direct=geometry[mode+'-terrain'][roi]
        return registered(materialGeometry[mode][roi]) and (direct['inliers']<8 or registered(direct))
    originalComparison=float(np.abs(cv2.GaussianBlur(ref,(7,7),2).astype(float)-cv2.GaussianBlur(imgs['original'],(7,7),2).astype(float)).mean())
    skyRatio=np.median(vals['skyOnly-terrain'])
    originalRatio=np.median(vals['original'])
    # A factor-of-two band remains visibly dark. 0.70 is the minimum target for
    # the median comparison to surrounding substrate, allowing the grass/gravel mix.
    checks={'severeOriginalShadowMeasured':originalRatio<.25,'skyOldShadowRemoved':skyRatio>=.70 and min(vals['skyOnly-terrain'])>.48,
            'oldLocationLighterUnderReverse':np.median(vals['reverse-terrain'])>1.45*np.median(vals['morning-terrain']),
            'engravingAndFlagsStayRegistered':all(consistent(mode,roi) for mode in recovered for roi in ROIS),
            'sunlitAndSkylitDetailsIndependentlyTrackable':all(registered(geometry[m][r]) for m in ('skyOnly-terrain','morning-terrain') for r in ROIS),
            'originalButtonRestoresOriginalPlate':originalComparison<2.5}
    result={'referenceSize':[1440,810],'transects':TRANSECTS,'linearShadowVsNeighborsByMode':vals,'skyMedianRatio':float(skyRatio),
            'originalMedianRatio':float(originalRatio),'imageRegistration':geometry,'registrationAfterDividingOutMeasuredIrradiance':materialGeometry,
            'originalButtonBlurredMeanErrorRGB8':originalComparison,
            'checks':{k:bool(v) for k,v in checks.items()}}
    (folder/'plate-checks.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print(json.dumps(result,ensure_ascii=False))
    return all(checks.values())


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('folder',nargs='?',default=DEFAULT,type=Path)
    raise SystemExit(0 if main(parser.parse_args().folder) else 1)
