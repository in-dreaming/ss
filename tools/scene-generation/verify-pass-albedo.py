"""Inspect plate registration and the former mani-cairn shadow in image coordinates.

Run in the ss root: python tools/scene-generation/verify-pass-albedo.py input.jpg [--output report.json]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'scenes/meadow_dance/backgrounds/mani-pass-valley.jpg'
REFERENCE = np.array([1440, 810])
# The rectangles for the inscription contain the actual cut strokes, not the slab rim.
# Each flag sample covers a hanging flag and its boundary with the valley.
REGIONS = {
    'engravedLetters': [(1028,589,1077,609)],
    'prayerFlags': [(1135,474,1169,567), (1171,455,1207,540), (1198,434,1243,505),
                    (1255,390,1302,489), (1281,438,1330,515), (1332,525,1389,604)],
    'centralPass': [(370,645,900,807)],
    'distantRidges': [(120,95,296,202), (489,121,778,243), (892,103,1110,186)],
}
# X, upper edge, lower edge. In each column the dark strip is the cairn shadow.
# Measurements compare the median of the interior to strips on both sides.
PROFILES = [(1240,731,785), (1280,736,793), (1320,747,792), (1360,757,795)]

def linear(rgb):
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)

def measure_shadow(image):
    image=cv2.resize(image,tuple(REFERENCE),interpolation=cv2.INTER_AREA)
    luminance=linear(image[:,:,::-1]/255.) @ np.array([.2126,.7152,.0722])
    result=[]
    for x,up,low in PROFILES:
        def median(row1,row2):
            return float(np.median(luminance[row1:row2,x-9:x+10]))
        interior=median(up+6,low-6)
        lit=np.median([median(up-13,up-5),median(low+5,min(low+15,810))])
        result.append({'x':x,'insideY':[up+6,low-6], 'insideLinearY':interior,
                        'outsideLinearY':float(lit),'insideToOutside':float(interior/lit)})
    return result

def edge_checks(source,image):
    def luminance(im):
        im=cv2.resize(im,tuple(REFERENCE),interpolation=cv2.INTER_AREA)[:,:,::-1]
        return linear(im.astype(np.float32)/255) @ np.float32([.2126,.7152,.0722])
    y0,y1=map(luminance,(source,image))
    def sample(lum,x,y,wx=4,wy=1):
        return np.median(lum[y-wy:y+wy+1,x-wx:x+wx+1])
    # The surveyed shadow band establishes a search window only. The edge is
    # located on the original photograph, identically for every edited candidate.
    observations=[]
    for x in range(1220,1413,3):
        centre=np.interp(x,[1220,1240,1280,1320,1360,1400,1412],[726,731,736,747,757,778,780])
        coords=range(int(centre-7),int(centre+8))
        def contrast(lum,y):
            outside=sample(lum,x,y-3)
            inside=sample(lum,x,y+3)
            return float((outside-inside)/max(outside+inside,.002))
        edge=max(coords,key=lambda y:contrast(y0,y))
        if contrast(y0,edge)>.55: observations.append([contrast(y0,edge),contrast(y1,edge)])
    # Three narrow pole/flag-associated cast stripes measured independently of
    # the large cairn cast. Averaging both sides controls for terrain brightness.
    stripe=[]
    for x,y in [(1388,661),(1402,663),(1419,666)]:
        def ratio(lum):
            reference=(sample(lum,x,y-5)+sample(lum,x,y+5))*.5
            return float(sample(lum,x,y)/reference)
        stripe.append([ratio(y0),ratio(y1)])
    return {'primaryTopEdge':{'samples':len(observations),'medianSignedMichelsonPhotoVsCandidate':
                np.median(observations,axis=0).tolist()},
            'secondaryFlagCast':{'centres':[[1388,661],[1402,663],[1419,666]],
                'medianCentreToFlankRatioPhotoVsCandidate':np.median(stripe,axis=0).tolist()}}
            
def matches(reference, candidate, rectangles):
    h,w=reference.shape[:2]
    scale=np.array([w,h])/REFERENCE
    mask=np.zeros((h,w),np.uint8)
    for l,t,r,b in rectangles:
        x,y=(np.array([l,t])*scale).astype(int); X,Y=(np.array([r,b])*scale).astype(int)
        mask[y:Y,x:X]=255
    # Restrict SIFT to the local crops to prevent an apparent registration across
    # other Tibetan glyphs, flags, or mountains. Detect in a small dilated margin.
    left,top,width,height=cv2.boundingRect(mask)
    left,top=max(0,left-35),max(0,top-35)
    right,bottom=min(w,left+width+70),min(h,top+height+70)
    mask=mask[top:bottom,left:right]
    a=reference[top:bottom,left:right]; b=candidate[top:bottom,left:right]
    sift=cv2.SIFT_create(contrastThreshold=.012,edgeThreshold=14)
    def descriptors(asset):
        gray=cv2.cvtColor(asset, cv2.COLOR_BGR2GRAY)
        return sift.detectAndCompute(gray,cv2.dilate(mask,np.ones((13,13),np.uint8)))
    key1,desc1=descriptors(a); key2,desc2=descriptors(b)
    distances=[]
    if desc1 is not None and desc2 is not None and min(len(desc1),len(desc2))>=2:
        matcher=cv2.BFMatcher()
        forward=matcher.knnMatch(desc1,desc2,k=2); reverse=matcher.knnMatch(desc2,desc1,k=2)
        reverse_best={m.queryIdx:m.trainIdx for m,n in reverse if m.distance < .82*n.distance}
        pts=[]; used=set()
        for m,n in forward:
            if m.distance >= .82*n.distance or reverse_best.get(m.trainIdx)!=m.queryIdx: continue
            p=np.array(key1[m.queryIdx].pt); q=np.array(key2[m.trainIdx].pt)
            if not mask[round(p[1]),round(p[0])]: continue
            key=tuple(np.round(p/2).astype(int))
            if key in used: continue
            used.add(key); pts.append([p,q])
        # RANSAC removes repeated texture matches. Report direct displacements
        # of pixel features, before application of any fitted transform.
        if len(pts)>=4:
            pts=np.array(pts); cv2.setRNGSeed(42)
            _,good=cv2.estimateAffinePartial2D(pts[:,0].astype(np.float32),pts[:,1].astype(np.float32),method=cv2.RANSAC,ransacReprojThreshold=2*scale[0])
            if good is not None:
                distances=np.linalg.norm((pts[:,0]-pts[:,1])/scale,axis=1)[good.flatten().astype(bool)]
    out={'uniqueInliers':len(distances),'units':'pixels at 1440x810'}
    if len(distances): out.update(median=float(np.median(distances)),p90=float(np.percentile(distances,90)))
    return out

def material_checks(source,final):
    """Report broad rock-facing contrast separately from ground shadow tests.
    These orientation bins contain naturally different stone colours and crevices.
    Their ratio is a diagnostic of baked directional shading, not a target of 1.
    """
    report=ROOT/'reports/meadow-dance/perception'
    norm_info=json.loads((report/'normal-source.json').read_text())
    normal=cv2.imread(str(report/norm_info['path']))[:,:,::-1].astype(np.float32)/127.5-1
    normal[:,:,0]*=-1
    normal/=np.maximum(.001,np.linalg.norm(normal,axis=2,keepdims=True))
    sun=json.loads((report/'normal-alignment.json').read_text())['cameraSun']
    cosine=normal @ np.array(sun,dtype=np.float32)
    meta=json.loads((ROOT/'scenes/meadow_dance/perception/cairn-region.json').read_text())
    h,w=cosine.shape
    outline=np.array(meta['outline'])*np.array([w,h])/np.array(meta['referenceSize'])
    stone=np.zeros(cosine.shape,np.uint8)
    cv2.fillPoly(stone,[np.round(outline).astype(np.int32)],1)
    side=(stone>0)&(cosine<-.25); face=(stone>0)&(cosine>.50)
    def measurements(im):
        lum=linear(im[:,:,::-1].astype(np.float32)/255) @ np.float32([.2126,.7152,.0722])
        return float(np.median(lum[face])/np.median(lum[side]))
    return {'stoneFacingContrast':{'description':'Median linear luminance of sun-facing / away-facing rock pixels; mixes physical albedo and occlusion.',
            'facePixels':int(face.sum()),'sidePixels':int(side.sum()),
            'photoVsEdited':[measurements(source),measurements(final)]}}
            
def measure(image):
    source=cv2.imread(str(SOURCE))
    if source.shape!=image.shape: raise ValueError('Image dimensions differ; native source pixel registration is required')
    return {'sourceSize':[source.shape[1],source.shape[0]],'referenceFrame':REFERENCE.tolist(),
            'shadowProfiles':measure_shadow(image),
            'photoShadowProfiles':measure_shadow(source),'independentEdges':edge_checks(source,image),
            'materialChecks':material_checks(source,image),
            'featureRegistration':{name:matches(source,image,rects) for name,rects in REGIONS.items()}}

def comparison(source, final, output):
    from PIL import Image, ImageDraw, ImageFont
    crops=[('Mani engraving / stone / grass', (938,532,1228,780)),
           ('Prayer flags', (1130,376,1420,624)),
           ('Cairn shadow on gravel', (1147,671,1437,810))]
    tiles=[cv2.resize(im,tuple(REFERENCE),interpolation=cv2.INTER_AREA) for im in [source,final]]
    card=Image.new('RGB',(900,548),'#202b27'); pen=ImageDraw.Draw(card)
    try: font=ImageFont.truetype('segoeui.ttf',17)
    except OSError: font=ImageFont.load_default()
    for i,img in enumerate(tiles):
        y=i*274
        for j,(name,(x,t,r,b)) in enumerate(crops):
            col=j*300
            tile=Image.fromarray(img[t:b,x:r,::-1]); card.paste(tile,(col+5,y+23))
            pen.text((col+6,y+1),['Photo / ','Relight base / '][i]+name,fill='#f7f1df',font=font)
    card.save(output,quality=94)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('image',type=Path)
    parser.add_argument('--output',type=Path); parser.add_argument('--comparison',type=Path)
    args=parser.parse_args(); image=cv2.imread(str(args.image)); result=measure(image)
    if args.comparison: comparison(cv2.imread(str(SOURCE)),image,args.comparison)
    data=json.dumps(result,indent=2)+'\n'
    if args.output: args.output.write_text(data,encoding='utf8')
    print(data)
