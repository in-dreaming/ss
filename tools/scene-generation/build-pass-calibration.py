"""Recover the fixed pass camera and visible near geometry from its original photograph.

Install MoGe-2 (github.com/microsoft/MoGe @ 925b8ed) and its pinned utils3d.
Run `python tools/scene-generation/build-pass-calibration.py` with a CUDA torch.
`--weights` accepts a local copy of Ruicheng/moge-2-vitl-normal/model.pt.
`--prediction-cache` optionally retains the original-resolution inference for repeat measurements.
"""
import argparse
from hashlib import sha256, file_digest
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "scenes/meadow_dance"
PHOTO = SCENE / "backgrounds/mani-pass-valley.jpg"
OUTPUT = SCENE / "calibration"
MODEL = "Ruicheng/moge-2-vitl-normal"
REVISION = "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"
CKPT_SHA = "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01"
SOURCE_SHA = sha256(PHOTO.read_bytes()).hexdigest()
TOKENS = 2500
EYE_HEIGHT = 1.55  # Full scene-generation prompt, before either camera estimate existed.


def infer(weights, cache):
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved['photo_sha']) != SOURCE_SHA or str(saved['weights_sha']) != CKPT_SHA or int(saved['tokens']) != TOKENS:
                raise ValueError("Prediction cache does not match image/weights/inference parameters")
            return saved['depth'], saved['normal'], saved['intrinsics']
    import torch
    from huggingface_hub import hf_hub_download
    from moge.model.v2 import MoGeModel
    checkpoint = weights or Path(hf_hub_download(MODEL, 'model.pt', revision=REVISION))
    with open(checkpoint, 'rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != CKPT_SHA:
            raise ValueError("Weight checksum does not match the pinned MoGe-2 release")
    image = cv2.cvtColor(cv2.imread(str(PHOTO)), cv2.COLOR_BGR2RGB)
    print('Inferring full original RGB', image.shape, 'on', torch.cuda.get_device_name(0), flush=True)
    model = MoGeModel.from_pretrained(str(checkpoint)).eval().to('cuda')
    with torch.inference_mode():
        raster = torch.tensor(image, device='cuda').permute(2, 0, 1).float().div_(255)
        result = model.infer(raster, num_tokens=TOKENS, fov_x=None, apply_mask=True, use_fp16=True)
    depth = result['depth'].float().cpu().numpy()
    normals = result['normal'].float().cpu().numpy().astype(np.float16)
    k = result['intrinsics'].float().cpu().numpy()
    if cache:
        np.savez(cache, depth=depth, normal=normals, intrinsics=k, photo_sha=SOURCE_SHA, weights_sha=CKPT_SHA, tokens=TOKENS)
    print('Estimated normalized K', k.tolist(), flush=True)
    return depth, normals, k


def fit_ground(depth, k):
    # Annotated on the original photograph in a 1440x810 reference frame. The
    # polygon is the dancer's gravel/turf shelf and excludes the cairn, ropes,
    # guy-line anchors, left boulder and the fall-away behind the terrace.
    polygon = np.array([[473,661],[595,653],[737,645],[822,640],[880,650],[931,659],
                        [938,700],[941,767],[912,809],[454,809],[484,749],[499,708]])
    height, width = depth.shape
    region = np.zeros((height,width), np.uint8)
    cv2.fillPoly(region,[np.round(polygon * [width/1440,height/810]).astype('int32')],1)
    stride = 5
    v, u = np.nonzero(region[::stride,::stride])
    u, v = u*stride, v*stride
    z = depth[v,u].astype(np.float64)
    valid = np.isfinite(z) & (z>0)
    z, u, v = z[valid], u[valid], v[valid]
    # Pixel centres, origin at the top-left image edge; Three camera looks down -Z.
    points = np.stack([((u+.5)/width - k[0,2])/k[0,0]*z,
                       (k[1,2] - (v+.5)/height)/k[1,1]*z, -z], axis=1)
    xblock = (u/width*1440/48).astype(int)
    yblock = (v/height*810/40).astype(int)
    holdout = (3*xblock + yblock) % 4 == 0
    train = points[~holdout]
    # Deterministic plane RANSAC followed by orthogonal Huber IRLS. Sampling
    # by area in the image gives the physical stage directly in front of camera priority.
    rng = np.random.default_rng(431554475)
    best, score = None, -1
    for ids in rng.integers(0,len(train),size=(650,3)):
        p,q,r = train[ids]
        n = np.cross(q-p,r-p)
        length = np.linalg.norm(n)
        if length < 1e-6: continue
        n /= length
        if n[1] < 0: n *= -1
        if n[1] < .65: continue
        offset = -np.dot(n,p)
        delta = np.abs(train@n + offset)
        cost = np.maximum(0,1-(delta/.07)**2).sum()
        if cost > score: best, score = (n,offset), cost
    if best is None: raise ValueError("No upward-facing fitted support plane")
    n, offset = best
    for _ in range(12):
        residual = train@n + offset
        sigma = max(.005, 1.4826*np.median(np.abs(residual-np.median(residual))))
        w = np.minimum(1,1.345*sigma/np.maximum(np.abs(residual),1e-8))
        center = np.average(train,axis=0,weights=w)
        cov = ((train-center)*w[:,None]).T@(train-center)
        n = np.linalg.eigh(cov)[1][:,0]
        if n[1]<0: n *= -1
        offset = -n@center
    def summary(a):
        return dict(count=len(a),signedMedianM=float(np.median(a)),medianAbsM=float(np.median(np.abs(a))),
                    p90AbsM=float(np.percentile(np.abs(a),90)),p95AbsM=float(np.percentile(np.abs(a),95)),
                    rmsM=float(np.sqrt(np.mean(a*a))),maxAbsM=float(np.max(np.abs(a))))
    errors=points@n+offset
    return n, offset, dict(method="Spatially blocked 75:25 split; RANSAC and orthogonal Huber IRLS on train blocks only",
                            groundPolygonReferenceSize=[1440,810],groundPolygon=polygon.tolist(), sampleStridePx=stride,
                            blockReferencePx=[48,40],train=summary(errors[~holdout]),holdout=summary(errors[holdout]))


def build(depth, normals, k):
    height, width = depth.shape
    up, raw_height, fit = fit_ground(depth,k)
    # Monocular metric scale on this generated landscape puts a standing eye at
    # over 5 m. Use the single specified camera height as the scene gauge, for
    # geometry, camera translation and all residuals together.
    scale = EYE_HEIGHT / raw_height
    raw_residuals = {key:fit[key] for key in ['train','holdout']}
    for key in raw_residuals:
        fit[key] = {name:(float(value*scale) if name.endswith('M') else value)
                    for name, value in raw_residuals[key].items()}
    fit['rawModelMetres'] = raw_residuals
    # Constrain yaw so the optical direction projected onto the ground heads due -Z.
    backward = np.array([0.,0.,1.])
    backward -= up*(up@backward)
    backward /= np.linalg.norm(backward)
    right = np.cross(up,backward)
    c2w = np.eye(4)
    c2w[:3,:3]=np.stack([right,up,backward])
    c2w[1,3]=EYE_HEIGHT
    out_w, out_h = 768,432
    cols=np.minimum(width-1,((np.arange(out_w)+.5)*width/out_w).astype(int))
    rows=np.minimum(height-1,((np.arange(out_h)+.5)*height/out_h).astype(int))
    reduced=depth[rows[:,None],cols[None,:]].copy()
    usable=np.isfinite(reduced)&(reduced>0)
    reduced[~usable]=0
    reduced *= scale
    normal_gl=normals[rows[:,None],cols[None,:]].astype(np.float32)*[1,-1,-1]
    normal_gl[~usable]=0
    OUTPUT.mkdir(exist_ok=True)
    def write(name,data,fmt):
        payload=data.tobytes()
        temp=OUTPUT/(name+'.tmp')
        temp.write_bytes(payload)
        temp.replace(OUTPUT/name)
        return dict(file=name,width=out_w,height=out_h,format=fmt,sha256=sha256(payload).hexdigest())
    dep=write('pass-depth.f32',reduced.astype('<f4'),'float32-le-camera-z')
    nor=write('pass-normal.i8',np.rint(np.clip(normal_gl,-1,1)*127).astype('i1'),'snorm8-xyz-three-camera')
    dep.update(invalidValue=0, unit='metres', order='top-to-bottom, left-to-right; nearest source pixel centre')
    nor.update(invalidValue=[0,0,0], order='top-to-bottom, left-to-right, interleaved XYZ (+X right,+Y up,+Z toward viewer)')
    fx,fy=width*float(k[0,0]),height*float(k[1,1])
    # The prayer-flag mast is separate from the fitted ground. It is a
    # photographic check on direction only; a timber mast on a pass may lean.
    mast_foot=np.array([1255.,596.])
    mast_cap=np.array([1248.,239.])
    vp=np.array([720.+(fx*1440/width)*up[0]/(-up[2]),
                 405.-(fy*810/height)*up[1]/(-up[2])])
    ideal=mast_foot+(vp-mast_foot)*(mast_cap[1]-mast_foot[1])/(vp[1]-mast_foot[1])
    observed=mast_cap-mast_foot
    vertical=ideal-mast_foot
    cosine=np.clip((observed@vertical)/np.linalg.norm(observed)/np.linalg.norm(vertical),-1,1)
    pole=dict(referenceSize=[1440,810],observedFoot=mast_foot.tolist(),observedTop=mast_cap.tolist(),
              expectedTopAtObservedRowIfPlumb=ideal.tolist(),horizontalResidualPx=float(mast_cap[0]-ideal[0]),
              imageAngleFromProjectedVerticalDeg=math.degrees(math.acos(cosine)),
              usedForFit=False,interpretation="Independent image-direction check. The mast is not surveyed to be plumb; the discrepancy combines pole lean, ground slope and model error.")
    record=dict(schema='ss-pass-camera/1',width=width,height=height,fx=fx,fy=fy,
                cx=width*float(k[0,2]),cy=height*float(k[1,2]),pixelCoordinates='Top left image edge is (0,0); first pixel centre is (0.5,0.5)',
                cameraToWorld=c2w.tolist(),convention='Row-major 4x4, Three camera (+X right, +Y up, optical axis -Z) to Y-up world. Ground is y=0. Camera XZ and projected heading define the arbitrary scene origin and yaw.',
                cameraHeightM=EYE_HEIGHT,rawModelCameraHeightM=float(raw_height),metresPerModelMetre=float(scale),
                metricScale='Single scene-scale anchor from the selected background prompt: standing camera 1.55m above the support plane. The monocular model-scale camera height was implausible for this setting. All reconstructed lengths and translations use the same uniform scale.',
                fovXDeg=math.degrees(2*math.atan(width/(2*fx))),fovYDeg=math.degrees(2*math.atan(height/(2*fy))),
                pitchDeg=math.degrees(-math.asin(up[2])),rollDeg=math.degrees(math.atan2(up[0],up[1])),
                groundFit=fit,mastCheck=pole,
                shadowLandmarks=dict(referenceSize=[1440,810],foot=[1062,731],top=[1073,538],shadowTip=[1416,789]),
                depth=dep,normal=nor,sourceImage='../backgrounds/mani-pass-valley.jpg',photoSha256=SOURCE_SHA,
                inference=dict(model=MODEL,revision=REVISION,weightsSha256=CKPT_SHA,codeRevision='925b8ed835a7a9cdb7578ba15c658a0afc969030',
                               tokens=TOKENS,device='cuda',fovInput=None,sourceSize=[width,height],method='MoGeModel.infer with recovered square-pixel focal length, fixed centred principal point, metric scale head, perspective projection and model validity mask'))
    temp=OUTPUT/'camera.json.tmp'
    temp.write_text(json.dumps(record,indent=2)+'\n','utf8')
    temp.replace(OUTPUT/'camera.json')
    print('K+camera', {a:record[a] for a in ['fx','fy','cx','cy','cameraHeightM','fovXDeg','fovYDeg','pitchDeg','rollDeg']},
          'holdout', fit['holdout'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--prediction-cache',type=Path)
    args=parser.parse_args()
    build(*infer(args.weights,args.prediction_cache))
