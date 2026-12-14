"""Inspect a Flow camera-normal image and crop the registered data for the pass.

python tools/scene-generation/calibrate-cairn-normals.py reports/meadow-dance/perception/normal/<file>
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "scenes/meadow_dance"
REPORT = ROOT / "reports/meadow-dance/perception"
REFERENCE = np.array([1440, 810])
PHOTO = SCENE / "backgrounds/mani-pass-valley.jpg"
CONVENTION = "https://aistudio.google.com/docs/image-generation#surface-normals"


def camera_sun():
    model = json.loads((SCENE / 'calibration/camera.json').read_text('utf8'))
    transform = np.array(model['cameraToWorld'])
    rotation, origin = transform[:3,:3], transform[:3,3]
    landmarks = model['shadowLandmarks']
    w, h = landmarks['referenceSize']
    def ray(x, y):
        return rotation @ np.array([(x / w * model['width'] - model['cx']) / model['fx'],
                                    (model['cy'] - y / h * model['height']) / model['fy'], -1])
    def ground(x, y):
        r = ray(x, y)
        return origin - r * (origin[1] / r[1])
    foot = ground(*landmarks['foot'])
    cap = ray(*landmarks['top'])
    t = np.dot((foot-origin)[[0,2]], cap[[0,2]]) / np.dot(cap[[0,2]],cap[[0,2]])
    height = (origin + cap*t)[1] - foot[1]
    cast = (ground(*landmarks['shadowTip']) - foot) / height
    direction = rotation.T @ np.array([-cast[0], 1, -cast[2]])
    return direction / np.linalg.norm(direction)


def smoothstep(a, b, values):
    t = np.clip((values-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def registered_points(gray, sun_proof, silhouette, scale):
    detector = cv2.SIFT_create(contrastThreshold=.010, edgeThreshold=14)
    photo_kp, photo_desc = detector.detectAndCompute(gray, silhouette)
    enhanced = cv2.createCLAHE(2, (8,8)).apply(sun_proof)
    pred_kp, pred_desc = detector.detectAndCompute(enhanced, silhouette)
    matches = cv2.BFMatcher().knnMatch(photo_desc, pred_desc, k=2)
    candidates = [a for a, b in matches if a.distance < .8*b.distance]
    if len(candidates) < 4:
        raise ValueError("Could not register the photographic and predicted stone features")
    photo = np.float32([photo_kp[m.queryIdx].pt for m in candidates])
    pred = np.float32([pred_kp[m.trainIdx].pt for m in candidates])
    cv2.setRNGSeed(1234)
    _, inliers = cv2.estimateAffinePartial2D(pred, photo, method=cv2.RANSAC,
                                             ransacReprojThreshold=2.65*scale)
    valid = inliers[:,0].astype(bool)
    # Different orientations can describe one physical SIFT landmark.
    _, distinct = np.unique(np.round(photo[valid] / (1.3 * scale)), axis=0, return_index=True)
    return photo[valid][distinct], pred[valid][distinct], len(candidates)


def compare_depth_edges(source, normal_source, outline):
    height, width = REFERENCE[::-1]
    mask = np.zeros((height,width),np.uint8)
    ring = np.zeros_like(mask)
    cv2.fillPoly(mask,[outline.astype(np.int32)],255)
    cv2.polylines(ring,[outline.astype(np.int32)],True,255,1)
    interior = cv2.erode(mask,np.ones((9,9),np.uint8))>0
    y = np.indices(mask.shape)[0]
    result = {}
    for name, file in [('depth',source),('normals',normal_source)]:
        field = cv2.resize(cv2.imread(str(file)),tuple(REFERENCE),interpolation=cv2.INTER_AREA)
        edges = np.zeros_like(mask)
        for ch in cv2.split(cv2.GaussianBlur(field,(0,0),.8)):
            edges |= cv2.Canny(ch,28,72)
        dist = cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        result[name] = {
            'strongEdgesInsideErodedMaskFraction': float((edges[interior]>0).mean()),
            'upperOutlineEdgeDistancePxMedianP90': np.percentile(dist[(ring>0)&(y<681)],[50,90]).tolist(),
            'baseOutlineEdgeDistancePxMedianP90': np.percentile(dist[(ring>0)&(y>=681)],[50,90]).tolist(),
        }
    return result


def calibrate(source, depth=None):
    photo_full = cv2.imread(str(PHOTO))
    normal_full = cv2.imread(str(source))
    if photo_full.shape != normal_full.shape:
        raise ValueError("Expected a normal map with the source photo's dimensions")
    h, w = photo_full.shape[:2]
    scale = w / REFERENCE[0]
    x0,y0,x1,y1 = np.round(np.array([942,522,1230,772])*scale).astype(int)
    photo = photo_full[y0:y1,x0:x1]
    normal = normal_full[y0:y1,x0:x1]
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    raw = normal[:,:,::-1].astype(np.float32) / 127.5 - 1
    raw[:,:,0] *= -1
    length = np.linalg.norm(raw, axis=2)
    unit = raw / np.maximum(length[:,:,None], .01)
    cosine = np.maximum(unit @ camera_sun(), 0)
    sun_proof = np.rint(255*cosine).astype('uint8')

    region = json.loads((SCENE / 'perception/cairn-region.json').read_text('utf8'))
    outline = np.asarray(region['outline'], dtype=float) * (REFERENCE / region['referenceSize'])
    local = np.round(outline*scale-[x0,y0]).astype(np.int32)
    mask = np.zeros(gray.shape,np.uint8)
    cv2.fillPoly(mask,[local],255)
    features, predictions, tentative = registered_points(gray,sun_proof,mask,scale)
    errors = np.linalg.norm(features-predictions,axis=1)/scale
    if len(errors)<12 or np.percentile(errors,90)>2.5:
        raise ValueError("Insufficient support for direct sampling in the original coordinates")

    # Confidence is a local quality weight, not a probability. Erode the silhouette,
    # fade away from cross-modal landmarks, and reject RGB triples far from unit length.
    yy,xx = np.indices(gray.shape)
    nearest = cKDTree(features).query(np.stack([xx,yy],axis=-1))[0]/scale
    inside = cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/scale
    confidence = (smoothstep(1.5,6,inside)*(1-smoothstep(20,85,nearest))*
                  (1-smoothstep(.11,.38,np.abs(length-1))))
    alpha = np.rint(confidence*255).astype(np.uint8)
    tile = np.dstack([normal,alpha])
    dest = SCENE/'perception'
    dest.mkdir(exist_ok=True)
    cv2.imwrite(str(dest/'mani-normal.png'),tile)

    # Compare major angular discontinuities to the manually surveyed *outline*
    # separately from texture/ledge keypoints; ground and cap can have similar normals.
    edges = np.zeros_like(gray)
    for channel in cv2.split(cv2.GaussianBlur(normal,(0,0),.8*scale)):
        edges |= cv2.Canny(channel,28,72)
    dist = cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/scale
    boundary = np.zeros_like(mask)
    cv2.polylines(boundary,[local],True,255,1)
    edge_errors = dist[boundary>0]
    strong = alpha>=180
    corr = float(spearmanr(cv2.GaussianBlur(gray,(0,0),2*scale)[strong],
                           cv2.GaussianBlur(cosine,(0,0),2*scale)[strong]).statistic)
    bounds = np.array([x0/w,y0/h,x1/w,y1/h])
    info = dict(uvRect=bounds.tolist(),sourceSize=[w,h],tileSize=[int(x1-x0),int(y1-y0)],
                encoding='RGB data bytes, camera space (+X right, +Y up, +Z toward viewer), nx=1-2r, ny=2g-1, nz=2b-1; normalize',
                alpha='Support weight from silhouette distance, registration landmark coverage and raw normal length',
                sourceSha256=sha256(source.read_bytes()).hexdigest(),sourceFormat=source.suffix.lower(),
                photoSha256=sha256(PHOTO.read_bytes()).hexdigest())
    (dest/'mani-normal.json').write_text(json.dumps(info,indent=2)+'\n','utf8')
    stats = dict(referenceSize=REFERENCE.tolist(),source=str(source.relative_to(ROOT)),officialEncoding=CONVENTION,
                 candidateFeatureMatches=tentative,distinctInliers=len(errors),
                 directFeatureRegistrationErrorPixels=np.percentile(errors,[50,90,100]).tolist(),
                 medianOffsetXY=(np.median(features-predictions,axis=0)/scale).tolist(),
                 photoOutlineToStrongNormalEdgePixels=np.percentile(edge_errors,[50,90,100]).tolist(),
                 supportAboveHalf=float((alpha>=128).sum()/(mask>0).sum()),
                 solarCosineVsOriginalLumaSpearman=corr,
                 medianRawLength=float(np.median(length[mask>0])),cameraSun=camera_sun().tolist(),
                 registration='Pixel centres are sampled at native resolution; no geometric warp applied.',
                 interpretation='Photometric rank correlation measures consistency with the plate; it is not a measurement of true surface normal accuracy.')
    REPORT.mkdir(exist_ok=True,parents=True)
    if depth is not None:
        stats['depthBoundaryComparison'] = compare_depth_edges(depth, source, outline)
    (REPORT/'normal-alignment.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
    preview = photo.copy()
    for xy in np.int32(np.rint(features)):
        cv2.circle(preview,xy,3,(0,255,0),1,cv2.LINE_AA)
    cv2.imwrite(str(REPORT/'normal-registration.jpg'),np.hstack([preview,normal,cv2.cvtColor(alpha,cv2.COLOR_GRAY2BGR)]))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--depth', type=Path)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.source.resolve(), args.depth),indent=2))
