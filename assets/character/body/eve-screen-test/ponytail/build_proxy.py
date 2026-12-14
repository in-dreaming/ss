"""Fit the EVE ponytail collision envelope to the unchanged GLB hair cards."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def main():
    here = Path(__file__).resolve().parent
    blob = (here.parent / "eve-head.glb").read_bytes()
    length, = struct.unpack_from("<I", blob, 12)
    scene = json.loads(blob[20:20 + length])
    node = next(n for n in scene["nodes"] if n.get("name") == "EVE ponytail")
    if any(key in node for key in ("matrix", "translation", "rotation", "scale")):
        raise ValueError("The hair mesh must be in EVE head-local metres")
    primitive, = scene["meshes"][node["mesh"]]["primitives"]
    position = scene["accessors"][primitive["attributes"]["POSITION"]]
    view = scene["bufferViews"][position["bufferView"]]
    points = np.ndarray((position["count"], 3), "<f4", blob,
                        28 + length + view.get("byteOffset", 0) + position.get("byteOffset", 0),
                        (view.get("byteStride", 12), 4)).astype(float)

    # Original Ab-TL-HairB01..09 pivots in the exported EVE head frame.
    # The last original bone leaves ~46 cm of cards downstream of the rig.
    pivots = [
        [-.04948, .15793, -.07020], [-.04297, .14110, -.13690],
        [-.07202, .10190, -.21996], [-.06760, -.01670, -.26062],
        [-.05044, -.16757, -.26972], [-.05214, -.32779, -.25687],
        [-.06414, -.46374, -.25065], [-.07858, -.63553, -.26329],
        [-.09045, -.78758, -.25587],
    ]
    for y in np.linspace(-.85, points[:, 1].min(), 8):
        section = points[np.abs(points[:, 1] - y) < .025]
        pivots.append([np.median(section[:, 0]), y, np.median(section[:, 2])])
    pivots = np.asarray(pivots)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pivots, axis=0), axis=1))]
    distances = np.linspace(0, arc[-1], 32)
    centers = np.column_stack([np.interp(distances, arc, pivots[:, axis]) for axis in range(3)])
    segments = np.diff(centers, axis=0)
    means = points[:, None, :] - centers[:-1]
    fraction = np.clip((means * segments).sum(axis=2) / (segments * segments).sum(axis=1), 0, 1)
    lengths = np.linalg.norm(means - fraction[:, :, None] * segments, axis=2)
    index = lengths.argmin(axis=1)
    radius = lengths[np.arange(len(points)), index]
    station = index + fraction[np.arange(len(points)), index]
    sections = [radius[np.abs(station - i) <= 1] for i in range(len(centers))]
    result = {
        "schema": "ss-eve-ponytail-proxy/1",
        "mesh": "EVE_ponytail",
        "units": "metres",
        "space": "EVE replacement.scene local, +Y up, +Z forward",
        "vertexCount": len(points),
        "positionsSha256": hashlib.sha256(points.astype("<f4").tobytes()).hexdigest(),
        "stationCount": len(centers),
        "pinCount": 2,
        "restCenters": centers.round(7).tolist(),
        "radii": [round(float(values.max()), 6) for values in sections],
        "radii95": [round(float(np.percentile(values, 95)), 6) for values in sections],
    }
    (here / "proxy.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
