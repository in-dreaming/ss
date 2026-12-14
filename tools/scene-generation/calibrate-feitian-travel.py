"""Align the moving dance platform to the contact patch of Aera's fitted shoes.

Run with the ss preview server up. Requires Python, NumPy, SciPy, Playwright and Chrome.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "scenes/meadow_dance"
URL = os.environ.get("SS_PREVIEW_URL", "http://127.0.0.1:5237").rstrip("/")
PROBE = """
async () => {
  const {loadDancer} = await import('/scenes/meadow_dance/dancer.mjs');
  const {Vector3} = await import('three');
  const d = await loadDancer({applyContactTravel: false});
  const p = new Vector3(), previous = {}, previousMin = {}, samples = [];
  for (let i = 0; i < d.frameCount; i++) {
    d.apply(i * d.frameTime);
    const pair = [];
    for (const [side, mesh] of Object.entries(d.shoes)) {
      const points = new Float64Array(mesh.geometry.attributes.position.count * 3);
      let min = Infinity, weight = 0, dx = 0, dz = 0;
      for (let j = 0; j < points.length; j += 3) {
        mesh.getVertexPosition(j / 3, p).applyMatrix4(mesh.matrixWorld).toArray(points, j);
        min = Math.min(min, p.y);
        if (!i) continue;
        // Match a material point to itself on both frames. Changing from heel to
        // toe may move the lowest vertex without indicating sideways foot slip.
        const before = previous[side];
        const height = Math.max(p.y, before[j + 1]);
        if (height > .012) continue;
        const w = Math.exp(-.5 * (height / .0035) ** 2);
        weight += w;
        dx += w * (p.x - before[j]);
        dz += w * (p.z - before[j + 2]);
      }
      pair.push([Math.max(previousMin[side] ?? min, min), weight,
        weight ? dx / weight : 0, weight ? dz / weight : 0]);
      previous[side] = points;
      previousMin[side] = min;
    }
    if (i) samples.push(pair);
  }
  return {samples, frameTime: d.frameTime};
}
"""


def measure():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", executable_path=os.environ.get("CHROME_PATH"))
        try:
            page = browser.new_page()
            page.route("**/measure-fitted-shoes", lambda route: route.fulfill(
                content_type="text/html",
                body='<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js",'
                     '"three/addons/":"/node_modules/three/examples/jsm/"}}</script>'))
            page.goto(URL + "/measure-fitted-shoes")
            return page.evaluate(PROBE)
        finally:
            browser.close()


def fit(rows, frame_time):
    # Full confidence up to 2 mm. Ease out across the 12 mm contact shell.
    height, count = rows[:, :, 0], rows[:, :, 1]
    u = np.clip((.012 - height) / .010, 0, 1)
    confidence = u**2 * (3 - 2*u) * np.minimum(count / 3, 1)
    displacement = rows[:, :, 2:]
    speed = np.linalg.norm(displacement, axis=2) / frame_time
    # During a handover the slower of two low shoes is the steadier support.
    sides = confidence / (1 + 3 * speed)
    drift = (sides[:, :, None] * displacement).sum(axis=1) / np.maximum(sides.sum(axis=1)[:, None], 1e-10)
    contact = confidence.max(axis=1)
    n = len(rows) + 1
    d1 = diags([-1., 1.], [0, 1], shape=(n-1, n))
    d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    # A single least-squares path balances contact velocity, added root speed,
    # acceleration and distance to the original route. Release accumulated offset
    # more strongly in the air. Pin endpoints to retain the full travel distance.
    anchor = .0003 + .015 * (1 - np.r_[contact[:1], contact])**2
    matrix = d1.T @ diags(contact + .010) @ d1 + .4 * (d2.T @ d2) + diags(anchor)
    rhs = -d1.T @ (contact[:, None] * drift)
    path = np.zeros((n, 2))
    path[1:-1] = spsolve(matrix.tocsc()[1:-1, 1:-1], rhs[1:-1])
    return path


if __name__ == "__main__":
    measured = measure()
    frame_time = measured["frameTime"]
    path = fit(np.array(measured["samples"]), frame_time)
    inputs = [SCENE / "foot-clearance.json", SCENE / "dance-shoes.json",
              ROOT / "assets/character/dance/feitian-demo/motion/feitian.bin"]
    result = {
        "frameTime": frame_time, "metresPerUnit": .00001,
        "inputsSha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs},
        "xz": np.rint(path.ravel() * 100000).astype(int).tolist(),
    }
    (SCENE / "foot-travel.json").write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf8")
