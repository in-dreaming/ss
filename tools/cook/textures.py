"""Bistro texture cooking: DDS (DXT1/DXT5/ATI2-BC5) and TGA -> PNG.

BC5/ATI2 normal maps store only X and Y; the Z channel is reconstructed here.
Pillow decodes ATI2 into RGB with the two stored channels in R and G.

Usage:
  python tools/cook/textures.py --src DIR --quality-out DIR --web-out DIR
                                [--max-web 1024] [--only LIST.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def four_cc(path: Path) -> bytes:
    with path.open("rb") as handle:
        header = handle.read(128)
    if header[:4] != b"DDS " or len(header) < 88:
        return b""
    return header[84:88]


def decode(path: Path) -> tuple[Image.Image, str, bool]:
    suffix = path.suffix.lower()
    if suffix == ".tga":
        return Image.open(path).convert("RGB"), "TGA", False
    cc = four_cc(path)
    image = Image.open(path)
    reconstructed = False
    if cc == b"ATI2":
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        x = rgb[..., 0] / 127.5 - 1.0
        y = rgb[..., 1] / 127.5 - 1.0
        z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
        rgb[..., 2] = (z * 0.5 + 0.5) * 255.0
        image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
        reconstructed = True
    else:
        image = image.convert("RGB")
    return image, (cc.decode("ascii", errors="replace").strip() or "DDS-other"), reconstructed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--quality-out", required=True)
    parser.add_argument("--web-out", required=True)
    parser.add_argument("--max-web", type=int, default=1024)
    parser.add_argument("--only", default=None, help="JSON array of source basenames")
    args = parser.parse_args()

    src = Path(args.src)
    quality_out = Path(args.quality_out)
    web_out = Path(args.web_out)
    quality_out.mkdir(parents=True, exist_ok=True)
    web_out.mkdir(parents=True, exist_ok=True)

    allowed = None
    if args.only:
        allowed = set(json.loads(Path(args.only).read_text(encoding="utf-8")))

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".dds", ".tga"})
    if allowed is not None:
        files = [p for p in files if p.name in allowed]

    log: list[dict] = []
    for index, path in enumerate(files, start=1):
        entry: dict = {"source": path.name, "error": None}
        try:
            image, cc, reconstructed = decode(path)
            entry.update({"fourCC": cc, "normalZReconstructed": reconstructed, "size": list(image.size)})
            stem = path.stem
            quality_file = quality_out / f"{stem}.png"
            image.save(quality_file, "PNG")
            entry["qualityBytes"] = quality_file.stat().st_size

            web = image
            if max(image.size) > args.max_web:
                scale = args.max_web / max(image.size)
                web = image.resize(
                    (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                    Image.LANCZOS,
                )
            web_file = web_out / f"{stem}.png"
            web.save(web_file, "PNG")
            entry["webBytes"] = web_file.stat().st_size
            entry["webSize"] = list(web.size)
        except Exception as exc:  # keep going; failures are recorded, never hidden
            entry["error"] = f"{type(exc).__name__}: {exc}"
        log.append(entry)
        if index % 50 == 0:
            print(f"[textures] {index}/{len(files)}", flush=True)

    report = Path(web_out).parent / "texture-cook-log.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"sourceDir": str(src), "count": len(log), "entries": log}, indent=2), encoding="utf-8")
    failures = [e for e in log if e["error"]]
    print(f"[textures] done: {len(log)} files, {len(failures)} failures, log={report}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
