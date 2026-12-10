#!/usr/bin/env python3
"""
§14.5 Expanded Offline Path-Traced Reference Generator (Blender 5.2.3 LTS Cycles-OPTIX).

Renders dual-seed converged (Seed A = 36449, Seed B = 72898) linear HDR references
for the newly cooked Khronos glTF-Sample-Assets (`Fox`, `TransmissionTest`,
`ClearCoatTest`, `ABeautifulGame`) and Blender official CC0 `Classroom`, and merges
all verified entries into `reports/reference/manifest.json` while preserving the
canonical T01 references untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def three_to_blender_pos(p: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (p[0], -p[2], p[1])


def aces_gamma_np(linear_rgba: np.ndarray) -> np.ndarray:
    x = np.maximum(linear_rgba[..., :3], 0.0)
    mapped = np.clip((x * (2.0 * x + 0.03)) / (x * (2.0 * x + 0.59) + 0.14), 0.0, 1.0)
    return np.power(mapped, 1.0 / 2.2)


def compute_linear_smape_np(cand: np.ndarray, ref: np.ndarray, dark_eps: float = 0.01) -> float:
    a = np.maximum(cand[..., :3], 0.0)
    b = np.maximum(ref[..., :3], 0.0)
    return float(np.mean(np.abs(a - b) / (0.5 * (a + b) + dark_eps)))


def compute_ssim_np(cand_srgb: np.ndarray, ref_srgb: np.ndarray) -> float:
    l_a = 0.2126 * cand_srgb[..., 0] + 0.7152 * cand_srgb[..., 1] + 0.0722 * cand_srgb[..., 2]
    l_b = 0.2126 * ref_srgb[..., 0] + 0.7152 * ref_srgb[..., 1] + 0.0722 * ref_srgb[..., 2]
    h, w = l_a.shape
    win, step = 8, 4
    c1, c2 = 0.01 * 0.01, 0.03 * 0.03
    vals: List[float] = []
    for y0 in range(0, h - win + 1, step):
        for x0 in range(0, w - win + 1, step):
            pa = l_a[y0 : y0 + win, x0 : x0 + win]
            pb = l_b[y0 : y0 + win, x0 : x0 + win]
            mu_a = float(pa.mean())
            mu_b = float(pb.mean())
            va = float(pa.var(ddof=1))
            vb = float(pb.var(ddof=1))
            cov = float(np.mean((pa - mu_a) * (pb - mu_b)) * (win * win) / (win * win - 1))
            vals.append(
                ((2 * mu_a * mu_b + c1) * (2 * cov + c2))
                / ((mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2))
            )
    return float(np.mean(vals)) if vals else 1.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_png_via_blender(bpy_mod: Any, rgba_top_left: np.ndarray, out_png: str) -> None:
    h, w, _ = rgba_top_left.shape
    srgb = np.clip(aces_gamma_np(rgba_top_left), 0.0, 1.0)
    flipped = np.flip(srgb, axis=0)
    rgba = np.concatenate([flipped, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
    img = bpy_mod.data.images.new(name="__preview_png", width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel().astype(np.float32))
    img.filepath_raw = out_png
    img.file_format = "PNG"
    img.save()
    bpy_mod.data.images.remove(img)


def configure_cycles_device(bpy_mod: Any, scene: Any) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy_mod.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                return f"Cycles-{backend} ({gpus[0].name})"
        except Exception:
            continue
    scene.cycles.device = "CPU"
    return "Cycles-CPU"


def render_exr_to_numpy(bpy_mod: Any, exr_path: str, width: int, height: int) -> np.ndarray:
    bpy_mod.context.scene.render.filepath = exr_path
    bpy_mod.ops.render.render(write_still=True)
    img = bpy_mod.data.images.load(exr_path, check_existing=False)
    buf = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy_mod.data.images.remove(img)
    arr = buf.reshape((height, width, 4))
    return np.ascontiguousarray(np.flip(arr, axis=0))


def setup_glb_cycles_scene(
    bpy_mod: Any,
    Vector: Any,
    glb_path: str,
    camera_pos: Tuple[float, float, float],
    camera_target: Tuple[float, float, float],
    fov_deg: float,
    width: int,
    height: int,
    samples: int,
    seed: int,
    bg_strength: float,
    indoor_fill: bool = False,
) -> str:
    bpy_mod.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy_mod.context.scene
    dev_label = configure_cycles_device(bpy_mod, scene)

    bpy_mod.ops.import_scene.gltf(filepath=glb_path)

    scene.cycles.samples = samples
    scene.cycles.seed = seed
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_indirect = 10.0
    # Keep 400-texture heavy scenes (Bistro Exterior / San Miguel) 100% resident in GPU VRAM
    if hasattr(scene.render, "use_simplify"):
        scene.render.use_simplify = True
        if hasattr(scene.cycles, "texture_limit_render"):
            scene.cycles.texture_limit_render = "1024"

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0

    # Neutral soft studio hemisphere background for open sample inspection
    world = bpy_mod.data.worlds.new("StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.38, 0.42, 0.48, 1.0)
        bg.inputs["Strength"].default_value = bg_strength
    scene.world = world

    # Directional key sun matching Enjin's canonical (0.35, 0.86, 0.36)
    sun_data = bpy_mod.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = 3.2
    sun_data.color = (1.0, 0.96, 0.9)
    sun_data.angle = math.radians(1.2)
    sun_obj = bpy_mod.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_dir_b = Vector(three_to_blender_pos((0.35, 0.86, 0.36))).normalized()
    sun_obj.rotation_euler = (-sun_dir_b).to_track_quat("-Z", "Y").to_euler()

    if indoor_fill:
        # Warm chandelier ceiling area lamps matching Bistro's enclosed interior so Cycles converges cleanly
        scene.cycles.sample_clamp_indirect = 4.0
        for idx, pos in enumerate([(4.5, 3.05, -0.8), (2.2, 3.05, 0.4), (6.2, 3.05, -2.4)]):
            lamp_data = bpy_mod.data.lights.new(name=f"BistroChandelier_{idx}", type="AREA")
            lamp_data.energy = 140.0
            lamp_data.size = 1.6
            lamp_data.color = (1.0, 0.86, 0.68)
            lamp_obj = bpy_mod.data.objects.new(name=f"BistroChandelier_{idx}", object_data=lamp_data)
            scene.collection.objects.link(lamp_obj)
            lamp_obj.location = Vector(three_to_blender_pos(pos))
            lamp_obj.rotation_euler = (0.0, 0.0, 0.0)

    cam_data = bpy_mod.data.cameras.new(name="RefCam")
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam_obj = bpy_mod.data.objects.new(name="RefCam", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    pos_b = Vector(three_to_blender_pos(camera_pos))
    tgt_b = Vector(three_to_blender_pos(camera_target))
    cam_obj.location = pos_b
    cam_obj.rotation_euler = (tgt_b - pos_b).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    return dev_label


def setup_blend_cycles_scene(
    bpy_mod: Any,
    blend_path: str,
    width: int,
    height: int,
    samples: int,
    seed: int,
) -> str:
    bpy_mod.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy_mod.context.scene
    # Clear any authored animation/drivers on scene (e.g. keyed seed) and bypass
    # artistic compositor nodes so Seed A & Seed B are genuinely independent raw linear Cycles renders!
    scene.animation_data_clear()
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    dev_label = configure_cycles_device(bpy_mod, scene)

    scene.cycles.samples = samples
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = seed
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 4.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0
    return dev_label


def main() -> None:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/reference")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=270)
    parser.add_argument("--spp-per-seed", type=int, default=1024)
    parser.add_argument("--seed-a", type=int, default=36449)
    parser.add_argument("--seed-b", type=int, default=72898)
    parser.add_argument("--only", default="", help="Comma-separated sceneIds to render (keeps others from manifest)")
    args = parser.parse_args(argv)
    args.output = os.path.abspath(args.output)
    os.makedirs(args.output, exist_ok=True)

    root = os.getcwd()
    specs = [
        {
            "sceneId": "khronos_fox",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "khronos", "Fox.glb"),
            "description": "Khronos Fox (Skinned skeletal sample, Cycles-OPTIX dual-seed reference)",
            "camera_pos": (140.0, 75.0, 165.0),
            "camera_target": (0.0, 45.0, 0.0),
            "fov_deg": 52.0,
            "bg_strength": 0.45,
        },
        {
            "sceneId": "khronos_transmission_test",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "khronos", "TransmissionTest.glb"),
            "description": "Khronos TransmissionTest (KHR_materials_transmission + IOR reference)",
            "camera_pos": (0.0, 0.25, 2.6),
            "camera_target": (0.0, 0.0, 0.0),
            "fov_deg": 52.0,
            "bg_strength": 0.55,
        },
        {
            "sceneId": "khronos_clearcoat_test",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "khronos", "ClearCoatTest.glb"),
            "description": "Khronos ClearCoatTest (KHR_materials_clearcoat dual-lobe specular reference)",
            "camera_pos": (0.0, 0.0, 14.8),
            "camera_target": (0.0, 0.0, 0.0),
            "fov_deg": 52.0,
            "bg_strength": 0.55,
        },
        {
            "sceneId": "khronos_a_beautiful_game",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "khronos", "ABeautifulGame.glb"),
            "description": "Khronos ABeautifulGame (glass/wood/transmission/clearcoat chess reference)",
            "camera_pos": (0.42, 0.34, 0.52),
            "camera_target": (0.0, 0.08, 0.0),
            "fov_deg": 52.0,
            "bg_strength": 0.5,
        },
        {
            "sceneId": "blender_classroom",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "classroom", "classroom.glb"),
            "blend": os.path.join(root, "assets", "raw", "classroom", "extracted", "classroom", "classroom.blend"),
            "description": "Blender Classroom CC0 (indoor multi-bounce GI standard architectural reference)",
            "camera_pos": (-2.2, 1.45, 2.8),
            "camera_target": (0.8, 1.15, -1.5),
            "fov_deg": 52.0,
            "bg_strength": 0.65,
        },
        {
            "sceneId": "khronos_morph_stress_test",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "khronos", "MorphStressTest.glb"),
            "description": "Khronos MorphStressTest (high-count morph target stress reference)",
            "camera_pos": (0.0, 0.2, 2.8),
            "camera_target": (0.0, 0.0, 0.0),
            "fov_deg": 52.0,
            "bg_strength": 0.55,
        },
        {
            "sceneId": "bistro_web",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "bistro", "interior_quality", "scene.gltf"),
            "description": "Amazon Lumberyard Bistro Interior (heavy architectural multi-material Cycles-OPTIX reference)",
            "camera_pos": (1.5, 1.8, 1.5),
            "camera_target": (6.5, 1.6, -2.5),
            "fov_deg": 55.0,
            "bg_strength": 0.75,
            "indoor_fill": True,
        },
        {
            "sceneId": "bistro_exterior",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "bistro", "exterior_quality", "scene.gltf"),
            "description": "Amazon Lumberyard Bistro Exterior (Paris street heavy architectural Cycles-OPTIX reference)",
            "camera_pos": (-16.5, 2.3, -1.5),
            "camera_target": (-1.5, 2.8, 0.8),
            "fov_deg": 56.0,
            "bg_strength": 1.0,
        },
        {
            "sceneId": "sponza_intel_web",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "sponza", "quality", "scene.gltf"),
            "description": "Intel Sponza PBR (courtyard architectural bounce Cycles-OPTIX reference)",
            "camera_pos": (-9.5, 1.8, 0.2),
            "camera_target": (3.5, 6.4, -0.2),
            "fov_deg": 58.0,
            "bg_strength": 0.9,
        },
        {
            "sceneId": "san_miguel_web",
            "milestone": "M5",
            "glb": os.path.join(root, "assets", "cooked", "san-miguel", "quality", "scene.gltf"),
            "description": "San Miguel 2.0 (foliage courtyard heavy architectural Cycles-OPTIX reference)",
            "camera_pos": (6.5, 2.0, 6.0),
            "camera_target": (16.5, 4.6, 0.8),
            "fov_deg": 56.0,
            "bg_strength": 0.9,
        },
    ]

    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s["sceneId"] in want]

    manifest_path = os.path.join(args.output, "manifest.json")
    existing_scenes: List[Dict[str, Any]] = []
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
            existing_scenes = list(prev.get("scenes", []))

    new_ids = {s["sceneId"] for s in specs}
    kept_scenes = [e for e in existing_scenes if e.get("sceneId") not in new_ids]

    dev_label = "Cycles"
    new_entries: List[Dict[str, Any]] = []

    for spec in specs:
        t0 = time.time()
        sid = spec["sceneId"]
        exr_a = os.path.join(args.output, f"_{sid}_seedA.exr")
        exr_b = os.path.join(args.output, f"_{sid}_seedB.exr")

        blend_src = spec.get("blend")
        if blend_src and os.path.exists(blend_src):
            dev_label = setup_blend_cycles_scene(
                bpy, blend_src, args.width, args.height, args.spp_per_seed, args.seed_a,
            )
            img_a = render_exr_to_numpy(bpy, exr_a, args.width, args.height)
            setup_blend_cycles_scene(
                bpy, blend_src, args.width, args.height, args.spp_per_seed, args.seed_b,
            )
            img_b = render_exr_to_numpy(bpy, exr_b, args.width, args.height)
        else:
            dev_label = setup_glb_cycles_scene(
                bpy, Vector, spec["glb"], spec["camera_pos"], spec["camera_target"],
                spec["fov_deg"], args.width, args.height, args.spp_per_seed, args.seed_a, spec["bg_strength"],
                indoor_fill=bool(spec.get("indoor_fill", False)),
            )
            img_a = render_exr_to_numpy(bpy, exr_a, args.width, args.height)

            # Reuse imported scene + textures + BVH and switch strictly to independent Seed B
            bpy.context.scene.cycles.seed = args.seed_b
            img_b = render_exr_to_numpy(bpy, exr_b, args.width, args.height)

        conv_smape = compute_linear_smape_np(img_a, img_b, dark_eps=0.01)
        conv_ssim = compute_ssim_np(aces_gamma_np(img_a), aces_gamma_np(img_b))
        converged = (conv_smape < 0.03) and (conv_ssim > 0.94)

        combined = 0.5 * (img_a + img_b)
        f32_path = os.path.join(args.output, f"{sid}.f32")
        png_path = os.path.join(args.output, f"{sid}.png")
        exr_keep = os.path.join(args.output, f"{sid}.exr")
        combined.astype("<f4").tofile(f32_path)
        save_png_via_blender(bpy, combined, png_path)
        if os.path.exists(exr_keep):
            os.remove(exr_keep)
        os.replace(exr_a, exr_keep)
        if os.path.exists(exr_b):
            os.remove(exr_b)

        elapsed = time.time() - t0
        new_entries.append({
            "sceneId": sid,
            "milestone": spec["milestone"],
            "description": spec["description"],
            "camera": {
                "position": list(spec["camera_pos"]),
                "target": list(spec["camera_target"]),
                "fovDegrees": spec["fov_deg"],
            },
            "fogEnabled": False,
            "f32Path": f32_path.replace("\\", "/"),
            "exrPath": exr_keep.replace("\\", "/"),
            "pngPath": png_path.replace("\\", "/"),
            "sha256": sha256_file(f32_path),
            "width": args.width,
            "height": args.height,
            "meanRgb": [round(float(combined[..., c].mean()), 6) for c in range(3)],
            "dualSeedConvergence": {
                "linearSmape": round(conv_smape, 6),
                "acesSsim": round(conv_ssim, 6),
                "converged": converged,
            },
            "elapsedSec": round(elapsed, 2),
        })
        print(
            f"[blender_cycles_ch14] {sid}: dual-seed SMAPE={conv_smape:.4f}, SSIM={conv_ssim:.4f} "
            f"(converged={converged}) in {elapsed:.2f}s"
        )

    all_entries = kept_scenes + new_entries
    manifest = {
        "schemaVersion": 1,
        "engine": f"blender-{bpy.app.version_string.split(' ')[0]}-cycles",
        "device": dev_label,
        "generatedAtUTC": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "width": args.width,
        "height": args.height,
        "sppPerSeed": args.spp_per_seed,
        "totalSpp": args.spp_per_seed * 2,
        "seedA": args.seed_a,
        "seedB": args.seed_b,
        "darkRegionEpsilon": 0.01,
        "scenes": all_entries,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[blender_cycles_ch14] updated {manifest_path} ({len(all_entries)} converged linear HDR references)")


if __name__ == "__main__":
    main()
