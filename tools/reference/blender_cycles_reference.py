#!/usr/bin/env python3
"""
Doc §13.2 / §9.3 Offline Path-Traced Reference Generator (Blender 5.2.3 LTS Cycles).

Renders exact-contract linear HDR reference images for Enjin WebGPU benchmark scenes
using Blender Cycles (OptiX / CUDA on RTX 4080 SUPER, automatic CPU fallback):
  - Exact glTF 2.0 Principled BSDF (metallic-roughness GGX + Lambert)
  - Exact procedural geometry, camera FOV, directional sun, emissive panel,
    noShadowCast ceiling/emissive visibility, transparent pane, and volumetric fog
  - Doc §13.2 dual independent random-seed convergence verification (Seed A = 36449,
    Seed B = 72898), checking linear SMAPE (darkRegionEpsilon=0.01) & ACES SSIM
  - Exports lossless 32-bit OpenEXR (`.exr`), top-left packed Float32 RGBA (`.f32`),
    ACES preview PNG (`.png`), and SHA-256 `manifest.json`.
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
    """Three.js right-handed Y-up (x, y, z) -> Blender right-handed Z-up (x, -z, y)."""
    return (p[0], -p[2], p[1])


def three_to_blender_size(s: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (s[0], s[2], s[1])


def aces_gamma_np(linear_rgba: np.ndarray) -> np.ndarray:
    """Exact NumPy twin of `acesGamma` in `src/platform/three/tsl.ts` & `src/benchmark/metrics.ts`."""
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
    """Write an 8-bit sRGB ACES-tonemapped preview PNG using Blender's built-in image writer."""
    h, w, _ = rgba_top_left.shape
    srgb = np.clip(aces_gamma_np(rgba_top_left), 0.0, 1.0)
    # Blender Image pixels are bottom-left origin RGBA float32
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


def build_t01_scene(
    bpy_mod: Any,
    Vector: Any,
    camera_pos: Tuple[float, float, float],
    camera_target: Tuple[float, float, float],
    fov_deg: float,
    fog_enabled: bool,
    width: int,
    height: int,
    samples: int,
    seed: int,
) -> str:
    bpy_mod.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy_mod.context.scene
    dev_label = configure_cycles_device(bpy_mod, scene)

    scene.cycles.samples = samples
    scene.cycles.seed = seed
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_indirect = 10.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0

    # Strict-screen black world background (zero ambient sky fallback)
    world = bpy_mod.data.worlds.new("StrictWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0
    scene.world = world

    def make_pbr_mat(
        name: str,
        color: Tuple[float, float, float],
        rough: float = 0.8,
        metal: float = 0.0,
        emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Any:
        mat = bpy_mod.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.5
        if max(emissive) > 0.0:
            bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 1.0
        return mat

    def make_glass_panel_mat(name: str, color: Tuple[float, float, float], opacity: float) -> Any:
        mat = bpy_mod.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mix = nt.nodes.new("ShaderNodeMixShader")
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (*color, 1.0)
        mix.inputs["Fac"].default_value = opacity
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(diff.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        return mat

    def add_box(
        name: str,
        pos: Tuple[float, float, float],
        size: Tuple[float, float, float],
        color: Tuple[float, float, float],
        rough: float = 0.8,
        metal: float = 0.0,
        emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        no_shadow_cast: bool = False,
        transparent_opacity: float | None = None,
    ) -> Any:
        bpy_mod.ops.mesh.primitive_cube_add(size=1.0, location=three_to_blender_pos(pos))
        obj = bpy_mod.context.active_object
        obj.name = name
        obj.scale = three_to_blender_size(size)
        if transparent_opacity is not None:
            obj.data.materials.append(make_glass_panel_mat(name, color, transparent_opacity))
        else:
            obj.data.materials.append(make_pbr_mat(name, color, rough, metal, emissive))
        if no_shadow_cast:
            obj.visible_shadow = False
        return obj

    # Exact T01 geometry from src/scene/proceduralRoom.ts
    add_box("wall_back", (0.0, 1.5, -2.0), (4.0, 3.0, 0.08), (0.85, 0.85, 0.85))
    add_box("floor", (0.0, 0.0, 0.0), (4.0, 0.08, 4.0), (0.8, 0.8, 0.8))
    add_box("wall_left_red", (-2.0, 1.5, 0.0), (0.08, 3.0, 4.0), (0.85, 0.12, 0.12))
    add_box("wall_right_green", (2.0, 1.5, 0.0), (0.08, 3.0, 4.0), (0.1, 0.75, 0.2))
    add_box("ceiling", (0.0, 3.0, 0.0), (4.0, 0.08, 4.0), (0.72, 0.72, 0.72), no_shadow_cast=True)
    add_box("divider", (0.9, 0.8, -0.7), (0.08, 1.6, 1.4), (0.8, 0.8, 0.78))
    add_box(
        "emissive_panel_moving",
        (0.0, 1.9, -1.85),
        (1.2, 0.7, 0.04),
        (1.0, 1.0, 1.0),
        emissive=(3.2, 3.0, 2.7),
        no_shadow_cast=True,
    )
    add_box(
        "transparent_panel",
        (-1.35, 1.15, 0.45),
        (1.05, 1.15, 0.002),
        (0.5, 0.7, 0.9),
        no_shadow_cast=True,
        transparent_opacity=0.45,
    )

    bpy_mod.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=32, radius=0.55, location=three_to_blender_pos((-0.55, 0.62, -0.35))
    )
    sph = bpy_mod.context.active_object
    sph.name = "metal_sphere"
    bpy_mod.ops.object.shade_smooth()
    sph.data.materials.append(make_pbr_mat("metal_sphere", (0.9, 0.9, 0.92), rough=0.12, metal=1.0))

    # Optional volumetric fog medium matching T01 local_fog_box + global fog
    if fog_enabled:
        bpy_mod.ops.mesh.primitive_cube_add(size=1.0, location=three_to_blender_pos((0.0, 1.4, -0.4)))
        fog_obj = bpy_mod.context.active_object
        fog_obj.name = "local_fog_box"
        fog_obj.scale = three_to_blender_size((3.2, 2.6, 3.2))
        vol_mat = bpy_mod.data.materials.new("LocalFogVol")
        vol_mat.use_nodes = True
        nt = vol_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (0.72, 0.76, 0.82, 1.0)
        vol.inputs["Density"].default_value = 0.018
        vol.inputs["Anisotropy"].default_value = 0.45
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
        fog_obj.data.materials.append(vol_mat)

    # Directional Sun matching directLightingFeature.ts: dir=[0.4, 0.8, 0.3], color=(1, 0.96, 0.9), intensity=2.0
    sun_data = bpy_mod.data.lights.new(name="Sun", type="SUN")
    sun_data.energy = 2.0
    sun_data.color = (1.0, 0.96, 0.9)
    sun_data.angle = math.radians(1.0)
    sun_obj = bpy_mod.data.objects.new(name="Sun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    # Direction light rays TRAVEL = -sun_dir_to_light
    sun_travel_three = (-0.4, -0.8, -0.3)
    sun_travel_bl = Vector(three_to_blender_pos(sun_travel_three)).normalized()
    sun_obj.rotation_euler = sun_travel_bl.to_track_quat("-Z", "Y").to_euler()

    # Camera matching Three.js PerspectiveCamera (vertical FOV)
    cam_data = bpy_mod.data.cameras.new(name="Camera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.lens = 12.0 / math.tan(math.radians(fov_deg) * 0.5)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 1000.0
    cam_obj = bpy_mod.data.objects.new(name="Camera", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    c_pos = Vector(three_to_blender_pos(camera_pos))
    c_tgt = Vector(three_to_blender_pos(camera_target))
    cam_obj.location = c_pos
    cam_obj.rotation_euler = (c_tgt - c_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    return dev_label


def render_exr_to_numpy(bpy_mod: Any, exr_path: str, width: int, height: int) -> np.ndarray:
    bpy_mod.context.scene.render.filepath = exr_path
    bpy_mod.ops.render.render(write_still=True)
    img = bpy_mod.data.images.load(exr_path, check_existing=False)
    buf = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy_mod.data.images.remove(img)
    arr = buf.reshape((height, width, 4))
    # Flip from Blender bottom-left origin to WebGPU top-left origin
    return np.ascontiguousarray(np.flip(arr, axis=0))


def main() -> None:
    try:
        import bpy  # type: ignore
        from mathutils import Vector  # type: ignore
    except ImportError:
        print("[blender_cycles_reference] must be run inside Blender (`blender -b --python ...`).", file=sys.stderr)
        sys.exit(2)

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/reference")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=270)
    parser.add_argument("--spp-per-seed", type=int, default=2048)
    parser.add_argument("--seed-a", type=int, default=36449)
    parser.add_argument("--seed-b", type=int, default=72898)
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)

    specs = [
        {
            "sceneId": "t01_color_bounce_box",
            "milestone": "M1",
            "description": "T01 Cornell Box (strict_screen, default camera, pure GI + SSR without fog)",
            "camera_pos": (0.0, 1.6, 4.0),
            "camera_target": (0.0, 1.2, 0.0),
            "fov_deg": 60.0,
            "fog": False,
        },
        {
            "sceneId": "t01_mirror_sphere",
            "milestone": "M1",
            "description": "T01 Metallic Sphere closeup (roughness=0.12, metallic=1.0) reflecting red/green walls & emissive panel",
            "camera_pos": (-0.35, 1.05, 1.35),
            "camera_target": (-0.55, 0.62, -0.35),
            "fov_deg": 48.0,
            "fog": False,
        },
        {
            "sceneId": "t01_fog_volume",
            "milestone": "M3",
            "description": "T01 with Beer-Lambert volumetric fog enabled (local_fog_box)",
            "camera_pos": (0.0, 1.6, 4.0),
            "camera_target": (0.0, 1.2, 0.0),
            "fov_deg": 60.0,
            "fog": True,
        },
    ]

    dev_label = "Cycles"
    entries: List[Dict[str, Any]] = []

    for spec in specs:
        t0 = time.time()
        sid = spec["sceneId"]
        exr_a = os.path.join(args.output, f"_{sid}_seedA.exr")
        exr_b = os.path.join(args.output, f"_{sid}_seedB.exr")

        dev_label = build_t01_scene(
            bpy, Vector, spec["camera_pos"], spec["camera_target"], spec["fov_deg"],
            spec["fog"], args.width, args.height, args.spp_per_seed, args.seed_a,
        )
        img_a = render_exr_to_numpy(bpy, exr_a, args.width, args.height)

        build_t01_scene(
            bpy, Vector, spec["camera_pos"], spec["camera_target"], spec["fov_deg"],
            spec["fog"], args.width, args.height, args.spp_per_seed, args.seed_b,
        )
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
        # Keep Seed A EXR as canonical EXR archive and clean temp B
        if os.path.exists(exr_keep):
            os.remove(exr_keep)
        os.replace(exr_a, exr_keep)
        if os.path.exists(exr_b):
            os.remove(exr_b)

        elapsed = time.time() - t0
        entries.append(
            {
                "sceneId": sid,
                "milestone": spec["milestone"],
                "description": spec["description"],
                "camera": {
                    "position": list(spec["camera_pos"]),
                    "target": list(spec["camera_target"]),
                    "fovDegrees": spec["fov_deg"],
                },
                "fogEnabled": spec["fog"],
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
            }
        )
        print(
            f"[blender_cycles] {sid}: dual-seed SMAPE={conv_smape:.4f}, SSIM={conv_ssim:.4f} "
            f"(converged={converged}) in {elapsed:.2f}s"
        )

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
        "scenes": entries,
    }
    manifest_path = os.path.join(args.output, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[blender_cycles] wrote {manifest_path}")


if __name__ == "__main__":
    main()
