#!/usr/bin/env python3
"""
Blender 5.2.3 LTS headless exporter converting official CC0 Blender Classroom
(`.blend`) into an Enjin-ready binary glTF 2.0 (`.glb`) with converted Principled
BSDF PBR materials, web-sized textures (<= 1024 px), and calibrated indoor lights.
"""
from __future__ import annotations

import os
import sys
from collections import deque

import bpy  # type: ignore


def find_upstream_nodes(start_socket, target_types: set[str], max_depth: int = 12):
    """Breadth-first upstream walk from a node socket collecting matching nodes."""
    found = []
    visited = set()
    q = deque([(start_socket, 0)])
    while q:
        sock, depth = q.popleft()
        if depth > max_depth or sock is None:
            continue
        for link in getattr(sock, "links", []):
            node = link.from_node
            if node is None or node in visited:
                continue
            visited.add(node)
            if node.type in target_types:
                found.append(node)
            for inp in getattr(node, "inputs", []):
                if inp.is_linked:
                    q.append((inp, depth + 1))
    return found


def pick_diffuse_color_or_image(nt, diffuse_nodes):
    """Extract an Image Texture or fallback RGB color driving the material's diffuse albedo."""
    # Prefer an Image Texture linked upstream of a Diffuse BSDF color input
    for dn in diffuse_nodes:
        col_in = dn.inputs.get("Color")
        if col_in is None:
            continue
        if col_in.is_linked:
            imgs = find_upstream_nodes(col_in, {"TEX_IMAGE"})
            for img_node in imgs:
                if img_node.image is not None and "_AO" not in img_node.image.name.upper():
                    return (img_node.image, None)
            if imgs and imgs[0].image is not None:
                return (imgs[0].image, None)
            # Check for RGB / ColorRamp upstream when procedurally tinted
            rgbs = find_upstream_nodes(col_in, {"RGB", "VALTORGB"})
            for rn in rgbs:
                if rn.type == "RGB":
                    c = rn.outputs[0].default_value
                    return (None, (float(c[0]), float(c[1]), float(c[2]), 1.0))
                if rn.type == "VALTORGB" and len(rn.color_ramp.elements) > 0:
                    mid = rn.color_ramp.elements[len(rn.color_ramp.elements) // 2].color
                    return (None, (float(mid[0]), float(mid[1]), float(mid[2]), 1.0))
        c = col_in.default_value
        return (None, (float(c[0]), float(c[1]), float(c[2]), 1.0))

    # Fallback: any non-AO Image Texture in the node tree not feeding exclusively into Bump/Normal
    bump_imgs = set()
    for n in nt.nodes:
        if n.type in {"BUMP", "NORMAL_MAP"}:
            for inp in n.inputs:
                for bn in find_upstream_nodes(inp, {"TEX_IMAGE"}):
                    bump_imgs.add(bn)
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and n not in bump_imgs:
            if "_AO" not in n.image.name.upper():
                return (n.image, None)
    return (None, None)


def convert_legacy_cycles_materials_to_principled() -> int:
    converted = 0
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nt = mat.node_tree
        outputs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
        if not outputs:
            continue
        out = outputs[0]
        surf_in = out.inputs.get("Surface")
        if surf_in is None:
            continue

        # Already wired directly to a Principled BSDF
        if surf_in.is_linked and surf_in.links[0].from_node.type == "BSDF_PRINCIPLED":
            continue

        diffuse_nodes = [n for n in nt.nodes if n.type == "BSDF_DIFFUSE"]
        glossy_nodes = [n for n in nt.nodes if n.type == "BSDF_GLOSSY"]
        emission_nodes = [n for n in nt.nodes if n.type == "EMISSION"]
        glass_nodes = [n for n in nt.nodes if n.type in {"BSDF_GLASS", "BSDF_REFRACTION"}]
        trans_nodes = [n for n in nt.nodes if n.type == "BSDF_TRANSPARENT"]

        img, col = pick_diffuse_color_or_image(nt, diffuse_nodes)

        # Estimate roughness from glossy nodes or material name
        roughness = 0.72
        metallic = 0.0
        if glossy_nodes:
            r_vals = [float(g.inputs["Roughness"].default_value) for g in glossy_nodes if "Roughness" in g.inputs]
            g_rough = min(r_vals) if r_vals else 0.25
            if not diffuse_nodes:
                roughness = max(0.08, min(0.85, g_rough))
                metallic = 0.85 if ("metal" in mat.name.lower() or "chrome" in mat.name.lower() or "alum" in mat.name.lower()) else 0.25
            else:
                roughness = max(0.22, min(0.88, g_rough * 0.5 + 0.35))

        is_pure_emission = bool(emission_nodes) and not diffuse_nodes and not glossy_nodes and not glass_nodes
        is_glass = bool(glass_nodes) or ("glass" in mat.name.lower() and bool(trans_nodes))

        p_node = nt.nodes.new("ShaderNodeBsdfPrincipled")
        p_node.location = (out.location.x - 300, out.location.y)

        if is_pure_emission:
            en = emission_nodes[0]
            ec = en.inputs["Color"].default_value if "Color" in en.inputs else (1.0, 0.96, 0.88, 1.0)
            st = float(en.inputs["Strength"].default_value) if "Strength" in en.inputs else 1.0
            # Soft sky-warm window portal & chalkboard lamp so indoor HDR never clips white
            if "portal" in mat.name.lower():
                ec = (0.85, 0.92, 1.0, 1.0)
                st = 1.2
            else:
                st = min(st, 2.2)
            p_node.inputs["Base Color"].default_value = (0.04, 0.04, 0.04, 1.0)
            p_node.inputs["Roughness"].default_value = 0.5
            if "Emission Color" in p_node.inputs:
                p_node.inputs["Emission Color"].default_value = (float(ec[0]), float(ec[1]), float(ec[2]), 1.0)
            if "Emission Strength" in p_node.inputs:
                p_node.inputs["Emission Strength"].default_value = st
        else:
            if img is not None:
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = img
                tex.location = (p_node.location.x - 320, p_node.location.y)
                nt.links.new(tex.outputs["Color"], p_node.inputs["Base Color"])
            elif col is not None:
                p_node.inputs["Base Color"].default_value = col
            else:
                # Name-based sensible physical fallback if procedural ColorRamp/ObjectInfo only
                lname = mat.name.lower()
                if "wood" in lname or "desk" in lname or "chair" in lname:
                    p_node.inputs["Base Color"].default_value = (0.42, 0.26, 0.14, 1.0)
                elif "black" in lname or "board" in lname:
                    p_node.inputs["Base Color"].default_value = (0.06, 0.11, 0.08, 1.0)
                elif "beige" in lname or "wall" in lname or "plaster" in lname:
                    p_node.inputs["Base Color"].default_value = (0.68, 0.63, 0.54, 1.0)
                elif "metal" in lname or "iron" in lname or "steel" in lname:
                    p_node.inputs["Base Color"].default_value = (0.45, 0.46, 0.48, 1.0)
                    metallic = 0.8
                elif "plastic" in lname:
                    p_node.inputs["Base Color"].default_value = (0.28, 0.36, 0.42, 1.0)
                else:
                    p_node.inputs["Base Color"].default_value = (0.55, 0.53, 0.50, 1.0)

            p_node.inputs["Roughness"].default_value = roughness
            p_node.inputs["Metallic"].default_value = metallic

            if is_glass:
                p_node.inputs["Base Color"].default_value = (0.86, 0.92, 0.95, 1.0)
                p_node.inputs["Roughness"].default_value = 0.08
                if "Transmission Weight" in p_node.inputs:
                    p_node.inputs["Transmission Weight"].default_value = 0.85
                elif "Transmission" in p_node.inputs:
                    p_node.inputs["Transmission"].default_value = 0.85

        # Rewire Material Output to the new glTF-compatible Principled BSDF
        for link in list(surf_in.links):
            nt.links.remove(link)
        nt.links.new(p_node.outputs["BSDF"], surf_in)
        converted += 1
    return converted


def calibrate_blender_lights() -> None:
    """
    Blender's glTF exporter scales punctual light energy by 683 lm/W (SI lux/cd)
    in STANDARD mode and reads the Cycles EMISSION node Strength when present.
    Calibrate both `light.energy` and any light-tree EMISSION Strength so exported
    glTF lights match Enjin's linear camera exposure (sun ~2.6, indoor lamps ~2.5–4.5).
    """
    for light in bpy.data.lights:
        target = 2.6 / 683.0 if light.type == "SUN" else (4.5 / 54.35 if light.type == "SPOT" else 2.5 / 54.35)
        light.energy = target
        if light.node_tree is not None:
            for n in light.node_tree.nodes:
                if n.type == "EMISSION" and "Strength" in n.inputs:
                    # Remove any legacy Light Falloff links driving Strength, then calibrate directly
                    for link in list(n.inputs["Strength"].links):
                        light.node_tree.links.remove(link)
                    n.inputs["Strength"].default_value = 2.6 / 683.0 if light.type == "SUN" else 2.5 / 86.503


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        print("usage: blender -b --python blender_export_classroom.py -- <in.blend> <out.glb>", file=sys.stderr)
        sys.exit(2)
    in_blend, out_glb = argv[0], argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(out_glb)), exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=in_blend)
    bpy.ops.object.make_local(type="ALL")
    try:
        bpy.ops.file.make_paths_absolute()
    except Exception:
        pass

    converted = convert_legacy_cycles_materials_to_principled()
    calibrate_blender_lights()
    print(f"[blender_export_classroom] converted {converted} legacy Cycles materials to Principled BSDF")

    # Pack & cap huge textures to 1024px so web GLB transfer stays fast & VRAM-friendly
    max_dim = 1024
    for img in bpy.data.images:
        if img.source == "GENERATED":
            continue
        try:
            if not img.packed_file and img.filepath:
                img.pack()
        except Exception:
            pass
        if not img.has_data:
            continue
        w, h = img.size[0], img.size[1]
        if w > max_dim or h > max_dim:
            scale = min(max_dim / float(w), max_dim / float(h))
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            try:
                img.scale(nw, nh)
            except Exception:
                pass

    # Export glTF Binary (.glb) with Y-up standard, PBR materials & calibrated lights
    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=85,
        export_texcoords=True,
        export_normals=True,
        export_lights=True,
    )
    print(f"[blender_export_classroom] exported {out_glb} ({os.path.getsize(out_glb)} bytes)")


if __name__ == "__main__":
    main()
