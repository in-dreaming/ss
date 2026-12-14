"""Build eve-head.glb from the unmodified Planet Diving Suit ZIP.

python build_head.py /path/to/Eve-Planet-Diving-Suit.zip [--blender /path/to/blender]
The outer Python needs Pillow and NumPy. Blender 5.1 runs the mesh pass.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def prepare_textures(archive, work):
    from io import BytesIO
    import numpy as np
    from PIL import Image

    def source(name, directory="Model"):
        return Image.open(BytesIO(archive.read("Raw Files/" + directory + "/" + name + ".tga"))).convert("RGBA")

    def save(image, name):
        image.save(work / (name + ".png"), compress_level=5)

    def normal(name, size, directory="Model"):
        tex = source(name, directory).convert("RGB")
        tex.thumbnail((size, size), Image.Resampling.LANCZOS)
        red, green, blue = tex.split()
        return Image.merge("RGB", (red, green.point(lambda x: 255 - x), blue))

    def rgba(rgb, alpha):
        rgb.putalpha(alpha)
        return rgb

    save(source("Tex_P_EVE_Head_A").convert("RGB"), "skin")
    save(normal("Tex_P_EVE_Head_N", 2048), "skin-normal")
    ao, rough, specular, scatter = source("CH_P_EVE_Head_ORSS").split()
    save(Image.merge("RGB", (ao, rough.point(lambda x: round(74 + x * 0.57)), Image.new("L", ao.size))), "skin-orm")
    save(source("Tex_P_EVE_Teeth_A").convert("RGB").resize((512, 512)), "teeth")
    save(source("CH_W_Sword_02_D", "Weapon").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), "pin")
    save(normal("CH_W_Sword_02_N", 1024, "Weapon"), "pin-normal")

    # CH_HR_Ponytail contains packed strand data. The separate opacity texture has
    # individual fibres; its alpha channel is solid. Use the actual grayscale mask.
    strand, variation, depth, clump = source("CH_HR_Ponytail").split()
    variance = np.array(variation, dtype=np.float32) / 255
    detail = np.array(strand, dtype=np.float32) / 255
    value = 0.40 + 0.44 * variance + 0.16 * detail
    tints = np.array([65, 46, 42], dtype=np.float32)
    hair = Image.fromarray((value[:, :, None] * tints).astype(np.uint8))
    save(rgba(hair, source("PonyTail_Alpha").getchannel("R")), "hair")
    brow = source("Tex_P_EVE_eyebrow_O").getchannel("R")
    save(rgba(Image.new("RGB", brow.size, (44, 31, 28)), brow), "brow")

    # The original eye shader combines independently projected iris/sclera maps.
    # Bake both into the FBX eye UVs. The front pole is (0.5, 0.5).
    side = 1024
    sclera = source("T_EyeScleraBaseColor").convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    iris_side = 226
    iris = source("S_EyeIrisBaseColor").convert("RGB").resize((iris_side, iris_side), Image.Resampling.LANCZOS)
    yy, xx = np.mgrid[:iris_side, :iris_side]
    radius = np.hypot(xx + 0.5 - iris_side / 2, yy + 0.5 - iris_side / 2) / (iris_side / 2)
    edge = Image.fromarray((255 * np.clip((1 - radius) / 0.07, 0, 1)).astype(np.uint8))
    sclera.paste(iris, ((side - iris_side) // 2,) * 2, edge)
    save(sclera, "eye")


def bake_blender(work, out):
    import bpy
    import bmesh
    from mathutils import Matrix, Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)

    def make_material(name, base=None, normal=None, rough=0.5, metal=0.0, opacity=False, tint=None):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        shader = nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
        if base == "eye":
            shader.inputs["Coat Weight"].default_value = 1.0
            shader.inputs["Coat Roughness"].default_value = 0.055
        if base == "hair":
            shader.inputs["Specular IOR Level"].default_value = 0.27
        if tint:
            shader.inputs["Base Color"].default_value = (*tint, 1)

        def texture(filename, data=False):
            t = nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(str(work / (filename + ".png")), check_existing=True)
            if data:
                t.image.colorspace_settings.name = "Non-Color"
            return t

        if base:
            tex = texture(base)
            links.new(tex.outputs["Color"], shader.inputs["Base Color"])
            if opacity:
                # glTF's mask mode preserves strand depth ordering in both WebGPU and WebGL.
                gate = nodes.new("ShaderNodeMath")
                gate.operation = "GREATER_THAN"
                gate.inputs[1].default_value = 0.10 if base == "hair" else 0.20
                links.new(tex.outputs["Alpha"], gate.inputs[0])
                links.new(gate.outputs[0], shader.inputs["Alpha"])
        if normal:
            nm = nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.70 if base == "skin" else 0.75
            links.new(texture(normal, True).outputs["Color"], nm.inputs["Color"])
            links.new(nm.outputs["Normal"], shader.inputs["Normal"])
        if base == "skin":
            separate = nodes.new("ShaderNodeSeparateColor")
            links.new(texture("skin-orm", True).outputs["Color"], separate.inputs["Color"])
            links.new(separate.outputs["Green"], shader.inputs["Roughness"])
            links.new(separate.outputs["Blue"], shader.inputs["Metallic"])
            # The exporter recognises its named glTF Material Output node for occlusion.
            group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            node = nodes.new("ShaderNodeGroup")
            node.node_tree = group
            links.new(separate.outputs["Red"], node.inputs["Occlusion"])
        mat.use_backface_culling = False
        return mat

    materials = {
        "MI_EVE_Head_V02_Jali": make_material("EVE skin", "skin", "skin-normal"),
        "MI_EyeRefractive1": make_material("EVE iris and sclera", "eye", rough=0.16),
        "MI_EyeBrow1": make_material("EVE brows", "brow", rough=0.64, opacity=True),
        "NewMaterial": make_material("EVE individual lashes", rough=0.62, tint=(0.014, 0.007, 0.005)),
        "MI_Teeth": make_material("EVE teeth", "teeth", rough=0.36),
    }
    hair = make_material("EVE dark hair cards", "hair", rough=0.50, opacity=True)
    pin = make_material("EVE hair ornament", "pin", "pin-normal", rough=0.35, metal=0.70)

    def import_part(filename):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=str(work / filename), use_anim=False)
        parts = set(bpy.data.objects) - before
        rig = next(o for o in parts if o.type == "ARMATURE")
        mesh = next(o for o in parts if o.type == "MESH")
        return mesh, rig

    def bone_matrix(rig, name):
        return rig.matrix_world @ rig.data.bones[name].matrix_local

    face, rig = import_part("Eve Face.fbx")
    head = bone_matrix(rig, "Bip001-Head")
    hair_socket = bone_matrix(rig, "SC_Hair")
    pin_socket = bone_matrix(rig, "SC_HairACC")
    # Transform +X-facing Blender FBXs into -Y-facing Blender; glTF export maps
    # Blender -Y into glTF +Z. Preserve natural head angle instead of levelling the jaw.
    to_head = Matrix.Rotation(-math.pi / 2, 4, "Z") @ Matrix.Translation(-head.translation)
    exported = []

    def rigid(mesh, name, transform, material=None):
        world = mesh.matrix_world.copy()
        if mesh.data.shape_keys:
            mesh.shape_key_clear()
        mesh.modifiers.clear()
        mesh.parent = None
        mesh.vertex_groups.clear()
        mesh.data.transform(to_head @ transform @ world)
        mesh.matrix_world = Matrix.Identity(4)
        old = [s.name for s in mesh.material_slots]
        if material:
            mesh.data.materials.clear()
            mesh.data.materials.append(material)
            for p in mesh.data.polygons:
                p.material_index = 0
        else:
            # Refractive/catchlight/eyeshadow proxy surfaces in Unreal reference
            # scene colour. Baking them as opaque meshes would cover the real eyes.
            remove = {i for i, n in enumerate(old) if n not in materials}
            bm = bmesh.new()
            bm.from_mesh(mesh.data)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in remove], context="FACES")
            bm.to_mesh(mesh.data)
            bm.free()
            for i, n in enumerate(old):
                if n in materials:
                    mesh.data.materials[i] = materials[n]
            for i in sorted(remove, reverse=True):
                mesh.data.materials.pop(index=i)
        mesh.data.update()
        mesh.name = name
        mesh.data.name = name
        exported.append(mesh)

    rigid(face, "EVE face", Matrix.Identity(4))
    front, front_rig = import_part("Eve Hair Front S1.fbx")
    rigid(front, "EVE front hair", hair_socket @ bone_matrix(front_rig, "Bip001-Head").inverted(), hair)
    tail, _ = import_part("Eve Hair Tail S1.fbx")
    rigid(tail, "EVE ponytail", Matrix.Identity(4), hair)
    accessory, accessory_rig = import_part("Eve Hair Pin.fbx")
    # The prop FBX is separate and its rest bounds span only millimetres. Keep the
    # game's head socket, fitting the ornament across ~8 cm at the ponytail root.
    pin_transform = pin_socket @ Matrix.Scale(16, 4) @ bone_matrix(accessory_rig, "Point003").inverted()
    rigid(accessory, "EVE hair ornament", pin_transform, pin)

    def reference(world):
        v = to_head @ Vector(world)
        return [round(c, 6) for c in (v.x, v.z, -v.y)]

    anchors = {
        "units": "metres", "axes": {"up": "+Y", "forward": "+Z"},
        "headBone": [0, 0, 0],
        "neckBone": reference(bone_matrix(rig, "Bip001-Neck").translation),
        "hairPinSocket": reference(pin_socket.translation),
    }
    eyes = {}
    eye_vertices = {v for p in face.data.polygons if face.material_slots[p.material_index].name == "EVE iris and sclera" for v in p.vertices}
    for label, sign in (("left", 1), ("right", -1)):
        verts = [face.data.vertices[v].co for v in eye_vertices if face.data.vertices[v].co.x * sign > 0]
        center = [(min(p[d] for p in verts) + max(p[d] for p in verts)) / 2 for d in range(3)]
        eyes[label] = [round(c, 6) for c in (center[0], center[2], -center[1])]
    anchors["eyeCenters"] = eyes
    anchors["skinLowestY"] = round(min(face.data.vertices[v].co.z for p in face.data.polygons if face.material_slots[p.material_index].name == "EVE skin" for v in p.vertices), 6)

    bpy.ops.object.select_all(action="DESELECT")
    for mesh in exported:
        mesh.select_set(True)
    bpy.context.view_layer.objects.active = face
    bpy.ops.export_scene.gltf(filepath=str(out / "eve-head.glb"), export_format="GLB", use_selection=True,
                              export_yup=True, export_skins=False, export_animations=False, export_morph=False,
                              export_tangents=True)
    (out / "anchors.json").write_text(json.dumps(anchors, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--" in sys.argv:
        workdir, output = sys.argv[sys.argv.index("--") + 1:]
        bake_blender(Path(workdir), Path(output))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("zip", type=Path)
        parser.add_argument("--blender", default="blender")
        parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
        args = parser.parse_args()
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ss-eve-build-") as tmp, zipfile.ZipFile(args.zip) as archive:
            work = Path(tmp)
            for name in ("Eve Face.fbx", "Eve Hair Front S1.fbx", "Eve Hair Tail S1.fbx", "Eve Hair Pin.fbx"):
                (work / name).write_bytes(archive.read("Raw Files/Model/" + name))
            prepare_textures(archive, work)
            subprocess.run([args.blender, "-b", "--python-exit-code", "1", "-P", str(Path(__file__).resolve()),
                            "--", str(work), str(args.out.resolve())], check=True)
