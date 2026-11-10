"""Headless Blender FBX -> glTF conversion for BistroExterior.fbx.

FBX2glTF 0.9.7 fails on this 115 MB / 2.8M-triangle FBX with
"Couldn't open file for writing ... .gltf"; Blender 5.2 imports it fine.

Usage:
  blender -b --factory-startup --python blender-fbx-to-gltf.py -- <fbx> <out.gltf>
"""
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :]
if len(argv) != 2:
    raise SystemExit("expected: <input.fbx> <output.gltf>")

fbx_path = os.path.abspath(argv[0])
out_path = os.path.abspath(argv[1])
os.makedirs(os.path.dirname(out_path), exist_ok=True)

# Start from an empty scene: the FBX is a static environment, no rig/animation.
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

print("[blender] importing", fbx_path, flush=True)
bpy.ops.import_scene.fbx(
    filepath=fbx_path,
    use_anim=False,
    use_image_search=True,
    use_custom_normals=True,
    global_scale=1.0,
)
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
triangles = sum(len(mesh.data.polygons) for mesh in meshes)
print(f"[blender] imported {len(meshes)} mesh objects, {triangles} polygons", flush=True)

print("[blender] exporting", out_path, flush=True)
bpy.ops.export_scene.gltf(
    filepath=out_path,
    export_format="GLTF_SEPARATE",
    export_texture_dir="textures",
    export_image_format="AUTO",
    export_keep_originals=False,
    export_materials="EXPORT",
    export_yup=True,
    export_apply=True,
    export_normals=True,
    export_texcoords=True,
    export_tangents=False,
    export_cameras=False,
    export_lights=False,
    export_animations=False,
    export_extras=False,
    export_draco_mesh_compression_enable=False,
    use_selection=False,
)
print("[blender] done", flush=True)
