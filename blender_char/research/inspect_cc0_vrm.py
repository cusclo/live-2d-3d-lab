"""Inspect CC0 VRoid VRM asset (Sendagaya_Shino.vrm) in Blender 5.3 headless:
- Verify embedded VRM0/glTF metadata & CC0 license
- Inspect every mesh, material primitive, vertex/triangle count, bounding box, UVs, shape keys
- Check whether skin body mesh is complete under outfit (arms, torso, hands, legs) & inspect head/face/ear/hand topology
- Render clay turnaround + close-up face & hand inspection PNGs into blender_char/research/
"""
import json
import math
import os
import struct
from pathlib import Path

import bpy
from mathutils import Vector

RESEARCH_DIR = Path("/Users/niuxinxin/code/live2d/blender_char/research")
VRM_PATH = RESEARCH_DIR / "Sendagaya_Shino.vrm"
GLB_LINK = RESEARCH_DIR / "Sendagaya_Shino.glb"

if not GLB_LINK.exists():
    os.symlink(VRM_PATH.name, GLB_LINK)

# 1. Parse raw GLB JSON header for exact license & VRM metadata
raw = VRM_PATH.read_bytes()
magic, ver, total_len = struct.unpack("<4sII", raw[:12])
chunk_len, chunk_type = struct.unpack("<I4s", raw[12:20])
gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
vrm_meta = gltf.get("extensions", {}).get("VRM", {}).get("meta", {})
print("=== VRM EMBEDDED LICENSE METADATA ===")
print(json.dumps(vrm_meta, indent=2, ensure_ascii=False))

# 2. Import into clean Blender 5.3 scene
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(GLB_LINK))

print("\n=== IMPORTED OBJECTS & TOPOLOGY ===")
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
print(f"Meshes: {len(meshes)}, Armatures: {len(armatures)}")
for arm in armatures:
    print(f"Armature '{arm.name}': {len(arm.data.bones)} bones")

report = {"vrm_meta": vrm_meta, "meshes": []}
for obj in meshes:
    me = obj.data
    me.calc_loop_triangles()
    # World-space bbox
    mat_w = obj.matrix_world
    pts = [mat_w @ v.co for v in me.vertices]
    if pts:
        mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    else:
        mn = mx = Vector((0, 0, 0))

    mat_counts = {}
    for p in me.polygons:
        mname = me.materials[p.material_index].name if p.material_index < len(me.materials) and me.materials[p.material_index] else "None"
        mat_counts[mname] = mat_counts.get(mname, 0) + 1

    # Check quads vs tris
    n_tris_poly = sum(1 for p in me.polygons if len(p.vertices) == 3)
    n_quads_poly = sum(1 for p in me.polygons if len(p.vertices) == 4)
    sk_names = [kb.name for kb in me.shape_keys.key_blocks] if me.shape_keys else []
    uv_names = [u.name for u in me.uv_layers]

    info = {
        "name": obj.name,
        "verts": len(me.vertices),
        "polys": len(me.polygons),
        "tris": len(me.loop_triangles),
        "poly_tris": n_tris_poly,
        "poly_quads": n_quads_poly,
        "bbox_min": [round(mn.x, 4), round(mn.y, 4), round(mn.z, 4)],
        "bbox_max": [round(mx.x, 4), round(mx.y, 4), round(mx.z, 4)],
        "uv_layers": uv_names,
        "materials_poly_count": mat_counts,
        "shape_key_count": len(sk_names),
        "shape_keys_sample": sk_names[:15],
        "vertex_group_count": len(obj.vertex_groups),
    }
    report["meshes"].append(info)
    print(f"\nMesh: {obj.name}")
    print(f"  verts={info['verts']}, polys={info['polys']} (quads={n_quads_poly}, tris={n_tris_poly}), loop_tris={info['tris']}")
    print(f"  bbox: min={info['bbox_min']} max={info['bbox_max']}")
    print(f"  UVs: {uv_names}, ShapeKeys: {len(sk_names)}, VertexGroups: {len(obj.vertex_groups)}")
    print("  Materials (polys):")
    for mk, mv in sorted(mat_counts.items(), key=lambda x: -x[1]):
        print(f"    {mk}: {mv}")

# Analyze skin-only polygons on Face & Body (bounds of bare skin mesh!)
print("\n=== SKIN MATERIAL SUB-MESH BOUNDS ===")
for obj in meshes:
    me = obj.data
    mat_w = obj.matrix_world
    for mi, mat in enumerate(me.materials):
        if mat is None:
            continue
        if any(k in mat.name.lower() for k in ("skin", "face", "body", "eye", "ear", "mouth")):
            v_idx = set()
            p_cnt = 0
            for p in me.polygons:
                if p.material_index == mi:
                    p_cnt += 1
                    for vi in p.vertices:
                        v_idx.add(vi)
            if v_idx:
                pts = [mat_w @ me.vertices[vi].co for vi in v_idx]
                mn = [round(min(p[i] for p in pts), 4) for i in range(3)]
                mx = [round(max(p[i] for p in pts), 4) for i in range(3)]
                print(f"  {obj.name} :: {mat.name}: {len(v_idx)} verts, {p_cnt} polys, bbox={mn}..{mx}")

# Also analyze hand vertices on Body mesh using hand vertex groups
body_obj = next((o for o in meshes if "Body" in o.name), None)
if body_obj:
    hand_vgs = [vg.name for vg in body_obj.vertex_groups if any(k in vg.name.lower() for k in ("hand", "finger", "thumb", "index", "middle", "ring", "little"))]
    print(f"\nBody hand/finger vertex groups ({len(hand_vgs)}): {hand_vgs[:16]}")
    # Count verts in left hand + fingers
    l_vg_ids = {vg.index for vg in body_obj.vertex_groups if ("_L_" in vg.name or vg.name.endswith("_L")) and any(k in vg.name.lower() for k in ("hand", "thumb", "index", "middle", "ring", "little"))}
    l_hand_verts = [v for v in body_obj.data.vertices if any(g.group in l_vg_ids and g.weight > 0.2 for g in v.groups)]
    if l_hand_verts:
        pts = [body_obj.matrix_world @ v.co for v in l_hand_verts]
        mn = [round(min(p[i] for p in pts), 4) for i in range(3)]
        mx = [round(max(p[i] for p in pts), 4) for i in range(3)]
        print(f"  Left Hand+5-Fingers: {len(l_hand_verts)} verts, bbox={mn}..{mx}")

(RESEARCH_DIR / "sendagaya_shino_inspection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

# 3. Render clean clay inspection sheet (Face Front/3/4/Profile + Left Hand close-up)
# Replace materials with smooth matte clay to inspect pure geometry/topology!
clay = bpy.data.materials.new("ClayInspect")
clay.use_nodes = True
bsdf = clay.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.76, 0.75, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55

# Hide Hair001 so we can clearly inspect the bare Face/Head/Ear topology & Body/Hand topology!
for obj in meshes:
    if "Hair" in obj.name:
        obj.hide_render = True
        obj.hide_viewport = True
    else:
        for i in range(len(obj.data.materials)):
            obj.data.materials[i] = clay

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 640
scene.render.resolution_y = 640
scene.render.film_transparent = False
if not scene.world:
    scene.world = bpy.data.worlds.new("InspectWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.95, 0.95, 0.97, 1.0)
    bg.inputs["Strength"].default_value = 0.7

# Key + Fill lights
for lname, loc, energy in [
    ("Key", (-1.5, -2.2, 2.6), 3.0),
    ("Fill", (2.0, -1.5, 1.4), 1.2),
    ("Rim", (0.5, 2.2, 2.0), 1.5),
]:
    ld = bpy.data.lights.new(lname, "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(lname, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    direction = Vector((0, 0, 1.2)) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 75
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def render_shot(filename, cam_loc, target_loc, lens=80):
    cam_data.lens = lens
    cam_obj.location = Vector(cam_loc)
    d = Vector(target_loc) - Vector(cam_loc)
    cam_obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(RESEARCH_DIR / filename)
    bpy.ops.render.render(write_still=True)

# Determine facing direction from Face mesh bbox
face_obj = next((o for o in meshes if "Face" in o.name), None)
if face_obj:
    pts = [face_obj.matrix_world @ v.co for v in face_obj.data.vertices]
    fz_mid = 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))
    fy_min = min(p.y for p in pts)
    fy_max = max(p.y for p in pts)
    print(f"\nFace Z mid={fz_mid:.3f}, Y=[{fy_min:.3f}, {fy_max:.3f}]")
    # VRM0 imported via glTF faces +Y or -Y; render both front (-Y) and (+Y) or detect!
    # Check nose tip: max |y| near x=0, z=fz_mid
    front_pts = [p for p in pts if abs(p.x) < 0.015 and abs(p.z - fz_mid) < 0.04]
    nose_y = min(p.y for p in front_pts) if abs(min(p.y for p in front_pts)) > abs(max(p.y for p in front_pts)) else max(p.y for p in front_pts)
    sign_y = -1.0 if nose_y < 0 else 1.0
    print(f"Detected front facing sign_y={sign_y} (nose_y={nose_y:.4f})")

    render_shot("cc0_face_front.png", (0.0, sign_y * 0.65, fz_mid), (0.0, 0.0, fz_mid), lens=85)
    render_shot("cc0_face_3q.png", (0.38, sign_y * 0.55, fz_mid + 0.02), (0.0, 0.0, fz_mid), lens=85)
    render_shot("cc0_face_profile.png", (0.65, 0.0, fz_mid), (0.0, 0.0, fz_mid), lens=85)
    render_shot("cc0_body_front.png", (0.0, sign_y * 2.4, 0.80), (0.0, 0.0, 0.80), lens=60)
    # Close-up of left hand if found
    if body_obj and l_hand_verts:
        h_pts = [body_obj.matrix_world @ v.co for v in l_hand_verts]
        hx = sum(p.x for p in h_pts) / len(h_pts)
        hy = sum(p.y for p in h_pts) / len(h_pts)
        hz = sum(p.z for p in h_pts) / len(h_pts)
        render_shot("cc0_hand_closeup.png", (hx, hy + sign_y * 0.35, hz + 0.12), (hx, hy, hz), lens=75)

print("INSPECTION DONE.")
