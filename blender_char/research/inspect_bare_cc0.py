"""Deep inspection of CC0 Sendagaya_Shino.vrm bare skin geometry (removing clothing & alpha cards):
- Checks whether bare body skin is watertight/complete under clothes (clavicles, chest, torso, arms, hands, legs)
- Checks Face+Skull+Ears continuity (in VRoid, back of skull & ears are in Body_00_SKIN while front mask is in Face_00_SKIN!)
- Renders clean clay front/3/4/profile of bare Head+Ears, full bare Body, and top-down Left Hand
- Exports clean separated CC0 graftable mesh kit (cc0_vroid_parts.blend) in blender_char/research/
"""
import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix

RESEARCH_DIR = Path("/Users/niuxinxin/code/live2d/blender_char/research")
GLB_LINK = RESEARCH_DIR / "Sendagaya_Shino.glb"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(GLB_LINK))

body_obj = bpy.data.objects.get("Body")
face_obj = bpy.data.objects.get("Face")

# Unparent & bake transforms so vertices are in world space, rotated 180 deg around Z to face -Y (matching our project!)
rot_180 = Matrix.Rotation(math.pi, 4, "Z")

def extract_by_mat_substr(src_obj, new_name, keep_substrs, drop_substrs=()):
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    bm.transform(rot_180 @ src_obj.matrix_world)
    mat_names = [m.name if m else "" for m in src_obj.data.materials]
    del_faces = []
    for f in bm.faces:
        mn = mat_names[f.material_index] if f.material_index < len(mat_names) else ""
        keep = any(s in mn for s in keep_substrs) and not any(s in mn for s in drop_substrs)
        if not keep:
            del_faces.append(f)
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    # Delete loose verts
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    me = bpy.data.meshes.new(new_name)
    bm.to_mesh(me)
    bm.free()
    # Smooth shading
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(new_name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj

skin_body = extract_by_mat_substr(body_obj, "CC0_Body_Skin", ("Body_00_SKIN",))
skin_face = extract_by_mat_substr(face_obj, "CC0_Face_Skin", ("Face_00_SKIN",))
face_mouth = extract_by_mat_substr(face_obj, "CC0_Face_Mouth", ("FaceMouth",))
face_eyes = extract_by_mat_substr(face_obj, "CC0_Face_Eyes", ("EyeWhite", "EyeIris"))

# Also check if Body_Skin has holes on torso/legs by checking boundary edges in z in [0.1, 1.35]
for obj in (skin_body, skin_face, face_mouth, face_eyes):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bnd_edges = [e for e in bm.edges if e.is_boundary]
    zs = [v.co.z for v in bm.verts]
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    # Check torso z=[0.8, 1.3] boundary edges vs arm/neck/foot boundaries
    torso_bnd = [e for e in bnd_edges if abs(e.verts[0].co.x) < 0.16 and 0.65 < e.verts[0].co.z < 1.32]
    print(
        f"{obj.name}: verts={len(bm.verts)}, polys={len(bm.faces)}, "
        f"X=[{min(xs):.4f},{max(xs):.4f}], Y=[{min(ys):.4f},{max(ys):.4f}], Z=[{min(zs):.4f},{max(zs):.4f}], "
        f"boundary_edges={len(bnd_edges)}, torso_bnd={len(torso_bnd)}"
    )
    bm.free()

# Check ears location on skin_body vs skin_face
for obj in (skin_body, skin_face):
    ear_vs = [v for v in obj.data.vertices if abs(v.co.x) > 0.088 and v.co.z > 1.38]
    print(f"  {obj.name} vertices with |x|>0.088 & z>1.38 (ears/head sides): {len(ear_vs)}")

# Extract standalone CC0_Hand_L and CC0_Hand_R (from wrist x > 0.49 in T-pose) for close inspection & optional grafting!
for side_name, sign in (("L", 1.0), ("R", -1.0)):
    bm = bmesh.new()
    bm.from_mesh(skin_body.data)
    del_f = [f for f in bm.faces if not any((v.co.x * sign) > 0.48 and v.co.z > 1.15 for v in f.verts)]
    bmesh.ops.delete(bm, geom=del_f, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    me = bpy.data.meshes.new(f"CC0_Hand_{side_name}")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    ho = bpy.data.objects.new(f"CC0_Hand_{side_name}", me)
    bpy.context.scene.collection.objects.link(ho)
    pts = [v.co for v in me.vertices]
    print(
        f"CC0_Hand_{side_name}: verts={len(pts)}, polys={len(me.polygons)}, "
        f"X=[{min(p.x for p in pts):.4f},{max(p.x for p in pts):.4f}], "
        f"Y=[{min(p.y for p in pts):.4f},{max(p.y for p in pts):.4f}], "
        f"Z=[{min(p.z for p in pts):.4f},{max(p.z for p in pts):.4f}]"
    )

# Hide original imported objects
for o in list(bpy.data.objects):
    if not o.name.startswith("CC0_"):
        o.hide_render = True
        o.hide_viewport = True

# Assign smooth warm clay material to CC0_* objects for bare inspection
clay = bpy.data.materials.new("BareClay")
bsdf = clay.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.86, 0.80, 0.78, 1.0)
bsdf.inputs["Roughness"].default_value = 0.52

for o in (skin_body, skin_face, face_mouth, face_eyes):
    o.data.materials.clear()
    o.data.materials.append(clay)

# Save clean CC0 anatomy kit .blend (ONLY the clean CC0 bare skin/face/hand meshes!)
for o in list(bpy.data.objects):
    if not o.name.startswith("CC0_"):
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=str(RESEARCH_DIR / "cc0_vroid_anatomy_kit.blend"))

# Hide standalone hands during full-body render so no double-mesh overlap
bpy.data.objects["CC0_Hand_L"].hide_render = True
bpy.data.objects["CC0_Hand_R"].hide_render = True

# Setup clean studio render
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 640
scene.render.resolution_y = 640
if not scene.world:
    scene.world = bpy.data.worlds.new("W")
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.94, 0.94, 0.97, 1.0)
    bg.inputs["Strength"].default_value = 0.75

for lname, loc, energy in [
    ("Key", (-1.8, -2.5, 2.8), 3.2),
    ("Fill", (2.2, -1.6, 1.6), 1.3),
    ("Rim", (0.4, 2.5, 2.2), 1.6),
]:
    ld = bpy.data.lights.new(lname, "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(lname, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

cam_data = bpy.data.cameras.new("Cam")
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def shot(fname, cam_loc, target_loc, lens=80):
    cam_data.lens = lens
    cam_obj.location = Vector(cam_loc)
    cam_obj.rotation_euler = (Vector(target_loc) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(RESEARCH_DIR / fname)
    bpy.ops.render.render(write_still=True)

shot("bare_head_front.png", (0.0, -0.62, 1.49), (0.0, 0.0, 1.49), lens=85)
shot("bare_head_3q.png", (0.38, -0.52, 1.50), (0.0, 0.0, 1.49), lens=85)
shot("bare_head_profile.png", (0.62, 0.0, 1.49), (0.0, 0.0, 1.49), lens=85)
shot("bare_body_front.png", (0.0, -2.35, 0.84), (0.0, 0.0, 0.84), lens=55)

# Top-down / 3/4 view of Left Hand
hl = bpy.data.objects["CC0_Hand_L"]
hl.hide_render = False
skin_body.hide_render = True
skin_face.hide_render = True
face_mouth.hide_render = True
face_eyes.hide_render = True
pts = [v.co for v in hl.data.vertices]
hc = Vector((sum(p.x for p in pts)/len(pts), sum(p.y for p in pts)/len(pts), sum(p.z for p in pts)/len(pts)))
shot("bare_hand_top.png", (hc.x, hc.y - 0.14, hc.z + 0.34), hc, lens=75)
print("BARE INSPECTION COMPLETE.")
