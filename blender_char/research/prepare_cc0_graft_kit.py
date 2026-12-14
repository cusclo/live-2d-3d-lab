"""Build a clean, verified CC0 anatomical graft kit calibrated to Starry Gothic Lavender's exact coordinates:
- Facing: -Y front, +Z up, X symmetric (+X = character Left, -X = character Right)
- Target head bounds: chin z=1.324, crown z=1.576, cheek half-width ~0.085m
- Target body height: feet z=0.000, waist z=1.010, shoulder z=1.225, neck base z=1.258
- Clean quad conversion (tris_to_quads), welded head+skull seam, and project-standard UVs!
Source asset: Sendagaya_Shino.vrm (VRoid Studio Beta official sample, verified embedded licenseName="CC0").
"""
import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix

RESEARCH_DIR = Path("/Users/niuxinxin/code/live2d/blender_char/research")
SRC_KIT = RESEARCH_DIR / "cc0_vroid_anatomy_kit.blend"
OUT_KIT = RESEARCH_DIR / "cc0_starry_graft_kit.blend"

bpy.ops.wm.open_mainfile(filepath=str(SRC_KIT))

src_body = bpy.data.objects["CC0_Body_Skin"]
src_face = bpy.data.objects["CC0_Face_Skin"]
src_mouth = bpy.data.objects["CC0_Face_Mouth"]
src_eyes = bpy.data.objects["CC0_Face_Eyes"]

# Measure source head/body landmarks (already facing -Y from inspect_bare_cc0.py)
f_pts = [v.co for v in src_face.data.vertices]
b_pts = [v.co for v in src_body.data.vertices]

src_chin_z = min(p.z for p in f_pts)          # ~1.3832
src_crown_z = max(p.z for p in b_pts)         # ~1.6249
src_head_h = src_crown_z - src_chin_z         # ~0.2417
# Measure cheek width at eye/cheek level (excluding ears: y < -0.01)
cheek_xs = [abs(p.x) for p in f_pts if p.y < -0.015 and src_chin_z + 0.05 < p.z < src_chin_z + 0.14]
src_cheek_rx = max(cheek_xs) if cheek_xs else 0.084
# Measure body foot min Z
src_foot_z = min(p.z for p in b_pts)          # ~0.0161

print(f"Source metrics: foot_z={src_foot_z:.4f}, chin_z={src_chin_z:.4f}, crown_z={src_crown_z:.4f}, head_h={src_head_h:.4f}, cheek_rx={src_cheek_rx:.4f}")

# Calibration transform for Head to match our blueprint:
# Target chin_z = 1.324, target crown_z = 1.576 -> target_h = 0.252, target cheek_rx = 0.086
sx_head = 0.086 / src_cheek_rx
sz_head = (1.576 - 1.324) / src_head_h
sy_head = 0.5 * (sx_head + sz_head)
print(f"Head calibration scale: sx={sx_head:.4f}, sy={sy_head:.4f}, sz={sz_head:.4f}")

def map_head_pt(p):
    # Pivot around (0, 0, src_chin_z) -> (0, 0, 1.324)
    return Vector((
        p.x * sx_head,
        p.y * sy_head,
        1.324 + (p.z - src_chin_z) * sz_head,
    ))

# 1. Build CC0_Head_Welded (Face_Skin + skull/ears + full continuous neck from Body_Skin down to z=1.315 source -> ~1.253 cal!)
bm_head = bmesh.new()
bm_head.from_mesh(src_face.data)
# Keep skull + ears + clean neck down to clavicle transition (z >= 1.315 in source space, |x| < 0.12 for neck)
bm_b = bmesh.new()
bm_b.from_mesh(src_body.data)
del_non_head = [
    f for f in bm_b.faces
    if f.calc_center_median().z < 1.320 or (f.calc_center_median().z < 1.375 and abs(f.calc_center_median().x) > 0.065)
]
bmesh.ops.delete(bm_b, geom=del_non_head, context="FACES")
loose = [v for v in bm_b.verts if not v.link_faces]
if loose:
    bmesh.ops.delete(bm_b, geom=loose, context="VERTS")

# Merge skull into bm_head
tmp_skull_me = bpy.data.meshes.new("_tmp_skull")
bm_b.to_mesh(tmp_skull_me)
bm_b.free()
bm_head.from_mesh(tmp_skull_me)
bpy.data.meshes.remove(tmp_skull_me)

# Weld seam between Face_Skin and Body_Skin skull
bmesh.ops.remove_doubles(bm_head, verts=bm_head.verts, dist=0.0012)
# Convert triangles to clean quads where possible!
bmesh.ops.join_triangles(
    bm_head,
    faces=bm_head.faces,
    angle_face_threshold=math.radians(40),
    angle_shape_threshold=math.radians(40),
)
# Apply head calibration transform
for v in bm_head.verts:
    v.co = map_head_pt(v.co)
bmesh.ops.recalc_face_normals(bm_head, faces=bm_head.faces)

# Assign exact Starry project cylindrical UVMap: seam at back (theta=+-pi), u=0.5 front (-Y), v=(z-1.320)/0.260
uv_layer = bm_head.loops.layers.uv.verify()
for f in bm_head.faces:
    # Compute angle for each loop; unwrap seam cleanly on back (+Y)
    thetas = []
    for lp in f.loops:
        co = lp.vert.co
        # theta=0 at -Y (front center), +pi/2 at +X, -pi/2 at -X, +-pi at +Y (back seam)
        th = math.atan2(co.x, -co.y)
        thetas.append(th)
    # Fix seam straddling at +-pi
    if max(thetas) - min(thetas) > math.pi:
        thetas = [t + 2.0 * math.pi if t < 0 else t for t in thetas]
    for lp, th in zip(f.loops, thetas):
        u = 0.5 + th / (2.0 * math.pi)
        v_coord = max(0.0, min(1.0, (lp.vert.co.z - 1.320) / 0.260))
        lp[uv_layer].uv = (u, v_coord)

n_quads = sum(1 for f in bm_head.faces if len(f.verts) == 4)
n_tris = sum(1 for f in bm_head.faces if len(f.verts) == 3)
print(f"CC0_Head_Welded: verts={len(bm_head.verts)}, faces={len(bm_head.faces)} (quads={n_quads}, tris={n_tris})")

# Also report calibrated eye socket center, nose tip, mouth center for @head-artist!
eye_pts = [map_head_pt(v.co) for v in src_eyes.data.vertices if v.co.x > 0]
mouth_pts = [map_head_pt(v.co) for v in src_mouth.data.vertices]
head_pts_cal = [v.co for v in bm_head.verts]
nose_tip = min([p for p in head_pts_cal if abs(p.x) < 0.008 and 1.35 < p.z < 1.43], key=lambda p: p.y)
print(
    f"Calibrated CC0 Head Landmarks:\n"
    f"  Head Z=[{min(p.z for p in head_pts_cal):.4f}, {max(p.z for p in head_pts_cal):.4f}], "
    f"Y=[{min(p.y for p in head_pts_cal):.4f}, {max(p.y for p in head_pts_cal):.4f}]\n"
    f"  Eye_L center≈({sum(p.x for p in eye_pts)/len(eye_pts):.4f}, {sum(p.y for p in eye_pts)/len(eye_pts):.4f}, {sum(p.z for p in eye_pts)/len(eye_pts):.4f})\n"
    f"  Nose tip≈({nose_tip.x:.4f}, {nose_tip.y:.4f}, {nose_tip.z:.4f})\n"
    f"  Mouth center≈({sum(p.x for p in mouth_pts)/len(mouth_pts):.4f}, {sum(p.y for p in mouth_pts)/len(mouth_pts):.4f}, {sum(p.z for p in mouth_pts)/len(mouth_pts):.4f})"
)

def make_obj(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o

head_welded = make_obj("CC0_Head_Welded", bm_head)

# 2. Extract standalone calibrated CC0_Ear_L & CC0_Ear_R (centered cleanly on ear geometry!)
for sname, sign in (("L", 1.0), ("R", -1.0)):
    bm_e = bmesh.new()
    bm_e.from_mesh(head_welded.data)
    # Ear verts protrude beyond |x| > 0.080 and lie in z=[1.370, 1.455], y in [-0.015, 0.055]
    del_f = [
        f for f in bm_e.faces
        if not any((v.co.x * sign) > 0.081 and 1.365 < v.co.z < 1.460 and -0.015 < v.co.y < 0.060 for v in f.verts)
    ]
    bmesh.ops.delete(bm_e, geom=del_f, context="FACES")
    loose = [v for v in bm_e.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm_e, geom=loose, context="VERTS")
    ear_obj = make_obj(f"CC0_Ear_{sname}", bm_e)
    print(f"CC0_Ear_{sname}: verts={len(ear_obj.data.vertices)}, faces={len(ear_obj.data.polygons)}")

# 3. Calibrated CC0_Mouth_Interior & CC0_Eye_Socket_Ref
bm_m = bmesh.new()
bm_m.from_mesh(src_mouth.data)
for v in bm_m.verts:
    v.co = map_head_pt(v.co)
bmesh.ops.join_triangles(bm_m, faces=bm_m.faces, angle_face_threshold=math.radians(40), angle_shape_threshold=math.radians(40))
mouth_obj = make_obj("CC0_Mouth_Interior", bm_m)

# 4. Calibrated CC0_Hand_L & CC0_Hand_R normalized to local wrist origin (0,0,0), pointing along +X (L) / -X (R)
# Scaled to match Starry anime hand length (~0.135m wrist-to-middle-tip vs VRoid's ~0.185m -> 0.74x!)
for sname, sign in (("L", 1.0), ("R", -1.0)):
    src_h = bpy.data.objects[f"CC0_Hand_{sname}"]
    bm_h = bmesh.new()
    bm_h.from_mesh(src_h.data)
    bmesh.ops.join_triangles(bm_h, faces=bm_h.faces, angle_face_threshold=math.radians(40), angle_shape_threshold=math.radians(40))
    # Find wrist boundary loop centroid (min |x| verts)
    wrist_vs = sorted(bm_h.verts, key=lambda v: v.co.x * sign)[:24]
    w_origin = sum((v.co for v in wrist_vs), Vector((0, 0, 0))) / len(wrist_vs)
    raw_len = max(v.co.x * sign for v in bm_h.verts) - (w_origin.x * sign)
    hand_scale = 0.132 / max(1e-4, raw_len)  # delicate anime hand ~13.2cm matching ref_ruler_body!
    for v in bm_h.verts:
        rel = (v.co - w_origin) * hand_scale
        # Add subtle graceful anime finger relaxation curl along distance past palm (|x| > 0.052)
        dist_f = max(0.0, rel.x * sign - 0.052)
        curl_z = -0.35 * (dist_f ** 1.35) * 3.0  # soft gentle downward fingertip curve
        v.co = Vector((rel.x, rel.y, rel.z + curl_z))
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    ho = make_obj(f"CC0_Hand_Cal_{sname}", bm_h)
    pts = [v.co for v in ho.data.vertices]
    print(
        f"CC0_Hand_Cal_{sname}: verts={len(pts)}, faces={len(ho.data.polygons)}, scale={hand_scale:.3f}, "
        f"X=[{min(p.x for p in pts):.4f},{max(p.x for p in pts):.4f}], "
        f"Y=[{min(p.y for p in pts):.4f},{max(p.y for p in pts):.4f}], "
        f"Z=[{min(p.z for p in pts):.4f},{max(p.z for p in pts):.4f}]"
    )

# 5. Calibrated Full CC0 Body Skin (z=0.000..1.576) for anatomical reference / optional torso/leg grafting
bm_body_cal = bmesh.new()
bm_body_cal.from_mesh(src_body.data)
bmesh.ops.join_triangles(bm_body_cal, faces=bm_body_cal.faces, angle_face_threshold=math.radians(40), angle_shape_threshold=math.radians(40))
body_scale = 1.576 / (src_crown_z - src_foot_z)
for v in bm_body_cal.verts:
    v.co = Vector((v.co.x * body_scale, v.co.y * body_scale, (v.co.z - src_foot_z) * body_scale))
bmesh.ops.recalc_face_normals(bm_body_cal, faces=bm_body_cal.faces)
body_cal = make_obj("CC0_Body_Calibrated", bm_body_cal)

# Remove raw source objects, keep ONLY clean calibrated kit objects
keep_names = {
    "CC0_Head_Welded", "CC0_Ear_L", "CC0_Ear_R", "CC0_Mouth_Interior",
    "CC0_Hand_Cal_L", "CC0_Hand_Cal_R", "CC0_Body_Calibrated",
}
for o in list(bpy.data.objects):
    if o.name not in keep_names:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT_KIT))
print(f"Saved calibrated CC0 graft kit to {OUT_KIT} ({OUT_KIT.stat().st_size / 1024:.1f} KB)")

# Quick visual verification of CC0_Head_Welded with Subsurf level 1!
clay = bpy.data.materials.new("PreviewClay")
bsdf = clay.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.92, 0.85, 0.83, 1.0)
bsdf.inputs["Roughness"].default_value = 0.48
head_welded.data.materials.append(clay)
sub = head_welded.modifiers.new("Subsurf", "SUBSURF")
sub.levels = 1
sub.render_levels = 1

for o in bpy.data.objects:
    o.hide_render = (o.name != "CC0_Head_Welded")

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.world = bpy.data.worlds.new("W")
bg = scene.world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.94, 0.94, 0.97, 1.0)
bg.inputs["Strength"].default_value = 0.8
for lname, loc, energy in [("Key", (-1.5, -2.5, 2.5), 3.0), ("Fill", (2.0, -1.5, 1.5), 1.3)]:
    ld = bpy.data.lights.new(lname, "SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(lname, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.44)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 85
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.location = Vector((0.34, -0.52, 1.46))
cam_obj.rotation_euler = (Vector((0.0, 0.0, 1.445)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = str(RESEARCH_DIR / "cc0_head_welded_subsurf_3q.png")
bpy.ops.render.render(write_still=True)

# Also verify CC0_Hand_Cal_L with Subsurf 1
hl = bpy.data.objects["CC0_Hand_Cal_L"]
hl.data.materials.append(clay)
hl.modifiers.new("Subsurf", "SUBSURF").render_levels = 1
head_welded.hide_render = True
hl.hide_render = False
cam_obj.location = Vector((0.06, -0.22, 0.16))
cam_obj.rotation_euler = (Vector((0.06, -0.015, -0.005)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = str(RESEARCH_DIR / "cc0_hand_cal_preview.png")
bpy.ops.render.render(write_still=True)
print("PREVIEW RENDER COMPLETE.")
