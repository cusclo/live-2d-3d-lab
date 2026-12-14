"""Stage 4+5: Build 34-bone Blender Armature (with articulated finger curls), smooth analytical
vertex weights (anti-collapse puff sleeves, waist ribbon follow, crisp grounded boots), dynamic
3D facial Shape Keys (Blink_L, Blink_R, Happy, Mouth_Open, SoftSmile), render horizon-free posed
studio showcases + 8-angle 360 turntable + composed galleries, save rigged .blend, and export
clean self-contained rigged GLB with all 2K painterly textures for Three.js WebGL2 Studio!"""
import math
import sys
from pathlib import Path

BASE = Path("/Users/niuxinxin/code/live2d/blender_char")
sys.path.insert(0, str(BASE))

import bpy
import bmesh
from mathutils import Vector, Euler, Matrix

import materials_render
from materials_render import (
    clear_scene,
    create_character_materials,
    setup_studio_lighting_and_render,
    get_or_create_camera,
    point_camera,
    srgb_to_linear,
    TEX_DIR,
)
from mesh_head_hair import build_stage1_head_and_hair
from mesh_body_outfit import build_stage2_body_and_outfit
from bmesh_utils import ensure_collection, create_mesh_object


def _smoothstep(e0, e1, x):
    denom = e1 - e0
    if abs(denom) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / denom))
    return t * t * (3.0 - 2.0 * t)


def _obj_world_bbox(obj):
    verts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not verts:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    xs = [p.x for p in verts]
    ys = [p.y for p in verts]
    zs = [p.z for p in verts]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


LOW_SUBSURF_PREFIXES = (
    "Hand_Palm_", "CorsetEyelet_", "BootEyelet_", "Hairpin_", "SleeveStar_",
    "BootLace_", "CorsetLace_", "Choker_Clasp", "Choker_Gem",
    "Tentacle_Sucker", "Tentacle_Upper_Sucker", "Tentacle_Lower_Sucker",
    "WaistChain", "WaistTassel", "Skirt_GoldChain", "Skirt_FrontStarCharm",
    "WaistRibbon_GoldTassel", "Outfit_ChestBrooch", "Outfit_CorsetBoning",
    "Outfit_CorsetGoldTrim", "Mouth_Interior",
)


def apply_modeling_modifiers(exclude_names=("FaceNormalProxy",)):
    """Bake Subsurf (smart per-part levels: level 2 on Head_Mesh for silky jawline contour,
    level 0 on fine micro-hardware, level 1 on clothing/hair/limbs -> crisp 80K-160K tris for 60 FPS WebGL2!)
    and Solidify + DataTransfer custom face normals cleanly in stack order before rigging."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.name in exclude_names:
            continue
        if len(obj.modifiers) == 0:
            continue
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for mod in list(obj.modifiers):
            if mod.type == "SUBSURF":
                if obj.name == "Head_Mesh":
                    # Preserve silky jawline/cheek curvature on face (clamped to <= 2)
                    lvl = min(max(mod.levels, 1), 2)
                    mod.levels = lvl
                    mod.render_levels = lvl
                elif any(obj.name.startswith(p) for p in LOW_SUBSURF_PREFIXES):
                    mod.levels = 0
                    mod.render_levels = 0
                else:
                    mod.levels = min(mod.levels, 1)
                    mod.render_levels = min(mod.render_levels, 1)
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception as exc:
                print(f"Modifier apply skip {obj.name}.{mod.name}: {exc}")
        obj.select_set(False)


def add_facial_shape_keys():
    """Add dynamically calibrated 3D Blender Shape Keys (Blink_L, Blink_R, Happy, Mouth_Open, SoftSmile)
    supporting Eyes, Corneas, Upper/Lower Lashes, Eyelid Creases, Eyebrows, Mouth, and Mouth Interior."""
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        eye = bpy.data.objects.get(f"Eye_{sname}")
        cornea = bpy.data.objects.get(f"Eye_Cornea_{sname}")
        lash_u = bpy.data.objects.get(f"Eyelash_Upper_{sname}")
        lash_l = bpy.data.objects.get(f"Eyelash_Lower_{sname}")
        crease = bpy.data.objects.get(f"Eyelid_Crease_{sname}")
        brow = bpy.data.objects.get(f"Eyebrow_{sname}")

        # Measure dynamic eye/lash bounding box so shape keys remain 100% calibrated after head sculpt updates!
        if eye and len(eye.data.vertices) > 0:
            bmin, bmax = _obj_world_bbox(eye)
            xc = 0.5 * (bmin.x + bmax.x)
            half_w = max(0.014, 0.5 * (bmax.x - bmin.x))
            z_bot = bmin.z + 0.0025
            z_mid = 0.5 * (bmin.z + bmax.z)
            z_top = bmax.z
        else:
            xc = side * 0.0435
            half_w = 0.021
            z_bot = 1.406
            z_mid = 1.419
            z_top = 1.434

        # Eye iris + optional glossy 3D cornea shell tuck cleanly behind closed/happy lids
        for eye_part, tuck_extra in ((eye, 0.0), (cornea, 0.003)):
            if not eye_part:
                continue
            eye_part.shape_key_add(name="Basis", from_mix=False)
            sk_b = eye_part.shape_key_add(name=f"Blink_{sname}", from_mix=False)
            sk_h = eye_part.shape_key_add(name="Happy", from_mix=False)
            for i, v in enumerate(eye_part.data.vertices):
                co = v.co
                sk_b.data[i].co = Vector((co.x, co.y + 0.0110 + tuck_extra, z_bot + (co.z - z_bot) * 0.05))
                sk_h.data[i].co = Vector((co.x, co.y + 0.0125 + tuck_extra, z_mid + (co.z - z_mid) * 0.05))

        if lash_u and len(lash_u.data.vertices) > 0:
            lmin, lmax = _obj_world_bbox(lash_u)
            l_xc = 0.5 * (lmin.x + lmax.x)
            l_hw = max(0.016, 0.5 * (lmax.x - lmin.x))
            l_ref_z = 0.5 * (lmin.z + lmax.z)
            lash_u.shape_key_add(name="Basis", from_mix=False)
            sk_b = lash_u.shape_key_add(name=f"Blink_{sname}", from_mix=False)
            sk_h = lash_u.shape_key_add(name="Happy", from_mix=False)
            for i, v in enumerate(lash_u.data.vertices):
                co = v.co
                # u_out > 0 toward outer eye corner, u_out < 0 toward inner nose bridge
                u = max(-1.15, min(1.15, (co.x - l_xc) / l_hw))
                u_out = side * u
                # Cute graceful curved smiling wink lash (gentle downward almond dip + dainty upturned outer wing!)
                wing_flick = 0.0038 * max(0.0, u_out - 0.35) ** 1.4
                z_closed = (z_bot + 0.0055) - 0.0030 * max(0.0, 1.0 - u * u) + wing_flick
                sk_b.data[i].co = Vector((co.x, co.y - 0.0008, z_closed + (co.z - l_ref_z) * 0.26))
                # Joyful `^ ^` upward-arched smiling lash (crisp bold arch readable even at full-body distance!)
                z_happy = (z_mid - 0.0042) + 0.0124 * max(0.0, 1.0 - (u * 0.90) ** 2)
                thick_h = (co.z - l_ref_z) * 0.46
                sk_h.data[i].co = Vector((co.x, co.y - 0.0022, z_happy + thick_h))

        if lash_l:
            lash_l.shape_key_add(name="Basis", from_mix=False)
            sk_b = lash_l.shape_key_add(name=f"Blink_{sname}", from_mix=False)
            sk_h = lash_l.shape_key_add(name="Happy", from_mix=False)
            for i, v in enumerate(lash_l.data.vertices):
                co = v.co
                sk_b.data[i].co = Vector((co.x, co.y + 0.0180, co.z + 0.002))
                sk_h.data[i].co = Vector((co.x, co.y + 0.0200, co.z + 0.006))

        if crease:
            crease.shape_key_add(name="Basis", from_mix=False)
            sk_b = crease.shape_key_add(name=f"Blink_{sname}", from_mix=False)
            sk_h = crease.shape_key_add(name="Happy", from_mix=False)
            for i, v in enumerate(crease.data.vertices):
                co = v.co
                sk_b.data[i].co = Vector((co.x, co.y + 0.0020, co.z - 0.0105))
                sk_h.data[i].co = Vector((co.x, co.y + 0.0160, co.z + 0.0030))

        if brow:
            brow.shape_key_add(name="Basis", from_mix=False)
            sk_h = brow.shape_key_add(name="Happy", from_mix=False)
            sk_s = brow.shape_key_add(name="SoftSmile", from_mix=False)
            for i, v in enumerate(brow.data.vertices):
                co = v.co
                sk_h.data[i].co = Vector((co.x, co.y, co.z + 0.0028))
                sk_s.data[i].co = Vector((co.x, co.y, co.z + 0.0010))

    # Head_Mesh subtle expressive Shape Keys:
    # - Mouth_Open: smoothly indent small center mouth pocket inward (+Y) so lower lip NEVER slices through Mouth_Interior!
    # - Happy: gentle anime smiling cheek-lift raising lower eyelid rim (+2.2mm Z) to soften lower-socket ring!
    head = bpy.data.objects.get("Head_Mesh")
    mouth = bpy.data.objects.get("Mouth_Smile")
    if mouth and len(mouth.data.vertices) > 0:
        mmin, mmax = _obj_world_bbox(mouth)
        m_hw = max(0.012, 0.5 * (mmax.x - mmin.x))
        m_zmid = 0.5 * (mmin.z + mmax.z)
        m_yfront = mmin.y
    else:
        m_hw, m_zmid, m_yfront = 0.0145, 1.3559, -0.0935

    if head and len(head.data.vertices) > 0:
        head.shape_key_add(name="Basis", from_mix=False)
        h_open = head.shape_key_add(name="Mouth_Open", from_mix=False)
        h_happy = head.shape_key_add(name="Happy", from_mix=False)
        for i, v in enumerate(head.data.vertices):
            co = v.co
            # 1. Mouth_Open pocket indent (tight smooth oval strictly inside lip opening!)
            if co.y < -0.075 and abs(co.x) < 0.018 and abs(co.z - (m_zmid - 0.0028)) < 0.011:
                dx = co.x / 0.0132
                dz = (co.z - (m_zmid - 0.0028)) / 0.0072
                r2 = dx * dx + dz * dz
                if r2 < 1.0:
                    w = (1.0 - r2) ** 1.45
                    # Push center mouth skin cleanly back (+Y) & ease lower lip gently down
                    dz_lip = -0.0026 * w if co.z < m_zmid else 0.0005 * w
                    h_open.data[i].co = Vector((co.x, co.y + 0.0092 * w, co.z + dz_lip))
                else:
                    h_open.data[i].co = co.copy()
            else:
                h_open.data[i].co = co.copy()

            # 2. Happy smiling cheek-puff gently lifting lower eyelid rim under both eyes!
            if co.y < -0.055 and 1.390 < co.z < 1.422 and 0.018 < abs(co.x) < 0.072:
                ex = (abs(co.x) - 0.044) / 0.025
                ez = (co.z - 1.404) / 0.014
                er2 = ex * ex + ez * ez
                if er2 < 1.0:
                    ew = (1.0 - er2) ** 1.5
                    h_happy.data[i].co = Vector((co.x, co.y - 0.0010 * ew, co.z + 0.0026 * ew))
                else:
                    h_happy.data[i].co = co.copy()
            else:
                h_happy.data[i].co = co.copy()

    # Mouth Smile + Mouth_Interior (clean solid rose-pink anime open mouth, zero skin bleed-through!)
    if mouth and len(mouth.data.vertices) > 0:
        mouth.shape_key_add(name="Basis", from_mix=False)
        sk_h = mouth.shape_key_add(name="Happy", from_mix=False)
        sk_o = mouth.shape_key_add(name="Mouth_Open", from_mix=False)
        sk_s = mouth.shape_key_add(name="SoftSmile", from_mix=False)
        for i, v in enumerate(mouth.data.vertices):
            co = v.co
            u = max(-1.2, min(1.2, co.x / m_hw))
            sk_h.data[i].co = Vector((co.x * 1.24, co.y - 0.0004, co.z + 0.0025 * (u * u) - 0.0012 * max(0.0, 1.0 - u * u)))
            sk_s.data[i].co = Vector((co.x * 1.12, co.y, co.z + 0.0015 * (u * u)))
            # Clean oval anime open-mouth rim hugging the indented lip pocket
            dz = -0.0068 * max(0.0, 1.0 - u * u) if co.z < m_zmid else 0.0014 * max(0.0, 1.0 - u * u)
            sk_o.data[i].co = Vector((co.x * 0.86, co.y - 0.0008, co.z + dz))

    mouth_in = bpy.data.objects.get("Mouth_Interior")
    if mouth_in and len(mouth_in.data.vertices) > 0:
        # Tuck Basis cleanly behind closed Head_Mesh lips; on Mouth_Open seat solid rose-pink patch
        # neatly INSIDE the open-oval Mouth_Smile rim (in front of indented Head_Mesh pocket!).
        for v in mouth_in.data.vertices:
            if v.co.y < -0.086:
                v.co.y = -0.086 + (v.co.y + 0.086) * 0.25
        mouth_in.shape_key_add(name="Basis", from_mix=False)
        sk_o = mouth_in.shape_key_add(name="Mouth_Open", from_mix=False)
        for i, v in enumerate(mouth_in.data.vertices):
            co = v.co
            # Map front cavity smoothly into cute rose-pink oval strictly bounded inside open Mouth_Smile!
            u_x = max(-1.0, min(1.0, co.x / 0.018))
            arch_top = (m_zmid + 0.0010) - 0.0012 * (u_x * u_x)
            arch_bot = (m_zmid - 0.0062) + 0.0056 * (u_x * u_x)
            # Compress x into [-0.0112, +0.0112] and clamp z strictly between arch_bot and arch_top
            nx = co.x * 0.52
            nz = max(arch_bot, min(arch_top, m_zmid - 0.0025 + (co.z - 1.361) * 0.30))
            if co.y < -0.076:
                # Front facing surface sits cleanly right behind Mouth_Smile rim (y ≈ -0.0922)
                ny = m_yfront + 0.0018 + 0.0022 * (u_x * u_x)
            else:
                ny = co.y
            sk_o.data[i].co = Vector((nx, ny, nz))


def _estimate_hand_finger_anchors():
    """Dynamically measure finger/thumb knuckle positions from either separate Finger_* meshes
    OR a single welded CC0 hand mesh (Hand_Palm_L/R / Hand_L/R) so finger curl bones align cleanly!"""
    anchors = {}
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        p_wr = Vector((side * 0.296, -0.004, 0.868))
        # Natural A-pose hand axis (continues forearm direction downward-outward)
        h_axis = Vector((side * 0.48, -0.04, -0.876)).normalized()
        f_pts = []
        t_pts = []
        hand_pts = []
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if _detect_side_lr(obj.name, obj) != sname:
                continue
            if obj.name.startswith("Finger_Thumb") or ("Thumb" in obj.name and obj.name.startswith("Finger_")):
                t_pts.extend([obj.matrix_world @ v.co for v in obj.data.vertices])
            elif obj.name.startswith("Finger_"):
                f_pts.extend([obj.matrix_world @ v.co for v in obj.data.vertices])
            elif obj.name.startswith("Hand_"):
                hand_pts.extend([obj.matrix_world @ v.co for v in obj.data.vertices])

        if f_pts:
            f_sorted = sorted(f_pts, key=lambda p: (p - p_wr).dot(h_axis))
            k_n = max(1, len(f_sorted) // 6)
            f_head = sum(f_sorted[:k_n], Vector()) / k_n
            f_tail = sum(f_sorted[-k_n:], Vector()) / k_n
            if (f_tail - f_head).length < 0.02:
                f_tail = f_head + h_axis * 0.055
        elif hand_pts:
            # Welded hand mesh (e.g., CC0_Hand_Cal_L/R): measure hand axis from wrist to distal fingertips!
            dists = [(p - p_wr).dot(h_axis) for p in hand_pts]
            max_d = max(dists)
            # Re-estimate true hand direction from distal 15% of vertices
            far_pts = [p for p, d in zip(hand_pts, dists) if d > max_d * 0.78]
            tip_avg = sum(far_pts, Vector()) / max(1, len(far_pts))
            true_ax = (tip_avg - p_wr)
            hand_len = max(0.08, true_ax.length)
            true_dir = true_ax.normalized()
            f_head = p_wr + true_dir * (hand_len * 0.54)
            f_tail = p_wr + true_dir * (hand_len * 0.96)
        else:
            f_head = Vector((side * 0.330, -0.006, 0.812))
            f_tail = Vector((side * 0.358, -0.009, 0.762))

        if t_pts:
            t_sorted = sorted(t_pts, key=lambda p: (p - p_wr).dot(h_axis))
            k_n = max(1, len(t_sorted) // 4)
            t_head = sum(t_sorted[:k_n], Vector()) / k_n
            t_tail = sum(t_sorted[-k_n:], Vector()) / k_n
            if (t_tail - t_head).length < 0.015:
                t_tail = t_head + Vector((-side * 0.016, -0.018, -0.028))
        else:
            t_head = p_wr + Vector((side * 0.010, -0.014, -0.028))
            t_tail = p_wr + Vector((-side * 0.006, -0.036, -0.058))

        anchors[sname] = (f_head, f_tail, t_head, t_tail, bool(f_pts))
    return anchors


def build_armature():
    """Build 34-bone anime character Armature (30 core + 4 articulated finger/thumb curl bones)."""
    col_rig = ensure_collection("00_Armature")
    arm_data = bpy.data.armatures.new("Starry_Armature_Data")
    arm_obj = bpy.data.objects.new("Starry_Armature", arm_data)
    col_rig.objects.link(arm_obj)
    arm_obj.show_in_front = True

    finger_anchors = _estimate_hand_finger_anchors()

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent_name=None, connect=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent_name:
            b.parent = eb[parent_name]
            b.use_connect = connect
        return b

    # Core spine & head
    add_bone("Root", (0, 0, 0.0), (0, 0, 0.15))
    add_bone("Hips", (0, 0, 0.88), (0, 0, 0.96), "Root")
    add_bone("Spine", (0, 0, 0.96), (0, 0, 1.07), "Hips", connect=True)
    add_bone("Chest", (0, 0, 1.07), (0, 0, 1.24), "Spine", connect=True)
    add_bone("Neck", (0, 0.008, 1.24), (0, 0.012, 1.33), "Chest", connect=False)
    add_bone("Head", (0, 0.008, 1.33), (0, 0.005, 1.58), "Neck", connect=True)

    # Secondary Hair Chains
    add_bone("Hair_Back_1", (0, 0.11, 1.42), (0, 0.14, 1.22), "Head")
    add_bone("Hair_Back_2", (0, 0.14, 1.22), (0, 0.16, 1.02), "Hair_Back_1", connect=True)
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        add_bone(f"Hair_TwinTail_{sname}1", (side * 0.102, 0.056, 1.514), (side * 0.165, 0.120, 1.280), "Head")
        add_bone(f"Hair_TwinTail_{sname}2", (side * 0.165, 0.120, 1.280), (side * 0.235, 0.185, 1.030), f"Hair_TwinTail_{sname}1", connect=True)

    # Arms, Hands & Articulated Finger/Thumb Curl Bones
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        add_bone(f"Shoulder_{sname}", (side * 0.040, 0.006, 1.215), (side * 0.116, 0.006, 1.212), "Chest")
        add_bone(f"UpperArm_{sname}", (side * 0.116, 0.006, 1.212), (side * 0.218, 0.006, 1.022), f"Shoulder_{sname}", connect=True)
        add_bone(f"LowerArm_{sname}", (side * 0.218, 0.006, 1.022), (side * 0.296, -0.004, 0.868), f"UpperArm_{sname}", connect=True)
        add_bone(f"Hand_{sname}", (side * 0.296, -0.004, 0.868), (side * 0.335, -0.006, 0.805), f"LowerArm_{sname}", connect=True)
        f_head, f_tail, t_head, t_tail, _has_sep = finger_anchors[sname]
        add_bone(f"Fingers_{sname}", f_head, f_tail, f"Hand_{sname}", connect=False)
        add_bone(f"Thumb_{sname}", t_head, t_tail, f"Hand_{sname}", connect=False)

    # Legs & Feet
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        add_bone(f"UpperLeg_{sname}", (side * 0.066, 0.003, 0.860), (side * 0.063, 0.005, 0.380), "Hips")
        add_bone(f"LowerLeg_{sname}", (side * 0.063, 0.005, 0.380), (side * 0.060, 0.010, 0.095), f"UpperLeg_{sname}", connect=True)
        add_bone(f"Foot_{sname}", (side * 0.060, 0.010, 0.095), (side * 0.060, -0.095, 0.020), f"LowerLeg_{sname}", connect=True)

    # Skirt Secondary Swing Bones
    add_bone("Skirt_Front", (0, -0.08, 0.90), (0, -0.24, 0.56), "Hips")
    add_bone("Skirt_Back", (0, 0.08, 0.90), (0, 0.24, 0.56), "Hips")
    add_bone("Skirt_L", (0.09, 0.0, 0.90), (0.28, 0.0, 0.56), "Hips")
    add_bone("Skirt_R", (-0.09, 0.0, 0.90), (-0.28, 0.0, 0.56), "Hips")

    # Cosmic Tentacle Chains (4 x 2 = 8 bones)
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        add_bone(f"Tentacle_U_{sname}1", (side * 0.06, 0.10, 0.85), (side * 0.32, 0.12, 0.86), "Hips")
        add_bone(f"Tentacle_U_{sname}2", (side * 0.32, 0.12, 0.86), (side * 0.50, -0.04, 1.04), f"Tentacle_U_{sname}1", connect=True)
        add_bone(f"Tentacle_L_{sname}1", (side * 0.05, 0.10, 0.77), (side * 0.34, 0.12, 0.62), "Hips")
        add_bone(f"Tentacle_L_{sname}2", (side * 0.34, 0.12, 0.62), (side * 0.42, -0.04, 0.36), f"Tentacle_L_{sname}1", connect=True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _assign_weights(obj, weight_fn):
    """Assign normalized vertex groups cleanly via a per-vertex callback returning dict[bone_name -> weight]."""
    obj.vertex_groups.clear()
    vg_cache = {}
    mat_w = obj.matrix_world
    for v in obj.data.vertices:
        wp = mat_w @ v.co
        wdict = weight_fn(wp)
        tot = sum(w for w in wdict.values() if w > 1e-5)
        if tot <= 1e-6:
            continue
        for bname, w in wdict.items():
            if w <= 1e-5:
                continue
            vg = vg_cache.get(bname)
            if vg is None:
                vg = obj.vertex_groups.new(name=bname)
                vg_cache[bname] = vg
            vg.add([v.index], w / tot, "REPLACE")


def _detect_side_lr(name, obj):
    """Robustly detect Left/Right side from object name or center X coordinate."""
    # Explicit boot/lace/eyelet left/right prefixes (e.g. BootEyelet_R_0_L belongs to Right boot!)
    for pref in ("BootLace_R", "BootEyelet_R", "BootBow_R", "BootSole_R", "BootHeel_R", "Boot_R"):
        if name.startswith(pref):
            return "R"
    for pref in ("BootLace_L", "BootEyelet_L", "BootBow_L", "BootSole_L", "BootHeel_L", "Boot_L"):
        if name.startswith(pref):
            return "L"
    if name.endswith("_L") or "_L_" in name:
        return "L"
    if name.endswith("_R") or "_R_" in name:
        return "R"
    bmin, bmax = _obj_world_bbox(obj)
    return "L" if (0.5 * (bmin.x + bmax.x)) >= 0.0 else "R"


def skin_all_meshes_to_armature(arm_obj):
    """Analytically bind every sub-mesh to Starry_Armature with anti-collapse puff sleeves,
    articulated finger curl weights, skirt-following waist ribbons, and zero auto-weight tears!"""
    finger_anchors = _estimate_hand_finger_anchors()

    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.name in ("FaceNormalProxy", "StudioFloor"):
            continue

        n = obj.name
        obj.parent = arm_obj
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        mod.use_vertex_groups = True

        # 1. Head_Mesh (rigid Head above chin z>=1.345, smooth Head->Neck->Chest blend if neck is welded like CC0_Head_Welded!)
        if n.startswith("Head_Mesh"):
            def w_head_mesh(p):
                if p.z >= 1.345:
                    return {"Head": 1.0}
                t_c = 1.0 - _smoothstep(1.245, 1.288, p.z)
                t_h = _smoothstep(1.305, 1.345, p.z)
                t_n = max(0.0, 1.0 - t_c - t_h)
                return {"Chest": t_c, "Neck": t_n, "Head": t_h}
            _assign_weights(obj, w_head_mesh)

        # 1b. Rigid Head & Facial Features (including new Eye_Cornea_*, Mouth_Interior, Mouth_Lip_*)
        elif any(n.startswith(p) for p in (
            "Ear_", "Eye_", "Eyelash_", "Eyelid_", "Eyebrow_",
            "Mouth_", "Nose_", "Hair_ScalpCap", "Bang_", "HairBow_", "Hairpin_",
        )):
            _assign_weights(obj, lambda p: {"Head": 1.0})

        elif n.startswith("Side_"):
            _assign_weights(obj, lambda p: {
                "Head": 0.74 + 0.26 * _smoothstep(1.22, 1.38, p.z),
                "Neck": 0.18 * (1.0 - _smoothstep(1.22, 1.38, p.z)),
                "Chest": 0.08 * (1.0 - _smoothstep(1.22, 1.38, p.z)),
            })

        elif n.startswith("Hair_Back"):
            def w_hair_back(p):
                t1 = _smoothstep(1.46, 1.30, p.z)
                t2 = _smoothstep(1.26, 1.06, p.z)
                return {"Head": 1.0 - t1, "Hair_Back_1": t1 * (1.0 - t2), "Hair_Back_2": t1 * t2}
            _assign_weights(obj, w_hair_back)

        elif n.startswith("TwinTail_") or n.startswith("HairRibbon"):
            side_ch = _detect_side_lr(n, obj)
            def make_tt_w(sc):
                def fn(p):
                    t1 = _smoothstep(1.50, 1.38, p.z)
                    t2 = _smoothstep(1.30, 1.12, p.z)
                    return {
                        "Head": 1.0 - t1,
                        f"Hair_TwinTail_{sc}1": t1 * (1.0 - t2),
                        f"Hair_TwinTail_{sc}2": t1 * t2,
                    }
                return fn
            _assign_weights(obj, make_tt_w(side_ch))

        elif n.startswith("Neck_Mesh") or n.startswith("Choker_"):
            def w_neck(p):
                t_c = 1.0 - _smoothstep(1.235, 1.280, p.z)
                t_h = _smoothstep(1.305, 1.348, p.z)
                t_n = max(0.0, 1.0 - t_c - t_h)
                return {"Chest": t_c, "Neck": t_n, "Head": t_h}
            _assign_weights(obj, w_neck)

        elif n.startswith("Body_Torso") or any(n.startswith(p) for p in (
            "Outfit_Corset", "Outfit_Chest", "Outfit_Sweetheart", "CorsetLace", "CorsetEyelet", "ShoulderStrap"
        )):
            def w_torso(p):
                w_h = 1.0 - _smoothstep(0.90, 0.98, p.z)
                w_c = _smoothstep(1.03, 1.13, p.z)
                w_s = max(0.0, 1.0 - w_h - w_c)
                if abs(p.x) > 0.088 and p.z > 1.16:
                    sc = "L" if p.x > 0 else "R"
                    sh = _smoothstep(0.088, 0.122, abs(p.x)) * _smoothstep(1.16, 1.22, p.z) * 0.45
                    return {"Hips": w_h * (1 - sh), "Spine": w_s * (1 - sh), "Chest": w_c * (1 - sh), f"Shoulder_{sc}": sh}
                return {"Hips": w_h, "Spine": w_s, "Chest": w_c}
            _assign_weights(obj, w_torso)

        # Anti-collapse Puff Sleeves: keep inner shoulder seam smooth on Shoulder, outer puff plump on UpperArm!
        elif n.startswith("PuffSleeve_"):
            sc = _detect_side_lr(n, obj)
            sign = 1.0 if sc == "L" else -1.0
            def make_puff_w(s_ch, sgn):
                def fn(p):
                    d_out = max(0.0, (p.x * sgn - 0.095) / 0.068)
                    # Smoothly ramp from 0.22 -> 0.88 UpperArm so puff dome follows raised arm without caving in!
                    t_arm = 0.22 + 0.66 * _smoothstep(0.05, 0.72, d_out)
                    return {f"Shoulder_{s_ch}": 1.0 - t_arm, f"UpperArm_{s_ch}": t_arm}
                return fn
            _assign_weights(obj, make_puff_w(sc, sign))

        elif any(n.startswith(p) for p in ("SleeveCuffRuffle_", "SleeveStar_", "SleeveTrim_")):
            sc = _detect_side_lr(n, obj)
            _assign_weights(obj, lambda p, s=sc: {f"UpperArm_{s}": 0.92, f"Shoulder_{s}": 0.08})

        elif n.startswith("Arm_"):
            sc = _detect_side_lr(n, obj)
            sign = 1.0 if sc == "L" else -1.0
            p_sh = Vector((sign * 0.116, 0.006, 1.212))
            p_el = Vector((sign * 0.218, 0.006, 1.022))
            p_wr = Vector((sign * 0.296, -0.004, 0.868))
            ax_u = p_el - p_sh
            len_u = ax_u.length
            ax_l = p_wr - p_el
            len_l = ax_l.length
            def make_arm_w(s_ch, sh, el, au, lu, al, ll):
                def fn(p):
                    du = (p - sh).dot(au) / (lu * lu)
                    dl = (p - el).dot(al) / (ll * ll)
                    if du < 0.18:
                        t = _smoothstep(0.0, 0.18, du)
                        return {f"Shoulder_{s_ch}": 1.0 - t, f"UpperArm_{s_ch}": t}
                    elif du < 0.85:
                        return {f"UpperArm_{s_ch}": 1.0}
                    elif dl < 0.18:
                        t = _smoothstep(-0.14, 0.18, dl)
                        return {f"UpperArm_{s_ch}": 1.0 - t, f"LowerArm_{s_ch}": t}
                    elif dl < 0.86:
                        return {f"LowerArm_{s_ch}": 1.0}
                    else:
                        t = _smoothstep(0.86, 1.02, dl)
                        return {f"LowerArm_{s_ch}": 1.0 - t, f"Hand_{s_ch}": t}
                return fn
            _assign_weights(obj, make_arm_w(sc, p_sh, p_el, ax_u, len_u, ax_l, len_l))

        elif n.startswith("Hand_"):
            sc = _detect_side_lr(n, obj)
            sign = 1.0 if sc == "L" else -1.0
            f_head, f_tail, t_head, t_tail, has_sep_fingers = finger_anchors[sc]
            if has_sep_fingers:
                _assign_weights(obj, lambda p, s=sc: {f"Hand_{s}": 1.0})
            else:
                # Welded 5-finger hand (e.g. CC0_Hand_Cal_L/R): smoothly articulate wrist, palm, thumb & 4 fingers!
                p_wr = Vector((sign * 0.296, -0.004, 0.868))
                f_ax = f_tail - f_head
                f_len2 = max(1e-5, f_ax.length_squared)
                t_ax = t_tail - t_head
                t_len2 = max(1e-5, t_ax.length_squared)
                def make_welded_hand_w(s_ch, sgn, wr, fh, fa, fl2, th, ta, tl2):
                    def fn(p):
                        # Wrist cuff smooth blend into LowerArm
                        d_wr = (p - wr).length
                        if d_wr < 0.015:
                            tw = _smoothstep(0.002, 0.015, d_wr)
                            return {f"LowerArm_{s_ch}": 0.35 * (1.0 - tw), f"Hand_{s_ch}": 0.65 + 0.35 * tw}
                        # Thumb region: forward (-Y) & closer to thumb bone segment than knuckle line
                        u_th = (p - th).dot(ta) / tl2
                        d_th = (p - (th + ta * max(0.0, min(1.0, u_th)))).length
                        u_fg = (p - fh).dot(fa) / fl2
                        if u_th > -0.15 and u_fg < 0.25 and d_th < 0.022 and p.y < wr.y - 0.010:
                            tt = _smoothstep(-0.05, 0.40, u_th)
                            return {f"Hand_{s_ch}": 1.0 - tt, f"Thumb_{s_ch}": tt}
                        # Four main fingers beyond knuckle plane
                        if u_fg > -0.08:
                            tf = _smoothstep(-0.08, 0.32, u_fg)
                            return {f"Hand_{s_ch}": 1.0 - tf, f"Fingers_{s_ch}": tf}
                        return {f"Hand_{s_ch}": 1.0}
                    return fn
                _assign_weights(obj, make_welded_hand_w(sc, sign, p_wr, f_head, f_ax, f_len2, t_head, t_ax, t_len2))

        elif n.startswith("Finger_"):
            sc = _detect_side_lr(n, obj)
            f_head, f_tail, t_head, t_tail, _has_sep = finger_anchors[sc]
            is_thumb = "Thumb" in n
            if is_thumb:
                ax = t_tail - t_head
                ln2 = max(1e-5, ax.length_squared)
                def make_thumb_w(s_ch, hd, axis, l2):
                    def fn(p):
                        t = _smoothstep(0.0, 0.35, (p - hd).dot(axis) / l2)
                        return {f"Hand_{s_ch}": 1.0 - t, f"Thumb_{s_ch}": t}
                    return fn
                _assign_weights(obj, make_thumb_w(sc, t_head, ax, ln2))
            else:
                ax = f_tail - f_head
                ln2 = max(1e-5, ax.length_squared)
                def make_fing_w(s_ch, hd, axis, l2):
                    def fn(p):
                        t = _smoothstep(-0.05, 0.35, (p - hd).dot(axis) / l2)
                        return {f"Hand_{s_ch}": 1.0 - t, f"Fingers_{s_ch}": t}
                    return fn
                _assign_weights(obj, make_fing_w(sc, f_head, ax, ln2))

        elif n.startswith("WristMitt_"):
            sc = _detect_side_lr(n, obj)
            _assign_weights(obj, lambda p, s=sc: {
                f"LowerArm_{s}": _smoothstep(0.852, 0.885, p.z),
                f"Hand_{s}": 1.0 - _smoothstep(0.852, 0.885, p.z),
            })

        elif any(n.startswith(p) for p in ("Outfit_Waist", "WaistRibbon", "WaistChain", "WaistTassel")):
            def w_waist_acc(p):
                # Upper sash & bow knot stay anchored to Hips/Spine; hanging tails below z=0.84 softly follow skirt!
                if p.z >= 0.85:
                    return {"Hips": 0.72, "Spine": 0.28}
                t_sway = _smoothstep(0.85, 0.64, p.z) * 0.55
                r_xy = math.hypot(p.x, p.y) + 1e-5
                wf = max(0.0, -p.y / r_xy) ** 1.4
                wl = max(0.0,  p.x / r_xy) ** 1.4
                wr = max(0.0, -p.x / r_xy) ** 1.4
                wb = max(0.0,  p.y / r_xy) ** 1.4
                sw = wf + wb + wl + wr + 1e-5
                return {
                    "Hips": 1.0 - t_sway,
                    "Skirt_Front": t_sway * wf / sw,
                    "Skirt_Back":  t_sway * wb / sw,
                    "Skirt_L":     t_sway * wl / sw,
                    "Skirt_R":     t_sway * wr / sw,
                }
            _assign_weights(obj, w_waist_acc)

        elif n.startswith("Skirt_"):
            def w_skirt(p):
                t_hem = _smoothstep(0.92, 0.58, p.z)
                r_xy = math.hypot(p.x, p.y) + 1e-5
                wf = max(0.0, -p.y / r_xy) ** 1.4
                wb = max(0.0,  p.y / r_xy) ** 1.4
                wl = max(0.0,  p.x / r_xy) ** 1.4
                wr = max(0.0, -p.x / r_xy) ** 1.4
                sw = wf + wb + wl + wr + 1e-5
                return {
                    "Hips": 1.0 - 0.72 * t_hem,
                    "Skirt_Front": 0.72 * t_hem * wf / sw,
                    "Skirt_Back":  0.72 * t_hem * wb / sw,
                    "Skirt_L":     0.72 * t_hem * wl / sw,
                    "Skirt_R":     0.72 * t_hem * wr / sw,
                }
            _assign_weights(obj, w_skirt)

        elif n.startswith("Leg_Tights_"):
            sc = _detect_side_lr(n, obj)
            def make_leg_w(s_ch):
                def fn(p):
                    if p.z > 0.62:
                        t = _smoothstep(0.62, 0.70, p.z)
                        return {"Hips": t * 0.4, f"UpperLeg_{s_ch}": 1.0 - t * 0.4}
                    elif p.z > 0.42:
                        return {f"UpperLeg_{s_ch}": 1.0}
                    elif p.z > 0.34:
                        t = _smoothstep(0.42, 0.34, p.z)
                        return {f"UpperLeg_{s_ch}": 1.0 - t, f"LowerLeg_{s_ch}": t}
                    else:
                        return {f"LowerLeg_{s_ch}": 1.0}
                return fn
            _assign_weights(obj, make_leg_w(sc))

        elif n.startswith("Boot"):
            sc = _detect_side_lr(n, obj)
            _assign_weights(obj, lambda p, s=sc: {
                f"LowerLeg_{s}": _smoothstep(0.088, 0.135, p.z),
                f"Foot_{s}": 1.0 - _smoothstep(0.088, 0.135, p.z),
            })

        elif n.startswith("Tentacle_"):
            sc = _detect_side_lr(n, obj)
            up = "U" if ("Upper" in n or "_U_" in n) else "L"
            def make_tent_w(s_ch, u_ch):
                def fn(p):
                    r = math.hypot(p.x, p.y - 0.10)
                    t1 = _smoothstep(0.06, 0.22, r)
                    t2 = _smoothstep(0.28, 0.46, r)
                    return {
                        "Hips": 1.0 - t1,
                        f"Tentacle_{u_ch}_{s_ch}1": t1 * (1.0 - t2),
                        f"Tentacle_{u_ch}_{s_ch}2": t1 * t2,
                    }
                return fn
            _assign_weights(obj, make_tent_w(sc, up))

        else:
            _assign_weights(obj, lambda p: {"Hips": 1.0})


def add_studio_floor():
    """Add seamless infinite white studio floor catching soft contact shadow (EXCLUDED from Freestyle -> ZERO horizon line!)."""
    col = ensure_collection("99_Studio_Stage")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, segments=48, radius=14.0)
    floor = create_mesh_object("StudioFloor", bm, col, mat=None, subsurf=0)
    floor.location = Vector((0, 0, -0.001))

    mat = bpy.data.materials.new("Mat_StudioFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], bw.inputs["Color"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = srgb_to_linear((0.89, 0.87, 0.94))
    ramp.color_ramp.elements[1].position = 0.44
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(bw.outputs["Val"], ramp.inputs["Fac"])

    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    floor.data.materials.append(mat)
    return floor, col


def exclude_floor_from_freestyle(col_stage):
    """Prevent Freestyle from drawing a grey horizon outline along StudioFloor's perimeter!"""
    vl = bpy.context.scene.view_layers[0]
    if not vl.use_freestyle:
        return
    for ls in vl.freestyle_settings.linesets:
        if not ls.select_by_collection:
            ls.select_by_collection = True
            ls.collection = col_stage
            ls.collection_negation = "EXCLUSIVE"


def reset_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.data.shape_keys:
            for kb in obj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
    bpy.context.view_layer.update()


def apply_pose_world(arm_obj, world_eulers_deg, shapekeys=None, hips_offset=(0.0, 0.0, 0.0)):
    """Apply intuitive Blender WORLD-SPACE delta rotations (rx, ry, rz in degrees) to each bone
    regardless of its rest-local roll, plus optional Hips grounding offset & Shape Keys."""
    reset_pose(arm_obj)
    for bname, (rx, ry, rz) in world_eulers_deg.items():
        pb = arm_obj.pose.bones.get(bname)
        if not pb:
            continue
        R_rest = pb.bone.matrix_local.to_3x3()
        R_w = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_matrix()
        R_local = R_rest.transposed() @ R_w @ R_rest
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = R_local.to_quaternion()

    if any(abs(v) > 1e-6 for v in hips_offset):
        pb_hips = arm_obj.pose.bones.get("Hips")
        if pb_hips:
            R_rest = pb_hips.bone.matrix_local.to_3x3()
            pb_hips.location = R_rest.transposed() @ Vector(hips_offset)

    if shapekeys:
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj.data.shape_keys:
                for sk_name, val in shapekeys.items():
                    kb = obj.data.shape_keys.key_blocks.get(sk_name)
                    if kb:
                        kb.value = val
    bpy.context.view_layer.update()


def compose_galleries(pose_dir, out_root):
    """Compose clean labeled 2x2 Stage 5 Poses Gallery and 2x4 360 Turntable strip via venv PIL."""
    import subprocess
    venv_py = Path("/Users/niuxinxin/code/live2d/.venv/bin/python")
    if not venv_py.exists():
        print("Venv python unavailable; skipping gallery stitch.")
        return

    stitch_code = r'''
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

pose_dir = Path(sys.argv[1])
out_root = Path(sys.argv[2])

def load_font(size):
    for fp in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()

items = [
    ("pose1_greeting.png", "Pose 1: Idol Greeting Wave (Pure Outfit)"),
    ("pose1_greeting_tentacles.png", "Pose 1: With Cosmic Tentacles"),
    ("pose2_turn_happy.png", "Pose 2: Over-Shoulder Turn + Happy"),
    ("pose3_portrait_wink.png", "Pose 3: Close-up 3D Portrait Wink"),
]
cw, ch, hdr = 640, 790, 44
gal = Image.new("RGB", (cw * 2 + 12, (ch + hdr) * 2 + 12), (255, 255, 255))
draw = ImageDraw.Draw(gal)
fnt = load_font(22)
for idx, (fname, title) in enumerate(items):
    p = pose_dir / fname
    if not p.exists():
        continue
    im = Image.open(p).convert("RGB")
    im.thumbnail((cw, ch), Image.Resampling.LANCZOS)
    col_i, row_i = idx % 2, idx // 2
    ox = col_i * (cw + 12)
    oy = row_i * (ch + hdr + 12)
    draw.rectangle([ox, oy, ox + cw, oy + hdr + ch], outline=(230, 226, 240), width=2)
    draw.text((ox + 16, oy + 10), title, fill=(44, 34, 66), font=fnt)
    px = ox + (cw - im.width) // 2
    py = oy + hdr + (ch - im.height) // 2
    gal.paste(im, (px, py))
gal_path = out_root / "stage5_poses_gallery.png"
gal.save(gal_path)
print("COMPOSED_GALLERY:", gal_path)

tt_dir = pose_dir / "turntable"
tw, th, thdr = 380, 580, 34
strip = Image.new("RGB", (tw * 4 + 18, (th + thdr) * 2 + 10), (255, 255, 255))
sdraw = ImageDraw.Draw(strip)
sfnt = load_font(19)
for i in range(8):
    p = tt_dir / f"tt_{i:02d}_{i*45:03d}.png"
    if not p.exists():
        continue
    im = Image.open(p).convert("RGB")
    im.thumbnail((tw, th), Image.Resampling.LANCZOS)
    col_i, row_i = i % 4, i // 4
    ox = col_i * (tw + 6)
    oy = row_i * (th + thdr + 6)
    sdraw.rectangle([ox, oy, ox + tw, oy + thdr + th], outline=(234, 230, 242), width=1)
    sdraw.text((ox + 12, oy + 6), f"{i * 45} deg", fill=(54, 42, 78), font=sfnt)
    strip.paste(im, (ox + (tw - im.width) // 2, oy + thdr + (th - im.height) // 2))
tt_path = out_root / "stage5_turntable_360.png"
strip.save(tt_path)
print("COMPOSED_TURNTABLE:", tt_path)
'''
    res = subprocess.run([str(venv_py), "-c", stitch_code, str(pose_dir), str(out_root)], capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.returncode != 0:
        print("GALLERY_STITCH_ERR:", res.stderr.strip())


def render_posed_showcases(arm_obj, col_tent, out_dir):
    """Render 3 expressive figure-worthy posed studio showcases + 8-angle 360 turntable!"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    floor, col_stage = add_studio_floor()
    cam = get_or_create_camera()

    # Blender world-space axes reminder (character faces -Y, +Z is UP, +X is character's LEFT):
    #   -rx swings hanging arm FORWARD (-Y); +rx pitches head chin DOWN
    #   +ry lifts RIGHT arm (-X) OUTWARD & UP (+Z); -ry lifts LEFT arm (+X) OUTWARD & UP (+Z)
    #   +rz turns character LEFT (+X) / swings extended right arm FORWARD (-Y)

    # 1. POSE A: Graceful Idol Greeting Wave (Right arm raised CLEANLY IN FRONT beside cheek/hair,
    #    left arm curving delicately outside starry skirt, curled dainty fingers, flat grounded boots!)
    pose_greeting = {
        "Hips": (0, 0, -8),
        "Spine": (-2, -3, 5),
        "Chest": (-2, -3, 5),
        "Neck": (2, 3, 3),
        "Head": (3, 7, 6),
        # Right arm (-X): lifted cleanly IN FRONT & UP (+ry lifts right arm, -rx brings forward -Y, open palm facing viewer!)
        "Shoulder_R": (0, 14, 4),
        "UpperArm_R": (-22, 54, 12),
        "LowerArm_R": (-12, 74, 24),
        "Hand_R": (-4, 8, -28),
        "Fingers_R": (-4, 0, 0),
        "Thumb_R": (-4, 6, 4),
        # Left arm (+X): soft feminine bend forward & cleanly OUTSIDE the flared starry skirt!
        "Shoulder_L": (0, -4, -4),
        "UpperArm_L": (-10, -8, -8),
        "LowerArm_L": (-16, 8, -14),
        "Hand_L": (-4, 6, -4),
        "Fingers_L": (-20, -16, 0),
        "Thumb_L": (-10, -12, -8),
        # Grounded graceful contrapposto (counter-rotated flat boots!)
        "UpperLeg_R": (-4, -2, -4),
        "LowerLeg_R": (5, 0, 0),
        "Foot_R": (-1, 2, 0),
        "UpperLeg_L": (2, 2, 2),
        "LowerLeg_L": (-2, 0, 0),
        "Foot_L": (0, -2, 0),
        # Gentle organic hair & skirt flow (never stiff antennae!)
        "Hair_TwinTail_L1": (4, -5, -3),
        "Hair_TwinTail_L2": (5, -7, -4),
        "Hair_TwinTail_R1": (4, 6, 3),
        "Hair_TwinTail_R2": (5, 8, 4),
        "Hair_Back_1": (4, -3, 0),
        "Skirt_L": (0, -4, 0),
        "Skirt_R": (0, 4, 0),
        "Tentacle_U_L1": (4, -6, -6),
        "Tentacle_U_R1": (4, 6, 6),
        "Tentacle_L_L1": (-3, -5, -4),
        "Tentacle_L_R1": (-3, 5, 4),
    }

    # 2. POSE B: Over-the-Shoulder Graceful Turn + Joyful `^ ^` Happy Smile!
    #    Both arms gracefully lifted outward (zero awkward hidden arm!), soft flowing twin-tails!
    pose_turn = {
        "Hips": (0, 0, 26),
        "Spine": (-2, 3, 10),
        "Chest": (-2, 3, 10),
        "Neck": (2, -3, -15),
        "Head": (3, -6, -29),
        # Both arms swept openly & gracefully outward-upward like a balanced ballerina turn!
        "Shoulder_L": (0, -12, 2),
        "UpperArm_L": (-14, -48, -6),
        "LowerArm_L": (-14, -18, -10),
        "Hand_L": (-4, -8, -4),
        "Fingers_L": (-16, -14, 0),
        "Thumb_L": (-8, -10, -6),
        "Shoulder_R": (0, 11, -6),
        "UpperArm_R": (-10, 40, -16),
        "LowerArm_R": (-10, 8, -10),
        "Hand_R": (-4, 6, -4),
        "Fingers_R": (-16, 14, 0),
        "Thumb_R": (-8, 10, 6),
        # Grounded graceful turn stance with flat boots!
        "UpperLeg_L": (-4, 2, -3),
        "LowerLeg_L": (5, 0, 0),
        "Foot_L": (-1, -2, 0),
        "UpperLeg_R": (3, -2, 4),
        "LowerLeg_R": (-3, 0, 0),
        "Foot_R": (0, 2, 0),
        # Natural gravity-respecting trailing hair sweep (NOT sticking up like antennae!)
        "Hair_TwinTail_L1": (8, -8, -12),
        "Hair_TwinTail_L2": (10, -10, -14),
        "Hair_TwinTail_R1": (6, 6, -10),
        "Hair_TwinTail_R2": (8, 8, -12),
        "Hair_Back_1": (8, 4, -10),
        "Hair_Back_2": (10, 5, -12),
        "Skirt_Front": (-5, 0, 0),
        "Skirt_Back": (6, 0, 0),
        "Skirt_L": (0, -7, 0),
        "Skirt_R": (0, 6, 0),
    }

    # 3. POSE C: Expressive Close-up Portrait (Sweet Curved Wink + Soft Smile!)
    pose_wink = {
        "Spine": (-2, 2, -4),
        "Chest": (-2, 3, -5),
        "Neck": (3, -4, 6),
        "Head": (4, -8, 13),
        "Shoulder_R": (0, 10, 2),
        "UpperArm_R": (-12, 24, 6),
        "LowerArm_R": (-14, 34, 8),
        "Hair_TwinTail_L1": (3, -5, -3),
        "Hair_TwinTail_R1": (4, 6, 4),
    }

    setup_studio_lighting_and_render(res_x=900, res_y=1120, freestyle_thickness=1.05, ink_color=(0.24, 0.16, 0.28))
    exclude_floor_from_freestyle(col_stage)

    # Render Pose 1 (Pure outfit) & Pose 1 (With Cosmic Tentacles!)
    col_tent.hide_render = True
    apply_pose_world(arm_obj, pose_greeting, shapekeys={"SoftSmile": 0.65}, hips_offset=(0.0, 0.0, -0.004))
    point_camera(cam, (-0.42, -2.98, 0.90), (0.0, 0.0, 0.80), ortho=False, lens=60.0)
    bpy.context.scene.render.filepath = str(out_dir / "pose1_greeting.png")
    bpy.ops.render.render(write_still=True)

    col_tent.hide_render = False
    bpy.context.scene.render.filepath = str(out_dir / "pose1_greeting_tentacles.png")
    bpy.ops.render.render(write_still=True)

    # Render Pose 2 (Over-the-shoulder turn with joyful Happy `^ ^` smile!)
    col_tent.hide_render = True
    apply_pose_world(arm_obj, pose_turn, shapekeys={"Happy": 1.0}, hips_offset=(0.0, 0.0, -0.004))
    point_camera(cam, (-0.28, -3.08, 0.90), (0.0, 0.0, 0.80), ortho=False, lens=58.0)
    bpy.context.scene.render.filepath = str(out_dir / "pose2_turn_happy.png")
    bpy.ops.render.render(write_still=True)

    # Render Pose 3 (Tight Face Portrait — Sweet Curved Wink!)
    setup_studio_lighting_and_render(res_x=900, res_y=900, freestyle_thickness=0.95, ink_color=(0.26, 0.17, 0.28))
    exclude_floor_from_freestyle(col_stage)
    apply_pose_world(arm_obj, pose_wink, shapekeys={"Blink_R": 1.0, "SoftSmile": 0.6, "Mouth_Open": 0.22})
    point_camera(cam, (-0.36, -0.92, 1.44), (0.0, -0.02, 1.40), ortho=False, lens=88.0)
    bpy.context.scene.render.filepath = str(out_dir / "pose3_portrait_wink.png")
    bpy.ops.render.render(write_still=True)

    # Render 8-Angle 360 Turntable Strip (Neutral graceful A-pose, pure outfit, horizon-free!)
    reset_pose(arm_obj)
    col_tent.hide_render = True
    setup_studio_lighting_and_render(res_x=420, res_y=640, freestyle_thickness=0.90, ink_color=(0.24, 0.16, 0.28))
    exclude_floor_from_freestyle(col_stage)
    tt_dir = out_dir / "turntable"
    tt_dir.mkdir(exist_ok=True)
    for i in range(8):
        ang = math.radians(i * 45.0)
        dist = 2.95
        cam_x = -math.sin(ang) * dist
        cam_y = -math.cos(ang) * dist
        point_camera(cam, (cam_x, cam_y, 0.88), (0.0, 0.0, 0.80), ortho=False, lens=58.0)
        bpy.context.scene.render.filepath = str(tt_dir / f"tt_{i:02d}_{i*45:03d}.png")
        bpy.ops.render.render(write_still=True)

    bpy.data.objects.remove(floor, do_unlink=True)
    reset_pose(arm_obj)
    col_tent.hide_render = False
    col_tent.hide_viewport = False

    # Compose labeled gallery & turntable summary sheets!
    compose_galleries(out_dir, BASE / "renders")


def convert_materials_for_gltf_export():
    """Convert EEVEE anime shader trees to clean Principled BSDF with ALL 11 painterly 2K/1K textures,
    alpha masks (lace cutouts / glossy cornea / airy chiffon), and calibrated PBR roughness/metallic
    so glTF 2.0 exports 100% faithfully into Three.js WebGL2 Studio (while keeping .blend untouched!)."""
    # Comprehensive fallback palette (auto-overridden by @shader-artist's get_gltf_material_spec()!)
    # Tuple format: (base_srgb, tex_path, roughness, metallic, alpha_mode, alpha_val)
    palette = {
        "Mat_Skin_Face":        ((1.000, 1.000, 1.000), TEX_DIR / "skin_shade_tex.png", 0.78, 0.0, "OPAQUE", 1.0),
        "Mat_Skin_Ear":         ((0.995, 0.896, 0.862), None, 0.78, 0.0, "OPAQUE", 1.0),
        "Mat_Skin_Body":        ((0.994, 0.935, 0.900), None, 0.78, 0.0, "OPAQUE", 1.0),
        "Mat_Hair_Lavender":    ((1.000, 1.000, 1.000), TEX_DIR / "hair_strand_tex.png", 0.42, 0.0, "OPAQUE", 1.0),
        "Mat_Hair_Inner":       ((0.820, 0.770, 0.920), TEX_DIR / "hair_strand_tex.png", 0.60, 0.0, "OPAQUE", 1.0),
        "Mat_Eye_Amber":        ((1.000, 1.000, 1.000), TEX_DIR / "eye_amber.png", 0.08, 0.0, "OPAQUE", 1.0),
        "Mat_Eye_Cornea":       ((1.000, 1.000, 1.000), None, 0.05, 0.0, "BLEND", 0.16),
        "Mat_Eyelash":          ((0.240, 0.135, 0.145), None, 0.85, 0.0, "OPAQUE", 1.0),
        "Mat_Eyebrow":          ((0.460, 0.360, 0.550), None, 0.88, 0.0, "OPAQUE", 1.0),
        "Mat_Mouth_Line":       ((0.620, 0.340, 0.360), None, 0.72, 0.0, "OPAQUE", 1.0),
        "Mat_Mouth_Interior":   ((0.780, 0.440, 0.480), None, 0.85, 0.0, "OPAQUE", 1.0),
        "Mat_Lip_Gloss":        ((0.945, 0.680, 0.695), None, 0.28, 0.0, "OPAQUE", 1.0),
        "Mat_Ribbon_Navy":      ((1.000, 1.000, 1.000), TEX_DIR / "ribbon_navy_stripe.png", 0.34, 0.04, "OPAQUE", 1.0),
        "Mat_Ribbon_Stripe":    ((1.000, 1.000, 1.000), TEX_DIR / "ribbon_stripe.png", 0.34, 0.06, "OPAQUE", 1.0),
        "Mat_Bow_Lavender":     ((1.000, 1.000, 1.000), TEX_DIR / "ribbon_stripe.png", 0.34, 0.06, "OPAQUE", 1.0),
        "Mat_Gold_Star":        ((0.985, 0.855, 0.465), None, 0.24, 0.88, "OPAQUE", 1.0),
        "Mat_Indigo_Bodice":    ((1.000, 1.000, 1.000), TEX_DIR / "corset_bodice.png", 0.68, 0.0, "OPAQUE", 1.0),
        "Mat_Indigo_Solid":     ((0.320, 0.288, 0.510), None, 0.68, 0.03, "OPAQUE", 1.0),
        "Mat_Corset_Boning":    ((0.385, 0.345, 0.610), None, 0.38, 0.04, "OPAQUE", 1.0),
        "Mat_Placket_Lavender": ((0.795, 0.745, 0.925), None, 0.72, 0.0, "OPAQUE", 1.0),
        "Mat_Chiffon_Lavender": ((0.805, 0.758, 0.955), None, 0.55, 0.0, "BLEND", 0.88),
        "Mat_Petticoat_Pale":   ((0.930, 0.895, 0.985), None, 0.78, 0.0, "OPAQUE", 1.0),
        "Mat_Skirt_Galaxy":     ((1.000, 1.000, 1.000), TEX_DIR / "skirt_galaxy.png", 0.50, 0.06, "OPAQUE", 1.0),
        "Mat_Tights_Diamond":   ((1.000, 1.000, 1.000), TEX_DIR / "tights_diamond.png", 0.62, 0.0, "OPAQUE", 1.0),
        "Mat_Boot_Navy":        ((0.330, 0.305, 0.515), None, 0.26, 0.05, "OPAQUE", 1.0),
        "Mat_Boot_Heel":        ((0.695, 0.560, 0.415), None, 0.48, 0.02, "OPAQUE", 1.0),
        "Mat_Boot_Sole_Dark":   ((0.205, 0.180, 0.290), None, 0.75, 0.0, "OPAQUE", 1.0),
        "Mat_Lace_Dark":        ((1.000, 1.000, 1.000), TEX_DIR / "lace_dark_trim.png", 0.55, 0.04, "CLIP", 1.0),
        "Mat_Lace_Dark_Trim":   ((1.000, 1.000, 1.000), TEX_DIR / "lace_dark_trim.png", 0.55, 0.04, "CLIP", 1.0),
        "Mat_Lace_Trim":        ((1.000, 1.000, 1.000), TEX_DIR / "lace_trim.png", 0.55, 0.0, "CLIP", 1.0),
        "Mat_Tentacle_Cosmic":  ((1.000, 1.000, 1.000), TEX_DIR / "tentacle_cosmic.png", 0.28, 0.06, "OPAQUE", 1.0),
        "Mat_Tentacle_Sucker":  ((0.925, 0.825, 0.995), None, 0.44, 0.0, "OPAQUE", 1.0),
        "Mat_Tentacle_Glow":    ((1.000, 0.930, 0.680), None, 0.20, 0.20, "OPAQUE", 1.0),
    }

    # Merge authoritative 33-material export spec from @shader-artist's materials_render.py!
    if hasattr(materials_render, "get_gltf_material_spec"):
        try:
            spec = materials_render.get_gltf_material_spec()
            for mname, entry in spec.items():
                if isinstance(entry, dict):
                    palette[mname] = (
                        entry.get("base_srgb", (1.0, 1.0, 1.0)),
                        entry.get("tex_path"),
                        entry.get("roughness", 0.65),
                        entry.get("metallic", entry.get("metalness", 0.0)),
                        entry.get("alpha_mode", "OPAQUE"),
                        entry.get("alpha_val", 1.0),
                    )
                elif isinstance(entry, (tuple, list)):
                    if len(entry) >= 6:
                        palette[mname] = tuple(entry[:6])
                    elif len(entry) == 5:
                        palette[mname] = (entry[0], entry[1], entry[2], entry[3], entry[4], 1.0)
                    elif len(entry) == 4:
                        palette[mname] = (entry[0], entry[1], entry[2], entry[3], "OPAQUE", 1.0)
            print(f"GLTF_SPEC_LOADED: {len(spec)} materials from materials_render.get_gltf_material_spec()")
        except Exception as exc:
            print(f"GLTF_SPEC_WARN: fallback to built-in palette ({exc})")

    for mat in list(bpy.data.materials):
        mname = mat.name
        if mname not in palette:
            if not mat.use_nodes or not mat.node_tree:
                continue
            img_node = next((nd for nd in mat.node_tree.nodes if nd.type == "TEX_IMAGE" and nd.image), None)
            if img_node is None:
                continue
            col_srgb, tex_path, rough, metal, alpha_mode, alpha_val = (
                (1.0, 1.0, 1.0), Path(bpy.path.abspath(img_node.image.filepath)), 0.65, 0.0, "OPAQUE", 1.0
            )
        else:
            col_srgb, tex_path, rough, metal, alpha_mode, alpha_val = palette[mname]

        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = float(rough)
        bsdf.inputs["Metallic"].default_value = float(metal)

        tex_exists = tex_path is not None and Path(tex_path).exists()
        if tex_exists:
            timg = nt.nodes.new("ShaderNodeTexImage")
            timg.image = bpy.data.images.load(str(tex_path), check_existing=True)
            timg.image.colorspace_settings.name = "sRGB"
            # Apply constant color tint factor cleanly via Mix Multiply when base_srgb != white (e.g. Mat_Hair_Inner)
            if any(abs(c - 1.0) > 0.015 for c in col_srgb[:3]):
                mul = nt.nodes.new("ShaderNodeMix")
                mul.data_type = "RGBA"
                mul.blend_type = "MULTIPLY"
                mul.inputs["Factor"].default_value = 1.0
                mul.inputs["B"].default_value = srgb_to_linear(col_srgb)
                nt.links.new(timg.outputs["Color"], mul.inputs["A"])
                nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
            else:
                nt.links.new(timg.outputs["Color"], bsdf.inputs["Base Color"])

            if alpha_mode in ("MASK", "CLIP"):
                nt.links.new(timg.outputs["Alpha"], bsdf.inputs["Alpha"])
                mat.blend_method = "CLIP"
                mat.alpha_threshold = 0.45
            elif alpha_mode == "BLEND":
                nt.links.new(timg.outputs["Alpha"], bsdf.inputs["Alpha"])
                mat.blend_method = "BLEND"
            else:
                mat.blend_method = "OPAQUE"
        else:
            bsdf.inputs["Base Color"].default_value = srgb_to_linear(col_srgb)
            if alpha_mode == "BLEND":
                bsdf.inputs["Alpha"].default_value = float(alpha_val)
                mat.blend_method = "BLEND"
            else:
                mat.blend_method = "OPAQUE"

        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def main():
    clear_scene()
    mats = create_character_materials()
    s1 = build_stage1_head_and_hair(mats)
    s2 = build_stage2_body_and_outfit(mats, include_tentacles=True)

    # 1. Bake smart per-part Subsurf + Solidify + DataTransfer FaceNormalProxy cleanly in stack order
    apply_modeling_modifiers()

    # Remove hidden helper proxies before rigging/exporting
    for obj in list(bpy.data.objects):
        if "Proxy" in obj.name:
            bpy.data.objects.remove(obj, do_unlink=True)

    # 2. Add dynamically calibrated 3D facial Shape Keys (Blink_L, Blink_R, Happy, Mouth_Open, SoftSmile)
    add_facial_shape_keys()

    # 3. Build 34-bone Armature & assign smooth analytical vertex weights to all sub-meshes!
    arm_obj = build_armature()
    skin_all_meshes_to_armature(arm_obj)

    # Count actual triangulated polygons & sub-meshes
    total_tris = 0
    mesh_cnt = 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            mesh_cnt += 1
            for poly in o.data.polygons:
                total_tris += max(1, len(poly.vertices) - 2)
    print(f"RIGGED_STATS: {mesh_cnt} sub-meshes, {total_tris} tris ({total_tris / 1000.0:.1f}K), {len(arm_obj.data.bones)} bones")

    # 4. Save FULL NATIVE BLENDER 5.3 RIGGED PROJECT (live EEVEE anime cel shaders + Freestyle + 34-bone Rig + Shape Keys!)
    blend_out = BASE / "starry_gothic_rigged.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print("SAVED_BLEND:", blend_out)

    # 5. Render Horizon-Free Posed Studio Showcases + 8-Angle 360 Turntable + Composed Galleries!
    render_posed_showcases(arm_obj, s2["col_tent"], BASE / "renders" / "stage5_poses")

    # 6. Switch materials to clean Principled BSDF + embedded 2K textures & alpha masks, and export rigged GLB!
    convert_materials_for_gltf_export()
    bpy.ops.file.pack_all()
    glb_out = Path("/Users/niuxinxin/code/live2d/assets/3d/starry_blender_rigged.glb")
    glb_out.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=str(glb_out),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_animations=False,
    )
    print("EXPORTED_GLB:", glb_out, f"({glb_out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
