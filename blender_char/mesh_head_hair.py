"""Commercial-grade anime Head, Face, Eyes, Ears, Lace Choker, and Multi-Layer Organic Hair System.
Grafts verified CC0 VRoid anime base head & mouth interior (cc0_starry_graft_kit.blend, Sendagaya Shino CC0)
with hollow sculpted eye sockets, upturned nose, delicate lip bow, integrated sculpted ears, seamless neck,
back-seam facial UVMap, silky interpolated custom face normals, concave 3D iris dish + glossy cornea,
exact socket-fitted feathered 3D eyelashes, and multi-layer organic curved anime hair with crown normal blending."""
import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

from bmesh_utils import (
    ensure_collection,
    create_mesh_object,
    build_lofted_mesh,
    build_hair_strand,
    build_star_charm,
    build_ribbon_bow,
    build_ribbon_streamer,
    catmull_rom_sample,
)

GRAFT_KIT_PATH = Path("/Users/niuxinxin/code/live2d/blender_char/research/cc0_starry_graft_kit.blend")


def _smoothstep(e0, e1, x):
    denom = e1 - e0
    if abs(denom) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / denom))
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, mu, sigma):
    return math.exp(-0.5 * ((x - mu) / max(1e-6, sigma)) ** 2)


def _interp_curve(knots, z):
    if z <= knots[0][0]:
        return knots[0][1]
    if z >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        z0, v0 = knots[i]
        z1, v1 = knots[i + 1]
        if z0 <= z <= z1:
            t = (z - z0) / max(1e-6, z1 - z0)
            st = t * t * (3.0 - 2.0 * t)
            return v0 + (v1 - v0) * st
    return knots[-1][1]


def eval_head_only(z, theta):
    """Exported analytical silky C2 anime head surface (z in [1.324, 1.576]) — kept backwards-compatible
    and upgraded with strictly monotonic cheek/jaw curvature (zero horizontal lip ripples on cheeks!)."""
    # Strictly smooth monotonic front base skull envelope (local nose/lips sculpted narrowly at center!)
    front_y_knots = [
        (1.324, -0.072),
        (1.329, -0.088),
        (1.342, -0.0915),
        (1.365, -0.0928),
        (1.395, -0.0932),
        (1.425, -0.0930),
        (1.455, -0.0968),
        (1.494, -0.0992),
        (1.534, -0.0855),
        (1.560, -0.0525),
        (1.576,  0.0040),
    ]
    back_y_knots = [
        (1.324, -0.012),
        (1.336,  0.012),
        (1.354,  0.036),
        (1.378,  0.064),
        (1.408,  0.088),
        (1.455,  0.104),
        (1.506,  0.101),
        (1.546,  0.081),
        (1.568,  0.048),
        (1.576,  0.004),
    ]
    width_x_knots = [
        (1.324, 0.007),
        (1.329, 0.022),
        (1.338, 0.041),
        (1.352, 0.058),
        (1.370, 0.071),
        (1.392, 0.080),
        (1.416, 0.0845),
        (1.446, 0.0865),
        (1.482, 0.0880),
        (1.522, 0.0825),
        (1.552, 0.0600),
        (1.569, 0.0320),
        (1.576, 0.0015),
    ]

    yf = _interp_curve(front_y_knots, z)
    yb = _interp_curve(back_y_knots, z)
    rx = _interp_curve(width_x_knots, z)

    cy = 0.5 * (yf + yb)
    c = math.cos(theta)
    s = math.sin(theta)

    if c >= 0.0:
        ry_f = max(0.001, cy - yf)
        chin_t = 1.0 - _smoothstep(1.324, 1.385, z)
        p_x = 0.965 + 0.025 * chin_t
        p_y = 0.945 + 0.055 * chin_t
        x = rx * (abs(s) ** p_x) * (1.0 if s >= 0 else -1.0)
        y = cy - ry_f * (c ** p_y)
    else:
        ry_b = max(0.001, yb - cy)
        back_jaw_t = (1.0 - _smoothstep(1.324, 1.392, z)) * ((-c) ** 1.15)
        rx_b = rx * (1.0 - 0.22 * back_jaw_t)
        x = rx_b * s
        y = cy + ry_b * ((-c) ** 0.96)

    z_out = z
    if c > 0.15:
        front_fade = _smoothstep(0.15, 0.45, c)
        # Broad smooth cheek fullness
        y -= 0.0018 * _gauss(abs(x) - 0.048, 0.0, 0.028) * _gauss(z - 1.385, 0.0, 0.030) * front_fade
        # Crisp petite upturned anime nose strictly local to center
        if 1.374 < z < 1.430:
            nz = math.exp(-0.5 * ((z - 1.391) / (0.0145 if z >= 1.391 else 0.0044)) ** 2)
            nx_r = _gauss(x, 0.0, 0.0052)
            nx_b = _gauss(x, 0.0, 0.0102)
            y -= 0.0160 * nz * (0.78 * nx_r + 0.22 * nx_b) * front_fade
        # Recessed eye sockets
        eye_r2 = ((abs(x) - 0.042) / 0.020) ** 2 + ((z - 1.420) / 0.015) ** 2
        if eye_r2 < 2.6:
            y += 0.0045 * math.exp(-0.65 * eye_r2) * front_fade
        # Delicate local lip sculpting (never ripples onto 3/4 cheeks!)
        if 1.338 < z < 1.374:
            lip_w = _gauss(x, 0.0, 0.0125) * front_fade
            upper_lip = _gauss(z, 1.3635, 0.0032) * 0.0032
            mouth_seam = _gauss(z, 1.3568, 0.0022) * 0.0024
            lower_lip = _gauss(z, 1.3502, 0.0036) * 0.0028 * _gauss(x, 0.0, 0.0105)
            mento_dip = _gauss(z, 1.342, 0.0042) * 0.0018 * _gauss(x, 0.0, 0.014)
            y -= (upper_lip - mouth_seam) * lip_w + (lower_lip - mento_dip) * front_fade

    return Vector((x, y, z_out))


def _load_graft_objects(obj_names):
    """Safely load mesh objects from the verified CC0 Starry graft kit without linking external materials."""
    if not GRAFT_KIT_PATH.exists():
        return {}
    loaded = {}
    with bpy.data.libraries.load(str(GRAFT_KIT_PATH), link=False) as (data_from, data_to):
        avail = set(data_from.objects)
        data_to.objects = [n for n in obj_names if n in avail]
    for obj in data_to.objects:
        if obj is not None:
            loaded[obj.name] = obj
    return loaded


def _extract_ordered_boundary_loop(bm, pred_fn):
    """Extract a single closed boundary vertex cycle satisfying pred_fn(vert)."""
    b_edges = [e for e in bm.edges if e.is_boundary and pred_fn(e.verts[0]) and pred_fn(e.verts[1])]
    if not b_edges:
        return []
    adj = {}
    for e in b_edges:
        v0, v1 = e.verts[0], e.verts[1]
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)
    # Start at inner-most vertex (minimum |x|)
    start = min(adj.keys(), key=lambda v: abs(v.co.x))
    order = [start]
    visited = {start}
    curr = start
    while True:
        nxts = [v for v in adj.get(curr, []) if v not in visited]
        if not nxts:
            break
        # Pick neighbor that goes upward (+z) first on first step for deterministic orientation
        if len(order) == 1:
            nxt = max(nxts, key=lambda v: v.co.z)
        else:
            nxt = nxts[0]
        order.append(nxt)
        visited.add(nxt)
        curr = nxt
    return order


def _assign_head_cylindrical_uvs(bm):
    """Assign exact Starry facial UVMap: seam strictly at back (theta=+-pi), u=0.5 exact center front,
    v=(z-1.320)/0.260 (matching @shader-artist's skin_shade_tex.png landmarks 1:1!)."""
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        thetas = []
        for lp in f.loops:
            co = lp.vert.co
            thetas.append(math.atan2(co.x, -co.y))
        if max(thetas) - min(thetas) > math.pi:
            thetas = [t + 2.0 * math.pi if t < 0.0 else t for t in thetas]
        for lp, th in zip(f.loops, thetas):
            u = 0.5 + th / (2.0 * math.pi)
            v_c = max(0.0, min(1.0, (lp.vert.co.z - 1.320) / 0.260))
            lp[uv_layer].uv = (u, v_c)


def _cap_eye_socket_recessed(bm, loop_verts, side):
    """Extrude hollow anime eye socket rim cleanly inward (+4.8mm back into skull) and cap with
    a smooth peach eyelid backing dome so:
    - Open eyes show genuine 3D recessed eyelid rim & hollow socket depth (ZERO boxy eye border!).
    - Closed Blink/Wink/Happy tucks Eye_L/R behind this cap, showing smooth skin with ZERO dark hole!"""
    if len(loop_verts) < 6:
        return
    pts = [v.co.copy() for v in loop_verts]
    center = sum(pts, Vector((0, 0, 0))) / len(pts)
    n_in = Vector((-side * 0.26, 0.965, 0.0)).normalized()

    ring1 = []
    ring2 = []
    for p in pts:
        rad = (p - center)
        # Ring 1: gentle eyelid skin turn-in (2.8mm deep, expanded +10% radially so inner lip NEVER nibbles upper iris!)
        p1 = p + n_in * 0.0028 + rad * 0.10
        # Ring 2: deeper smooth eyelid backing (5.2mm deep, strictly behind open Eye_L/R, in front of Blink-tucked Eye_L/R!)
        p2 = center + rad * 0.72 + n_in * 0.0052
        ring1.append(bm.verts.new(p1))
        ring2.append(bm.verts.new(p2))
    v_cap = bm.verts.new(center + n_in * 0.0056)

    n = len(loop_verts)
    for i in range(n):
        inext = (i + 1) % n
        for verts in (
            (loop_verts[i], loop_verts[inext], ring1[inext], ring1[i]),
            (ring1[i], ring1[inext], ring2[inext], ring2[i]),
            (ring2[i], ring2[inext], v_cap),
        ):
            try:
                f = bm.faces.new(verts)
                f.smooth = True
            except ValueError:
                pass


def build_anime_head_and_neck(col, mats):
    """Build commercial anime Head (grafted from verified CC0 VRoid Sendagaya_Shino head with true
    sculpted hollow eye sockets, upturned nose, delicate lips, integrated ears & silky custom normals!)
    + slender anatomical neck tucked cleanly into Choker_Band."""
    loaded = _load_graft_objects(["CC0_Head_Welded"])
    eye_loops_3d = {}  # Store exact L/R eye socket rim coordinates for socket-hugging eyes & lashes!

    if "CC0_Head_Welded" in loaded:
        src_obj = loaded["CC0_Head_Welded"]
        bm = bmesh.new()
        bm.from_mesh(src_obj.data)
        bpy.data.objects.remove(src_obj, do_unlink=True)

        # 1. Trim lower shoulder/collarbone flare ONLY below z=1.292 (strictly hidden INSIDE Choker_Band z=1.281..1.305!)
        # Leaves exposed neck above Choker_Ruffle (z>1.314) as ONE 100% seamless continuous CC0 mesh!
        del_faces = [f for f in bm.faces if f.calc_center_median().z < 1.292]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="VERTS")

        # 2. Exact X-symmetry recentering + gentle Starry cheek softening, silky upper lid & petite ear sculpt!
        for v in bm.verts:
            co = v.co
            co.x += 0.0003  # exact center symmetry
            # Soften & slightly plump cheeks/lower face (+4.8% width) to match Starry's sweet youthful Ref Front!
            cheek_w = _gauss(co.z, 1.376, 0.044) * _smoothstep(-0.005, -0.050, co.y)
            co.x *= 1.0 + 0.048 * cheek_w
            # Slightly soften chin tip rounding (+1.5mm wider soft cute anime V-chin)
            if co.z < 1.345 and co.y < -0.045:
                chin_soft = _smoothstep(1.345, 1.324, co.z)
                co.z += 0.0018 * chin_soft
            # Smooth broad relaxation of upper eyelid arch (-1.8mm) with ZERO localized pinch or iris nibble!
            if co.y < -0.050 and 1.420 < co.z < 1.452 and 0.018 < abs(co.x) < 0.068:
                lid_w = _gauss(abs(co.x) - 0.043, 0.0, 0.0165) * _gauss(co.z - 1.434, 0.0, 0.0095)
                co.z -= 0.0018 * lid_w
            # Gently tuck outer sculpted ear tips inward & deepen inner concha bowl for crisp anime Profile ear detail!
            if abs(co.x) > 0.080 and co.y > -0.025 and 1.370 < co.z < 1.465:
                tuck = _smoothstep(0.082, 0.104, abs(co.x)) * 0.0078
                co.x -= math.copysign(tuck, co.x)
                co.z -= 0.0045 * _smoothstep(0.081, 0.088, abs(co.x))
                concha = _gauss(co.y - 0.006, 0.0, 0.009) * _gauss(co.z - 1.403, 0.0, 0.010) * _smoothstep(0.080, 0.088, abs(co.x))
                co.x -= math.copysign(0.0022 * concha, co.x)
            # Taper ONLY the hidden bottom rim inside Choker_Band (z < 1.306) so upper exposed neck is 100% untouched & seamless!
            if co.z < 1.306 and co.y > -0.048:
                neck_t = _smoothstep(1.306, 1.290, co.z)
                dx = co.x
                dy = co.y - 0.0105
                r_now = math.hypot(dx, dy)
                if r_now > 1e-4:
                    r_tgt = min(r_now, 0.0290)
                    r_new = r_now * (1.0 - neck_t) + r_tgt * neck_t
                    co.x = dx * (r_new / r_now)
                    co.y = 0.0105 + dy * (r_new / r_now)

        # 3. Extract exact 24-vert Left & Right eye socket boundary loops BEFORE capping!
        for side, sname in ((1.0, "L"), (-1.0, "R")):
            loop_vs = _extract_ordered_boundary_loop(
                bm,
                lambda v, s=side: (v.co.x * s) > 0.015 and v.co.z > 1.390 and v.co.y < -0.040,
            )
            eye_loops_3d[sname] = [v.co.copy() for v in loop_vs]
            _cap_eye_socket_recessed(bm, loop_vs, side)

        # 4. Weld any near-duplicate seam verts cleanly (eliminates Freestyle duplicate-edge warnings!) + back-seam UVs
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        _assign_head_cylindrical_uvs(bm)

        head_obj = create_mesh_object(
            "Head_Mesh",
            bm,
            col,
            mat=mats["skin_face"],
            subsurf=1,
            render_subsurf=2,
            recalc_normals=False,
        )
    else:
        # Fallback to analytical procedural head if CC0 kit missing
        z_rings = [1.324 + (1.575 - 1.324) * (i / 41.0) for i in range(42)]
        n_theta = 72
        rings = [[eval_head_only(z, (j / n_theta) * 2.0 * math.pi - math.pi) for j in range(n_theta)] for z in z_rings]
        head_obj = build_lofted_mesh(
            "Head_Mesh", rings, col, mat=mats["skin_face"], closed_u=True, cap_start=True, cap_end=True,
            subsurf=1, render_subsurf=2,
            uv_fn=lambda i, j, pos, wrap: ((n_theta if wrap else j) / n_theta, max(0.0, min(1.0, (pos.z - 1.320) / 0.260))),
        )

    # Store exact extracted eye loops on head_obj custom property-free helper cache via module global
    _LAST_HEAD_DATA["head_obj"] = head_obj
    _LAST_HEAD_DATA["eye_loops"] = eye_loops_3d

    # Eliminate EEVEE shadow-terminator banding cleanly
    if hasattr(head_obj, "shadow_terminator_geometry_offset"):
        head_obj.shadow_terminator_geometry_offset = 0.25
    if hasattr(head_obj, "shadow_terminator_normal_offset"):
        head_obj.shadow_terminator_normal_offset = 0.15

    # Silky Genshin/anime custom normals via HIGH-RES smooth ellipsoid + POLYINTERP_LNORPROJ
    # Weighted 0.86 on cheeks/forehead/eyelid-cap, reduced on nose/lips, 0.0 on sculpted ears!
    vg = head_obj.vertex_groups.new(name="FaceSmoothNormals")
    for v in head_obj.data.vertices:
        co = v.co
        if co.y < -0.006 and 1.320 <= co.z <= 1.545 and abs(co.x) < 0.084:
            wz = _smoothstep(1.320, 1.342, co.z) * (1.0 - _smoothstep(1.505, 1.545, co.z))
            wy = _smoothstep(-0.006, -0.048, co.y)
            # Keep slight crisp relief on nose tip & delicate mouth crease while keeping cheeks 100% porcelain-smooth
            nose_rel = 1.0 - 0.30 * _gauss(co.x, 0.0, 0.008) * _gauss(co.z, 1.384, 0.008)
            lip_rel = 1.0 - 0.38 * _gauss(co.x, 0.0, 0.014) * _gauss(co.z, 1.356, 0.007)
            w = wz * wy * 0.86 * nose_rel * lip_rel
            if w > 0.01:
                vg.add([v.index], w, "REPLACE")

    # High-res 64x48 smooth ellipsoid proxy (reused cleanly for BOTH face normals AND subtle crown bang normal blending!)
    bm_p = bmesh.new()
    bmesh.ops.create_uvsphere(bm_p, u_segments=64, v_segments=48, radius=1.0)
    proxy = create_mesh_object("FaceNormalProxy", bm_p, col, mat=None, subsurf=0)
    proxy.location = Vector((0.0, -0.008, 1.428))
    proxy.scale = Vector((0.095, 0.100, 0.128))
    proxy.hide_render = True
    proxy.hide_viewport = True
    _LAST_HEAD_DATA["normal_proxy"] = proxy

    dt = head_obj.modifiers.new("AnimeFaceNormals", "DATA_TRANSFER")
    dt.object = proxy
    dt.use_loop_data = True
    dt.data_types_loops = {"CUSTOM_NORMAL"}
    dt.loop_mapping = "POLYINTERP_LNORPROJ"
    dt.vertex_group = "FaceSmoothNormals"
    dt.mix_factor = 0.84

    # Slender anatomical lower neck stopping cleanly INSIDE Choker_Band (z_max=1.300 -> ZERO visible step above choker!)
    z_neck = [1.235, 1.246, 1.260, 1.274, 1.288, 1.300]
    n_seg_neck = 32
    n_rings = []
    for z in z_neck:
        t = (z - 1.235) / (1.330 - 1.235)
        flare = (1.0 - _smoothstep(0.0, 0.42, t)) ** 1.55
        waist_n = 1.0 - 0.04 * math.sin(t * math.pi)
        rx = (0.0302 * waist_n) + 0.0175 * flare
        ry = (0.0308 * waist_n) + 0.0145 * flare
        cy = 0.0105 - 0.0075 * (1.0 - t)
        ring = []
        for j in range(n_seg_neck):
            alpha = (j / n_seg_neck) * 2.0 * math.pi - math.pi
            s, c = math.sin(alpha), math.cos(alpha)
            scm = 0.0011 * _gauss(abs(alpha) - 0.65, 0.0, 0.32) * (1.0 - t * 0.6)
            hollow = -0.0016 * _gauss(alpha, 0.0, 0.35) * flare
            ring.append(Vector(((rx + scm) * s, cy - (ry + hollow) * c, z)))
        n_rings.append(ring)

    neck_obj = build_lofted_mesh(
        "Neck_Mesh",
        n_rings,
        col,
        mat=mats["skin_body"],
        closed_u=True,
        cap_start=False,
        cap_end=True,
        subsurf=0,
    )
    return head_obj, neck_obj


# Internal per-build cache connecting head geometry to socket-fitted features & flush hairpins
_LAST_HEAD_DATA = {}


def build_ears(col, mats):
    """When CC0_Head_Welded is grafted, sculpted anime ears are ALREADY seamlessly welded onto Head_Mesh
    (zero floating ear seams!). Returns [] in CC0 mode or procedural sculpted ears in fallback mode."""
    if _LAST_HEAD_DATA.get("eye_loops"):
        return []
    # Fallback procedural sculpted ears if CC0 kit not loaded
    objs = []
    ear_mat = mats.get("skin_ear", mats["skin_face"])
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        n_u, n_v = 16, 8
        grid = []
        for iu in range(n_u):
            t = iu / (n_u - 1)
            ang = math.radians(108.0 - 232.0 * t)
            r_outer = 0.022 * (0.76 + 0.30 * math.sin(t * math.pi))
            ring = []
            for iv in range(n_v):
                s = iv / (n_v - 1)
                rad = r_outer * (0.14 + 0.86 * s)
                ly = math.cos(ang) * rad * 0.78
                lz = math.sin(ang) * rad * 1.15
                cup = 0.0038 * _gauss(s, 0.88, 0.14) - 0.0032 * math.exp(-((s / 0.35) ** 2))
                lx = side * (0.084 + 0.008 * s + cup)
                ring.append(bm.verts.new(Vector((lx, 0.008 + ly + 0.006 * s, 1.402 + lz))))
            grid.append(ring)
        for iu in range(n_u - 1):
            for iv in range(n_v - 1):
                f = bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
                f.smooth = True
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.5)
        ear = create_mesh_object(f"Ear_{sname}", bm, col, mat=ear_mat, subsurf=1)
        sol = ear.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = 0.0042
        objs.append(ear)
    return objs


def _make_head_bvh(head_obj):
    bm = bmesh.new()
    bm.from_mesh(head_obj.data)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def _project_to_head(bvh, x, z, offset_front=0.0014):
    """Exact ray/nearest-point projection onto sculpted CC0 Head_Mesh front surface!"""
    ray_o = Vector((x, -0.22, z))
    ray_d = Vector((0.0, 1.0, 0.0))
    loc, norm, _, _ = bvh.ray_cast(ray_o, ray_d)
    if loc is not None and norm is not None:
        if norm.y > 0:
            norm = -norm
        return loc + norm.normalized() * offset_front, norm.normalized()
    loc, norm, _, _ = bvh.find_nearest(Vector((x, -0.095, z)))
    if loc is not None and norm is not None:
        if norm.y > 0:
            norm = -norm
        return loc + norm.normalized() * offset_front, norm.normalized()
    return Vector((x, -0.095 - offset_front, z)), Vector((0.0, -1.0, 0.0))


def _get_or_make_fallback_cornea_mat():
    """Crystal-clear glossy cornea fallback when materials_render hasn't added eye_cornea yet."""
    mat = bpy.data.materials.get("Mat_Eye_Cornea_Fallback")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("Mat_Eye_Cornea_Fallback")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _split_eye_loop_upper_lower(loop_pts, side):
    """Split closed 24-vert eye socket loop into cleanly sorted upper lid & lower lid curves
    (running strictly from inner tear-duct corner -> outer corner)."""
    # Inner corner = minimum x*side; outer corner = maximum x*side
    i_in = min(range(len(loop_pts)), key=lambda i: loop_pts[i].x * side)
    i_out = max(range(len(loop_pts)), key=lambda i: loop_pts[i].x * side)
    n = len(loop_pts)
    # Trace both paths from i_in to i_out
    path_a = []
    idx = i_in
    while True:
        path_a.append(loop_pts[idx])
        if idx == i_out:
            break
        idx = (idx + 1) % n
    path_b = []
    idx = i_in
    while True:
        path_b.append(loop_pts[idx])
        if idx == i_out:
            break
        idx = (idx - 1) % n
    avg_za = sum(p.z for p in path_a) / len(path_a)
    avg_zb = sum(p.z for p in path_b) / len(path_b)
    if avg_za >= avg_zb:
        return path_a, path_b
    return path_b, path_a


def build_anime_eyes_and_face_features(col, mats):
    """Build genuine 3D recessed anime eyes nested BEHIND CC0_Head_Welded's sculpted hollow eye sockets
    (ZERO sticker box borders!), concave iris dish + glossy convex cornea, exact socket-hugging plush
    multi-spike feathered 3D eyelashes, delicate crease & eyebrows, continuous delicate smile line,
    and grafted CC0 Mouth_Interior backing!"""
    objs = []
    head_obj = _LAST_HEAD_DATA.get("head_obj")
    eye_loops = _LAST_HEAD_DATA.get("eye_loops", {})
    bvh = _make_head_bvh(head_obj) if head_obj else None

    cornea_mat = mats.get("eye_cornea") or _get_or_make_fallback_cornea_mat()
    mouth_int_mat = mats.get("mouth_interior", mats["mouth_line"])

    for side, sname in ((1.0, "L"), (-1.0, "R")):
        raw_loop = eye_loops.get(sname, [])
        if raw_loop:
            upper_raw, lower_raw = _split_eye_loop_upper_lower(raw_loop, side)
            upper_pts = catmull_rom_sample(upper_raw, 22)
            lower_pts = catmull_rom_sample(lower_raw, 18)
            xs = [p.x for p in raw_loop]
            zs = [p.z for p in raw_loop]
            xc = 0.5 * (min(xs) + max(xs))
            zc = 0.5 * (min(zs) + max(zs))
            hw_sock = 0.5 * (max(xs) - min(xs))
            hh_sock = 0.5 * (max(zs) - min(zs))
            p_in = upper_pts[0]
            p_out = upper_pts[-1]
            # Exact eye socket tangent plane (curved smoothly from medial nose side to lateral temple!)
            # Front normal of eye opening tilts outward slightly along side*X
            y_in = p_in.y
            y_out = p_out.y
            y_mid = 0.5 * (y_in + y_out)
        else:
            xc, zc = side * 0.043, 1.420
            hw_sock, hh_sock = 0.0185, 0.0145
            y_in, y_out, y_mid = -0.078, -0.063, -0.071
            upper_pts = [Vector((xc + side * (-1 + 2 * i / 21) * hw_sock, y_mid, zc + hh_sock * math.sin(i / 21 * math.pi))) for i in range(22)]
            lower_pts = [Vector((xc + side * (-1 + 2 * i / 17) * hw_sock, y_mid, zc - hh_sock * math.sin(i / 17 * math.pi))) for i in range(18)]

        def eval_eye_plane(su_raw, sv_raw):
            """Map normalized eye coords (su, sv in [-1.24, +1.24]) onto curved recessed eyeball surface
            sitting BEHIND the hollow CC0 eyelid opening!"""
            t_u = 0.5 * (su_raw + 1.0)  # 0 at inner corner -> 1 at outer corner
            x = xc + side * su_raw * hw_sock
            z = zc + sv_raw * hh_sock
            # Match exact natural skull curvature across eye width (medial deeper front -> lateral curves back)
            y_rim = y_in * (1.0 - t_u) + y_out * t_u - 0.0022 * max(0.0, 1.0 - su_raw * su_raw)
            # Curve eyeball back smoothly toward edges so its 24% hidden overhang never clips front skin!
            y_curve = 0.0055 * (su_raw * su_raw * 0.55 + sv_raw * sv_raw * 0.45)
            return Vector((x, y_rim + y_curve, z))

        # --- 1. RECESSED 3D EYEBALL WITH CONCAVE IRIS DISH (Eye_L / Eye_R) ---
        # Mesh extends 25% past the hollow eyelid opening on all sides so edges are 100% hidden behind skin!
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        nu, nv = 16, 14
        grid = []
        over_u, over_v = 1.26, 1.28
        for iv in range(nv):
            vf_m = iv / (nv - 1)
            sv_raw = (vf_m * 2.0 - 1.0) * over_v
            # Exact iris aperture zoom: top socket (+0.92) -> v=0.85 (tucked under upper lash, ZERO startled white gap!),
            # bottom socket (-0.92) -> v=0.09 (golden crescent resting gently on lower lid!), horizontal ~72% iris fill!
            v_tex = max(0.01, min(0.99, 0.47 + sv_raw / 2.42))
            row = []
            for iu in range(nu):
                uf_m = iu / (nu - 1)
                su_raw = (uf_m * 2.0 - 1.0) * over_u
                u_tex_local = max(0.01, min(0.99, 0.50 + su_raw / 2.12))
                base_p = eval_eye_plane(su_raw, sv_raw)
                # Clean 1.4mm socket recess + smooth 1.4mm concave iris bowl (zero eyelid inner-lip nibble on upper iris!)
                r_iris = math.hypot(su_raw / 0.72, (sv_raw + 0.04) / 0.84)
                iris_dish = 0.0014 * max(0.0, 1.0 - r_iris * r_iris) ** 1.3
                p = Vector((base_p.x, base_p.y + 0.0014 + iris_dish, base_p.z))
                row.append((bm.verts.new(p), u_tex_local, v_tex))
            grid.append(row)

        for iv in range(nv - 1):
            for iu in range(nu - 1):
                v00, u0, va = grid[iv][iu]
                v10, u1, _ = grid[iv][iu + 1]
                v11, _, vb = grid[iv + 1][iu + 1]
                v01, _, _ = grid[iv + 1][iu]
                # Exact UV contract: u=0 viewer-left (-X) -> u=1 viewer-right (+X) on BOTH eyes!
                uu0 = u0 if side > 0 else (1.0 - u0)
                uu1 = u1 if side > 0 else (1.0 - u1)
                if side > 0:
                    f = bm.faces.new((v00, v10, v11, v01))
                    for lp, uv_val in zip(f.loops, ((uu0, va), (uu1, va), (uu1, vb), (uu0, vb))):
                        lp[uv_layer].uv = uv_val
                else:
                    f = bm.faces.new((v00, v01, v11, v10))
                    for lp, uv_val in zip(f.loops, ((uu0, va), (uu0, vb), (uu1, vb), (uu1, va))):
                        lp[uv_layer].uv = uv_val
                f.smooth = True
        objs.append(create_mesh_object(f"Eye_{sname}", bm, col, mat=mats["eye_iris"], subsurf=0))

        # --- 2. GLOSSY CONVEX 3D CORNEAL DOME (Eye_Cornea_L / R — tucked completely behind skin rim!) ---
        bm_cor = bmesh.new()
        uv_cor = bm_cor.loops.layers.uv.new("UVMap")
        c_grid = []
        nu_c, nv_c = 12, 10
        for iv in range(nv_c):
            vf_m = iv / (nv_c - 1)
            sv_raw = (vf_m * 2.0 - 1.0) * 1.15
            v_tex = max(0.01, min(0.99, 0.5 + sv_raw / 2.08))
            row = []
            for iu in range(nu_c):
                uf_m = iu / (nu_c - 1)
                su_raw = (uf_m * 2.0 - 1.0) * 1.15
                u_tex_local = max(0.01, min(0.99, 0.5 + su_raw / 2.04))
                base_p = eval_eye_plane(su_raw, sv_raw)
                # Gently convex dome peaking +1.0mm in front of iris dish, edges tucked cleanly behind eyelid rim!
                dome = 0.0012 * max(0.0, 1.0 - (su_raw * su_raw + sv_raw * sv_raw) * 0.55)
                p = Vector((base_p.x, base_p.y + 0.0011 - dome, base_p.z))
                row.append((bm_cor.verts.new(p), u_tex_local, v_tex))
            c_grid.append(row)
        for iv in range(nv_c - 1):
            for iu in range(nu_c - 1):
                v00, u0, va = c_grid[iv][iu]
                v10, u1, _ = c_grid[iv][iu + 1]
                v11, _, vb = c_grid[iv + 1][iu + 1]
                v01, _, _ = c_grid[iv + 1][iu]
                uu0 = u0 if side > 0 else (1.0 - u0)
                uu1 = u1 if side > 0 else (1.0 - u1)
                if side > 0:
                    f = bm_cor.faces.new((v00, v10, v11, v01))
                    for lp, uv_val in zip(f.loops, ((uu0, va), (uu1, va), (uu1, vb), (uu0, vb))):
                        lp[uv_cor].uv = uv_val
                else:
                    f = bm_cor.faces.new((v00, v01, v11, v10))
                    for lp, uv_val in zip(f.loops, ((uu0, va), (uu0, vb), (uu1, vb), (uu1, va))):
                        lp[uv_cor].uv = uv_val
                f.smooth = True
        cornea_obj = create_mesh_object(f"Eye_Cornea_{sname}", bm_cor, col, mat=cornea_mat, subsurf=0)
        if hasattr(cornea_obj, "visible_shadow"):
            cornea_obj.visible_shadow = False
        objs.append(cornea_obj)

        # --- 3. EXACT SOCKET-HUGGING PLUSH FEATHERED 3D UPPER EYELASHES (Eyelash_Upper_L / R) ---
        bm_l = bmesh.new()
        uv_l = bm_l.loops.layers.uv.new("UVMap")
        n_l = len(upper_pts)
        # Extend outer wing gracefully past outer socket corner
        p_out_end = upper_pts[-1]
        p_out_prev = upper_pts[-2]
        wing_dir = (p_out_end - p_out_prev)
        wing_dir.z = max(wing_dir.z, 0.001)
        wing_dir = Vector((side * 0.0042, 0.0012, 0.0016))
        ext_upper = list(upper_pts) + [p_out_end + wing_dir * 0.55, p_out_end + wing_dir]
        n_ext = len(ext_upper)

        lash_in, lash_mid, lash_out = [], [], []
        for i, p_rim in enumerate(ext_upper):
            t = i / (n_ext - 1)
            # Outward eye-surface normal at this eyelid point
            n_out = Vector((side * (0.12 + 0.36 * t), -0.94, 0.08)).normalized()
            # Lush plush dark-chocolate velvet arch: graceful inner tear duct -> fuller rich mid-outer arch -> crisp tapered wing!
            thick = 0.0049 * (math.sin(min(1.0, t) * math.pi) ** 0.44) * (0.68 + 0.58 * t)
            if t > 0.86:
                thick *= max(0.18, 1.0 - (t - 0.86) / 0.16)
            # Curl gracefully forward-outward (+2.5mm) so Profile view has gorgeous feminine lash silhouette!
            curl_f = 0.0014 + 0.0025 * (math.sin(t * math.pi) ** 0.7)
            # Gently overlap 1.0mm down over top rim of eye socket for sweet, relaxed anime expression!
            p_b = p_rim + n_out * 0.0005 - Vector((0, 0, 0.0011 * math.sin(min(1.0, t) * math.pi)))
            p_m = p_b + n_out * (curl_f + 0.0014) + Vector((0, 0, thick * 0.48))
            p_t = p_b + n_out * (curl_f * 0.72) + Vector((0, 0, thick))
            lash_in.append(bm_l.verts.new(p_b))
            lash_mid.append(bm_l.verts.new(p_m))
            lash_out.append(bm_l.verts.new(p_t))

        for i in range(n_ext - 1):
            u0, u1 = i / (n_ext - 1), (i + 1) / (n_ext - 1)
            for ra, rb, va, vb in ((lash_in, lash_mid, 0.0, 0.5), (lash_mid, lash_out, 0.5, 1.0)):
                verts = (ra[i], ra[i + 1], rb[i + 1], rb[i]) if side > 0 else (ra[i], rb[i], rb[i + 1], ra[i + 1])
                try:
                    f = bm_l.faces.new(verts)
                    f.smooth = True
                    for lp, uv_val in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                        lp[uv_l].uv = uv_val
                except ValueError:
                    pass

        # Add 3 crisp sculpted feathered anime outer eyelash spikes fanning smoothly off the outer upper rim!
        spike_indices = [
            (n_l - 2, Vector((side * 0.0058, -0.0018, 0.0032)), 0.0011),
            (n_l - 4, Vector((side * 0.0048, -0.0022, 0.0040)), 0.0010),
            (n_l - 1, Vector((side * 0.0046, -0.0012, 0.0010)), 0.00085),
        ]
        for idx_s, tip_vec, hw_s in spike_indices:
            pb = upper_pts[idx_s] + Vector((side * 0.0006, -0.0016, 0.0006))
            vb0 = bm_l.verts.new(pb - Vector((0, 0, hw_s)))
            vb1 = bm_l.verts.new(pb + Vector((0, 0, hw_s)))
            pm = pb + tip_vec * 0.56
            vm0 = bm_l.verts.new(pm - Vector((0, 0, hw_s * 0.42)))
            vm1 = bm_l.verts.new(pm + Vector((0, 0, hw_s * 0.42)))
            vt = bm_l.verts.new(pb + tip_vec)
            for verts in (
                (vb0, vm0, vm1, vb1) if side > 0 else (vb0, vb1, vm1, vm0),
                (vm0, vt, vm1) if side > 0 else (vm0, vm1, vt),
            ):
                try:
                    f = bm_l.faces.new(verts)
                    f.smooth = True
                    for lp in f.loops:
                        lp[uv_l].uv = (0.9, 0.8)
                except ValueError:
                    pass

        lash_obj = create_mesh_object(f"Eyelash_Upper_{sname}", bm_l, col, mat=mats["eyelash"], subsurf=0)
        sol = lash_obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = 0.0014
        sol.offset = 0.0
        objs.append(lash_obj)

        # --- 4. DELICATE SOCKET-HUGGING LOWER EYELASH RIM (Eyelash_Lower_L / R) ---
        bm_lo = bmesh.new()
        uv_lo = bm_lo.loops.layers.uv.new("UVMap")
        lo_sub = lower_pts[3:]  # hugs lower-mid to outer corner softly like ref_head_front
        lo_a, lo_b = [], []
        for i, p_rim in enumerate(lo_sub):
            t = i / max(1, len(lo_sub) - 1)
            n_out = Vector((side * (0.14 + 0.34 * t), -0.94, -0.05)).normalized()
            th = 0.00095 * (math.sin(t * math.pi) ** 0.6) * (0.65 + 0.55 * t)
            p1 = p_rim + n_out * 0.0007
            p2 = p1 - Vector((0, 0, th))
            lo_a.append(bm_lo.verts.new(p1))
            lo_b.append(bm_lo.verts.new(p2))
        for i in range(len(lo_sub) - 1):
            u0, u1 = i / (len(lo_sub) - 1), (i + 1) / (len(lo_sub) - 1)
            verts = (lo_a[i], lo_a[i + 1], lo_b[i + 1], lo_b[i]) if side > 0 else (lo_a[i], lo_b[i], lo_b[i + 1], lo_a[i + 1])
            f = bm_lo.faces.new(verts)
            f.smooth = True
            for lp, uv_val in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
                lp[uv_lo].uv = uv_val
        objs.append(create_mesh_object(f"Eyelash_Lower_{sname}", bm_lo, col, mat=mats["eyelash"], subsurf=0))

        # --- 5. RAZOR-FINE DOUBLE EYELID CREASE PROJECTED FLUSH ON HEAD_MESH (Eyelid_Crease_L / R) ---
        bm_c = bmesh.new()
        uv_c = bm_c.loops.layers.uv.new("UVMap")
        ca, cb = [], []
        crease_sub = upper_pts[2:-1]
        for i, p_rim in enumerate(crease_sub):
            t = i / max(1, len(crease_sub) - 1)
            z_cr = p_rim.z + 0.0046 + 0.0022 * math.sin(t * math.pi)
            th = 0.00068 * (math.sin(t * math.pi) ** 0.6)
            if bvh:
                p1, _ = _project_to_head(bvh, p_rim.x, z_cr, offset_front=0.0010)
                p2, _ = _project_to_head(bvh, p_rim.x, z_cr + th, offset_front=0.0010)
            else:
                p1 = Vector((p_rim.x, p_rim.y - 0.0012, z_cr))
                p2 = Vector((p_rim.x, p_rim.y - 0.0012, z_cr + th))
            ca.append(bm_c.verts.new(p1))
            cb.append(bm_c.verts.new(p2))
        for i in range(len(crease_sub) - 1):
            u0, u1 = i / (len(crease_sub) - 1), (i + 1) / (len(crease_sub) - 1)
            verts = (ca[i], ca[i + 1], cb[i + 1], cb[i]) if side > 0 else (ca[i], cb[i], cb[i + 1], ca[i + 1])
            f = bm_c.faces.new(verts)
            f.smooth = True
            for lp, uv_val in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
                lp[uv_c].uv = uv_val
        objs.append(create_mesh_object(f"Eyelid_Crease_{sname}", bm_c, col, mat=mats["eyelash"], subsurf=0))

        # --- 6. DELICATE TAPERED ARCHED ANIME EYEBROWS PROJECTED FLUSH ON FOREHEAD (Eyebrow_L / R) ---
        bm_eb = bmesh.new()
        uv_eb = bm_eb.loops.layers.uv.new("UVMap")
        eba, ebb = [], []
        n_eb = 16
        for i in range(n_eb):
            t = i / (n_eb - 1)
            x_p = side * (0.0175 + 0.0435 * t)
            z_p = 1.4515 + 0.0048 * math.sin(t * math.pi * 0.88) - 0.0018 * (t ** 1.6)
            th = 0.0020 * (math.sin(t * math.pi) ** 0.52) * (1.15 - 0.45 * t)
            if bvh:
                p1, _ = _project_to_head(bvh, x_p, z_p, offset_front=0.0013)
                p2, _ = _project_to_head(bvh, x_p, z_p + th, offset_front=0.0013)
            else:
                p1 = Vector((x_p, -0.095, z_p))
                p2 = Vector((x_p, -0.095, z_p + th))
            eba.append(bm_eb.verts.new(p1))
            ebb.append(bm_eb.verts.new(p2))
        for i in range(n_eb - 1):
            u0, u1 = i / (n_eb - 1), (i + 1) / (n_eb - 1)
            verts = (eba[i], eba[i + 1], ebb[i + 1], ebb[i]) if side > 0 else (eba[i], ebb[i], ebb[i + 1], eba[i + 1])
            f = bm_eb.faces.new(verts)
            f.smooth = True
            for lp, uv_val in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
                lp[uv_eb].uv = uv_val
        objs.append(create_mesh_object(f"Eyebrow_{sname}", bm_eb, col, mat=mats["eyebrow"], subsurf=0))

    # --- 7. CONTINUOUS ULTRA-DELICATE ANIME SMILE LINE PROJECTED FLUSH ON SCULPTED CC0 LIP CREASE ---
    bm_m = bmesh.new()
    uv_m = bm_m.loops.layers.uv.new("UVMap")
    ma, mb = [], []
    n_m = 21
    for i in range(n_m):
        t = i / (n_m - 1)
        u = t * 2.0 - 1.0
        x_p = u * 0.0142
        # Matches CC0_Head_Welded sculpted lip seam (z=1.3546 center -> 1.3571 corners!)
        z_p = 1.3548 + 0.0024 * (u * u) + 0.0004 * (u ** 4)
        edge_env = math.cos(u * math.pi * 0.5) ** 0.50
        mid_delicate = 0.65 + 0.35 * (1.0 - math.exp(-((u / 0.52) ** 2)))
        th = 0.00105 * edge_env * mid_delicate
        if bvh:
            p1, _ = _project_to_head(bvh, x_p, z_p + th * 0.5, offset_front=0.0012)
            p2, _ = _project_to_head(bvh, x_p, z_p - th * 0.5, offset_front=0.0012)
        else:
            p1 = Vector((x_p, -0.093, z_p + th * 0.5))
            p2 = Vector((x_p, -0.093, z_p - th * 0.5))
        ma.append(bm_m.verts.new(p1))
        mb.append(bm_m.verts.new(p2))
    for i in range(n_m - 1):
        u0, u1 = i / (n_m - 1), (i + 1) / (n_m - 1)
        f = bm_m.faces.new((ma[i], ma[i + 1], mb[i + 1], mb[i]))
        f.smooth = True
        for lp, uv_val in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
            lp[uv_m].uv = uv_val
    objs.append(create_mesh_object("Mouth_Smile", bm_m, col, mat=mats["mouth_line"], subsurf=0))

    # --- 8. GRAFTED CC0 MOUTH INTERIOR BACKING (tucked cleanly behind closed Basis lips -> revealed on Mouth_Open!) ---
    loaded_m = _load_graft_objects(["CC0_Mouth_Interior"])
    if "CC0_Mouth_Interior" in loaded_m:
        src_m = loaded_m["CC0_Mouth_Interior"]
        bm_mi = bmesh.new()
        bm_mi.from_mesh(src_m.data)
        bpy.data.objects.remove(src_m, do_unlink=True)
        uv_mi = bm_mi.loops.layers.uv.get("UVMap") or bm_mi.loops.layers.uv.new("UVMap")
        for v in bm_mi.verts:
            # Recenter X & tuck 2.4mm back inside mouth cavity so zero poke-through on closed smile!
            v.co.x += 0.0003
            v.co.y += 0.0024
        for f in bm_mi.faces:
            f.smooth = True
            for lp in f.loops:
                co = lp.vert.co
                lp[uv_mi].uv = (
                    max(0.0, min(1.0, 0.5 + co.x / 0.044)),
                    max(0.0, min(1.0, (co.z - 1.345) / 0.032)),
                )
        objs.append(create_mesh_object("Mouth_Interior", bm_mi, col, mat=mouth_int_mat, subsurf=0))
    else:
        bm_mi = bmesh.new()
        uv_mi = bm_mi.loops.layers.uv.new("UVMap")
        bmesh.ops.create_icosphere(bm_mi, subdivisions=2, radius=0.008, matrix=Matrix.Translation(Vector((0, -0.088, 1.355))) @ Matrix.Diagonal((1.3, 0.5, 0.45, 1.0)))
        for f in bm_mi.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_mi].uv = (0.5, 0.5)
        objs.append(create_mesh_object("Mouth_Interior", bm_mi, col, mat=mouth_int_mat, subsurf=0))

    return objs


def build_choker_collar(col, mats):
    """Build Starry's delicate gothic velvet choker + pleated dark-lace top ruffle + crisp Victorian
    double-triangle sheer lace collar bib + beveled 4-point gold star clasp (hugging clavicle cleanly!)."""
    objs = []
    lace_mat = mats.get("lace_dark_trim", mats["lace_dark"])

    # 1. Snug dark gothic velvet neckband hugging neck & concealing head/neck transition cleanly (z=1.281..1.305)
    z_band = [1.281, 1.288, 1.296, 1.305]
    n_t = 36
    rings = []
    for iz, z in enumerate(z_band):
        t_n = (z - 1.235) / (1.330 - 1.235)
        flare = (1.0 - _smoothstep(0.0, 0.42, t_n)) ** 1.55
        waist_n = 1.0 - 0.04 * math.sin(t_n * math.pi)
        rx = 0.0308 * waist_n + 0.0175 * flare + 0.0024
        ry = 0.0315 * waist_n + 0.0145 * flare + 0.0024
        cy = 0.0105 - 0.0075 * (1.0 - t_n)
        ring = []
        for j in range(n_t):
            alpha = (j / n_t) * 2.0 * math.pi - math.pi
            ring.append(Vector((rx * math.sin(alpha), cy - ry * math.cos(alpha), z)))
        rings.append(ring)
    choker = build_lofted_mesh(
        "Choker_Band",
        rings,
        col,
        mat=mats["indigo_solid"],
        closed_u=True,
        subsurf=0,
        uv_u_scale=2.0,
        uv_v_scale=1.0,
    )
    sol = choker.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0018
    objs.append(choker)

    # 2. Delicate pleated dark gothic lace top ruffle (v=1 attached bottom -> v=0 scalloped picot top!)
    z_ruf = [1.303, 1.309, 1.315]
    ruf_rings = []
    for iz, z in enumerate(z_ruf):
        s_r = iz / 2.0
        t_n = (z - 1.235) / (1.330 - 1.235)
        flare = (1.0 - _smoothstep(0.0, 0.42, t_n)) ** 1.55
        waist_n = 1.0 - 0.04 * math.sin(t_n * math.pi)
        rx = 0.0308 * waist_n + 0.0175 * flare + 0.0028 + 0.0038 * s_r
        ry = 0.0315 * waist_n + 0.0145 * flare + 0.0028 + 0.0038 * s_r
        cy = 0.0105 - 0.0075 * (1.0 - t_n)
        ring = []
        for j in range(n_t):
            alpha = (j / n_t) * 2.0 * math.pi - math.pi
            pleat = (0.0018 * math.sin(alpha * 18.0) + 0.0006 * math.cos(alpha * 36.0)) * (s_r ** 1.2)
            ring.append(Vector(((rx + pleat) * math.sin(alpha), cy - (ry + pleat) * math.cos(alpha), z + 0.0013 * math.sin(alpha * 18.0) * s_r)))
        ruf_rings.append(ring)
    ruffle = build_lofted_mesh(
        "Choker_Ruffle",
        ruf_rings,
        col,
        mat=lace_mat,
        closed_u=True,
        subsurf=0,
        uv_u_scale=4.0,
        uv_v_scale=1.0,
        flip_v=True,
    )
    sol_r = ruffle.modifiers.new("Solidify", "SOLIDIFY")
    sol_r.thickness = 0.0010
    objs.append(ruffle)

    # 3. Sharp Victorian Pointed Double-Triangle Lace Collar Bib hugging upper clavicle snugly!
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        nu_b, nv_b = 9, 6
        grid = []
        for iv in range(nv_b):
            s_v = iv / (nv_b - 1)  # 0=top attached edge (v=1), 1=bottom lace point (v=0)
            row = []
            for iu in range(nu_b):
                s_u = iu / (nu_b - 1)
                point_depth = max(0.010, 0.034 * (1.0 - abs(s_u - 0.45) / 0.55) ** 1.15)
                ang_c = side * (0.08 + 1.08 * s_u)
                # Tightly hugs upper clavicle curve (y ~ -0.031..-0.044, zero forward overhang in Profile!)
                r_base = 0.036 + 0.0115 * (s_v ** 1.15)
                x = r_base * math.sin(ang_c)
                y = 0.004 - r_base * math.cos(ang_c)
                z = 1.283 - 0.003 * s_u - point_depth * s_v
                if s_v > 0.65:
                    sc = 0.0014 * math.sin(s_u * math.pi * 6.0) * ((s_v - 0.65) / 0.35)
                    z -= sc
                row.append((bm.verts.new(Vector((x, y, z))), s_u * 1.5, 1.0 - s_v))
            grid.append(row)

        for iv in range(nv_b - 1):
            for iu in range(nu_b - 1):
                v00, u0, va = grid[iv][iu]
                v10, u1, _ = grid[iv][iu + 1]
                v11, _, vb = grid[iv + 1][iu + 1]
                v01, _, _ = grid[iv + 1][iu]
                verts = (v00, v10, v11, v01) if side > 0 else (v00, v01, v11, v10)
                uvs = ((u0, va), (u1, va), (u1, vb), (u0, vb)) if side > 0 else ((u0, va), (u0, vb), (u1, vb), (u1, va))
                f = bm.faces.new(verts)
                f.smooth = True
                for lp, uv_val in zip(f.loops, uvs):
                    lp[uv_layer].uv = uv_val

        bib = create_mesh_object(f"Choker_Bib_{sname}", bm, col, mat=lace_mat, subsurf=0)
        sol_b = bib.modifiers.new("Solidify", "SOLIDIFY")
        sol_b.thickness = 0.0013
        objs.append(bib)

    # 4. Gleaming beveled 4-point gold diamond star clasp at throat center
    objs.append(
        build_star_charm(
            "Choker_Star",
            center=(0.0, -0.0325, 1.292),
            col=col,
            mat=mats["gold_accent"],
            radius=0.0076,
            inner_ratio=0.40,
            thickness=0.0032,
            points=4,
        )
    )
    return objs


def _add_crown_normal_blend(obj, proxy, mix=0.32):
    """Subtle commercial-anime crown normal blending so the angel-ring specular halo glides
    smoothly across overlapping bangs and scalp dome instead of breaking into choppy stripes!"""
    if proxy is None:
        return
    dt = obj.modifiers.new("CrownHairNormals", "DATA_TRANSFER")
    dt.object = proxy
    dt.use_loop_data = True
    dt.data_types_loops = {"CUSTOM_NORMAL"}
    dt.loop_mapping = "POLYINTERP_LNORPROJ"
    dt.mix_factor = mix


def build_hair_system(col, mats):
    """Build commercial anime figure hair system:
    - ONE continuous silky plump rounded crown dome peaking smoothly at z=1.602 (ZERO UFO saucer!)
    - Lush curved overlapping anime curtain bangs with soft rounded shoulders & curved feathered tips (ZERO shark teeth!)
    - Playful S-curl cheek & collarbone framing locks leaving sculpted CC0 ears 100% visible in Profile
    - Seamless silky back waterfall mantle with tucked roots breaking into flowing tapered S-waves
    - Plump cohesive high twin-tails with floating wispy S-curl tendrils
    - Pinched-fabric double satin bows with lavender/gold stripe UVs, arched star streamers & BVH flush-mounted star hairpins!"""
    objs = []
    head_c = Vector((0.0, 0.006, 1.462))
    normal_proxy = _LAST_HEAD_DATA.get("normal_proxy")

    # --- 0. SINGLE CONTINUOUS SILKY PLUMP CROWN DOME WITH SUBTLE PARTING (ZERO UFO SAUCER!) ---
    # Unified monotonic C2 parametric anime hair dome from z=1.398 up to apex z=1.602!
    dome_rx_knots = [
        (1.398, 0.092),
        (1.430, 0.096),
        (1.465, 0.101),
        (1.500, 0.103),
        (1.532, 0.098),
        (1.558, 0.086),
        (1.576, 0.068),
        (1.589, 0.046),
        (1.597, 0.024),
        (1.602, 0.002),
    ]
    dome_yf_knots = [
        (1.398, -0.072),
        (1.440, -0.082),
        (1.480, -0.098),
        (1.518, -0.108),
        (1.548, -0.098),
        (1.572, -0.078),
        (1.588, -0.048),
        (1.597, -0.020),
        (1.602,  0.008),
    ]
    dome_yb_knots = [
        (1.398,  0.114),
        (1.438,  0.118),
        (1.482,  0.122),
        (1.522,  0.118),
        (1.554,  0.104),
        (1.576,  0.082),
        (1.590,  0.056),
        (1.598,  0.030),
        (1.602,  0.008),
    ]
    z_cap = [1.398, 1.418, 1.440, 1.464, 1.488, 1.512, 1.534, 1.552, 1.568, 1.580, 1.590, 1.5965, 1.6015]
    n_t = 38
    cap_rings = []
    for z in z_cap:
        rx = _interp_curve(dome_rx_knots, z)
        yf = _interp_curve(dome_yf_knots, z)
        yb = _interp_curve(dome_yb_knots, z)
        cy = 0.5 * (yf + yb)
        ry_f = max(0.001, cy - yf)
        ry_b = max(0.001, yb - cy)
        ring = []
        for j in range(n_t):
            alpha = (j / n_t) * 2.0 * math.pi - math.pi  # seam at back center
            c = math.cos(alpha)
            s = math.sin(alpha)
            px = rx * s
            py = (cy - ry_f * (c ** 0.96)) if c >= 0.0 else (cy + ry_b * ((-c) ** 0.96))
            pz = z

            # Smoothly tuck front forehead rim under bangs (c > 0.18, z < 1.515)
            if c > 0.18 and z < 1.515:
                tuck = _smoothstep(1.515, 1.462, z) * _smoothstep(0.18, 0.58, c)
                py += 0.032 * tuck
            # Smoothly arch & recess around the sculpted CC0 ear pocket (|s| > 0.72, y ~ 0.00..0.03, z < 1.445)
            # NO hard straight cut above the ear — softly lifts & tucks inward around ear!
            if abs(s) > 0.68 and z < 1.452 and -0.30 < c < 0.35:
                ear_m = _smoothstep(0.68, 0.92, abs(s)) * _smoothstep(1.452, 1.405, z) * _gauss(c, 0.02, 0.28)
                px *= (1.0 - 0.24 * ear_m)
                pz += 0.016 * ear_m
            # Subtle sculpted organic center-crown parting dimple at apex (matches ref_head_front & Back!)
            if z > 1.565:
                part_dip = 0.0032 * _gauss(px, 0.0, 0.012) * _gauss(py, 0.004, 0.055) * _smoothstep(1.565, 1.592, z)
                pz -= part_dip
            ring.append(Vector((px, py, pz)))
        cap_rings.append(ring)

    def cap_uv_fn(i, j, pos, wrap_end):
        u = (n_t if wrap_end else j) / n_t
        v = 0.35 * (1.0 - i / max(1, len(z_cap) - 1))  # v=0.0 crown root -> v=0.35 lower rim!
        return (u, v)

    scalp_obj = build_lofted_mesh(
        "Hair_ScalpCap",
        cap_rings,
        col,
        mat=mats["hair_main"],
        closed_u=True,
        cap_start=False,
        cap_end=True,
        subsurf=1,
        render_subsurf=2,
        uv_fn=cap_uv_fn,
    )
    _add_crown_normal_blend(scalp_obj, normal_proxy, mix=0.28)
    objs.append(scalp_obj)

    # --- 1. LUSH CURVED ANIME CURTAIN BANGS (plush shoulders, curved tips, ZERO shark teeth!) ---
    bang_objs_for_pins = []

    def add_bang(name, xr, x_hi, xm, xt, y_arch, z_tip, width, thick, twist=0.0, d_off=0.0, mat_key="hair_main", r_scale=0.32, mid_p=0.44, taper_p=1.62, tip_swoop=0.0):
        # Smooth 5-point silky curved anime bang: full rounded crown -> graceful forehead arch -> slender curved feather tip!
        y_root = -0.002 + abs(xr) * 0.20
        z_root = 1.595 - 0.010 * min(1.0, (abs(xr) / 0.060) ** 2)
        z_lower = 0.44 * 1.515 + 0.56 * z_tip
        ctrl = [
            (xr * 0.55, y_root, z_root),
            (x_hi, y_arch * 0.72 - d_off * 0.6, 1.574 - 0.006 * abs(xr) / 0.04),
            (xm, y_arch - d_off, 1.515),
            (0.42 * xm + 0.58 * xt + tip_swoop * 0.22, y_arch * 0.96 - d_off * 0.55, z_lower),
            # Delicate progressive crescent-feathered anime tip (slender & curved, ZERO blunt thumb or straight sawtooth!)
            (xt + tip_swoop, y_arch * 0.885 - d_off * 0.18, z_tip),
        ]
        b_obj = build_hair_strand(
            name,
            ctrl,
            col,
            mat=mats[mat_key],
            width=width,
            thickness=thick,
            n_len=16,
            root_scale=r_scale,
            mid_scale=1.08,
            mid_pos=mid_p,
            tip_scale=0.02,
            ridge=0.38,
            outward_ref=head_c,
            twist_deg=twist,
            subsurf=0,
            taper_power=taper_p,
            tip_ext_ratio=0.055,
        )
        if mat_key == "hair_main":
            _add_crown_normal_blend(b_obj, normal_proxy, mix=0.34)
            bang_objs_for_pins.append(b_obj)
        objs.append(b_obj)

    # Primary cohesive silky curtain bangs — slender graceful inward-curving feather tips matching ref_head_front 1:1
    # (revealing delicate eyebrows softly peeking through & ZERO blunt thumbs or sawtooth \/\/\/!)
    tier1_bangs = [
        # (name, xr, x_hi, xm, xt, y_arch, z_tip, width, thick, twist, d_off, tip_swoop)
        # Iconic center sweeping curved feather lock dipping softly between eyes (gentle crescent swoop toward -X!)
        ("Bang_Center_Main",  0.004,  0.010,  0.009, -0.002, -0.118, 1.428, 0.034, 0.013,  12.0, 0.005, -0.008),
        # Soft overlapping companion center feather lock
        ("Bang_Center_Sub",  -0.005, -0.013, -0.016, -0.010, -0.116, 1.445, 0.026, 0.011, -10.0, 0.002,  0.006),
        # Inner brow curtain locks — gracefully curving inward with delicate feathery tips letting eyebrows peek softly!
        ("Bang_Main_L1",      0.012,  0.026,  0.034,  0.026, -0.115, 1.446, 0.036, 0.014, -12.0, 0.003, -0.007),
        ("Bang_Main_R1",     -0.012, -0.026, -0.034, -0.026, -0.115, 1.447, 0.036, 0.014,  12.0, 0.003,  0.007),
        # Outer brow/temple lush sweeping locks framing outer corners of golden eyes seamlessly
        ("Bang_Main_L2",      0.024,  0.048,  0.062,  0.056, -0.098, 1.432, 0.041, 0.015, -14.0, 0.003, -0.006),
        ("Bang_Main_R2",     -0.024, -0.048, -0.062, -0.056, -0.098, 1.433, 0.041, 0.015,  14.0, 0.003,  0.006),
        # Lush upper-temple dome sweeps (slightly back at y=-0.066 so golden eye & lashes peek crisply in Profile R/L!)
        ("Bang_Temple_L",     0.034,  0.068,  0.088,  0.084, -0.066, 1.398, 0.043, 0.016, -16.0, 0.004, -0.005),
        ("Bang_Temple_R",    -0.034, -0.068, -0.088, -0.084, -0.066, 1.398, 0.043, 0.016,  16.0, 0.004,  0.005),
    ]
    for b_nm, xr, xh, xm, xt, ya, zt, bw, bt, tw, doff, swoop in tier1_bangs:
        add_bang(b_nm, xr, xh, xm, xt, ya, zt, bw, bt, tw, doff, tip_swoop=swoop)

    # Just 4 fine silky layered accent wisps curving IN HARMONY with main bangs!
    tier2_wisps = [
        ("Bang_Wisp_L1",      0.014,  0.030,  0.044,  0.038, -0.113, 1.452, 0.014, 0.007, -12.0, 0.005, -0.006),
        ("Bang_Wisp_R1",     -0.014, -0.030, -0.044, -0.038, -0.113, 1.453, 0.014, 0.007,  12.0, 0.005,  0.006),
        ("Bang_Wisp_L2",      0.028,  0.058,  0.075,  0.068, -0.084, 1.425, 0.015, 0.007, -14.0, 0.005, -0.005),
        ("Bang_Wisp_R2",     -0.028, -0.058, -0.075, -0.068, -0.084, 1.425, 0.015, 0.007,  14.0, 0.005,  0.005),
    ]
    for b_nm, xr, xh, xm, xt, ya, zt, bw, bt, tw, doff, swoop in tier2_wisps:
        add_bang(b_nm, xr, xh, xm, xt, ya, zt, bw, bt, tw, doff, r_scale=0.24, mid_p=0.42, taper_p=1.50, tip_swoop=swoop)

    # Subtle recessed inner depth bangs tucked behind outer temples
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        add_bang(
            f"Bang_InnerDepth_{sname}",
            side * 0.024, side * 0.048, side * 0.060, side * 0.056,
            -0.090, 1.438, 0.032, 0.011, -side * 10.0, -0.004,
            mat_key="hair_inner", r_scale=0.30,
        )

    # --- 2. PLAYFUL S-CURL CHEEK & COLLARBONE SIDE LOCKS (visible CC0 ear AND visible Profile eye!) ---
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        side_specs = [
            # Feathered cheek-hugging hime C-curl (pulled gently back at eye height so golden amber eye & lash gleam in Profile!)
            ("CheekHug", [
                (side * 0.030, -0.010, 1.592),
                (side * 0.090, -0.040, 1.536),
                (side * 0.104, -0.043, 1.454),
                (side * 0.097, -0.045, 1.398),
                (side * 0.080, -0.060, 1.368),  # delicate curved cheek-brush tip matching ref_head_profile_r!
            ], 0.031, 0.014, -14 * side, "hair_main", 1.85),
            # Secondary wispy cheek C-curl feathering right behind CheekHug (ref_head_profile_r signature layered cheek!)
            ("CheekWisp", [
                (side * 0.036, -0.008, 1.590),
                (side * 0.096, -0.036, 1.524),
                (side * 0.110, -0.038, 1.442),
                (side * 0.102, -0.038, 1.384),
                (side * 0.086, -0.056, 1.348),
            ], 0.021, 0.010, -18 * side, "hair_main", 1.75),
            # Long chest-framing playful S-curl lock (sweeps in front of ear -> dips gently back -> curls FORWARD-INWARD!)
            ("LongFront", [
                (side * 0.040, -0.002, 1.588),
                (side * 0.100, -0.024, 1.522),
                (side * 0.113, -0.024, 1.438),
                (side * 0.102, -0.022, 1.358),
                (side * 0.082, -0.038, 1.298),
                (side * 0.096, -0.062, 1.262),  # iconic forward-curving J-hook curl matching ref_head_profile_r & Front!
                (side * 0.084, -0.070, 1.254),
            ], 0.031, 0.014, 18 * side, "hair_main", 1.65),
            # Companion wavy outer collarbone lock (playful S-wave beside puff sleeve matching ref_head_front!)
            ("LongInner", [
                (side * 0.046, -0.006, 1.586),
                (side * 0.104, -0.030, 1.514),
                (side * 0.112, -0.030, 1.425),
                (side * 0.106, -0.028, 1.352),
                (side * 0.116, -0.032, 1.304),
                (side * 0.098, -0.050, 1.266),
            ], 0.024, 0.011, -15 * side, "hair_main", 1.65),
            # Recessed dark-lavender inner cheek shadow depth
            ("SideInnerDepth", [
                (side * 0.044, -0.002, 1.576),
                (side * 0.092, -0.022, 1.500),
                (side * 0.100, -0.022, 1.415),
                (side * 0.092, -0.026, 1.335),
                (side * 0.082, -0.036, 1.280),
            ], 0.024, 0.009, 8 * side, "hair_inner", 1.50),
            # Behind-ear sweeping lock pulled back 4mm so sculpted outer ear helix shows 100% crisp in Profile!
            ("BehindEar1", [
                (side * 0.048,  0.022, 1.584),
                (side * 0.106,  0.040, 1.506),
                (side * 0.114,  0.052, 1.418),
                (side * 0.118,  0.048, 1.330),
                (side * 0.130,  0.038, 1.242),
                (side * 0.118,  0.024, 1.170),
            ], 0.038, 0.014, 12 * side, "hair_main", 1.45),
            ("BehindEar2", [
                (side * 0.056,  0.038, 1.578),
                (side * 0.114,  0.056, 1.496),
                (side * 0.124,  0.064, 1.404),
                (side * 0.130,  0.058, 1.310),
                (side * 0.146,  0.048, 1.212),
                (side * 0.130,  0.032, 1.138),
            ], 0.036, 0.014, -14 * side, "hair_main", 1.45),
            # Full smooth crown-side dome sweep
            ("CrownSide", [
                (side * 0.018, -0.002, 1.596),
                (side * 0.086, -0.018, 1.560),
                (side * 0.114, -0.014, 1.498),
                (side * 0.114, -0.014, 1.440),
                (side * 0.102, -0.024, 1.392),
            ], 0.044, 0.015, 0.0, "hair_main", 1.85),
        ]
        for lname, pts, lw, lt, tw, mkey, tp in side_specs:
            s_obj = build_hair_strand(
                f"Side_{lname}_{sname}",
                pts,
                col,
                mat=mats[mkey],
                width=lw,
                thickness=lt,
                n_len=16,
                root_scale=0.32,
                mid_scale=1.12,
                mid_pos=0.42,
                tip_scale=0.03,
                ridge=0.40,
                outward_ref=head_c,
                twist_deg=tw,
                subsurf=0,
                taper_power=tp,
                tip_ext_ratio=0.06,
            )
            if lname in ("CrownSide", "CheekHug"):
                _add_crown_normal_blend(s_obj, normal_proxy, mix=0.25)
            objs.append(s_obj)

    # --- 3. SEAMLESS CONTINUOUS CROWN-TO-HEM BACK WATERFALL MANTLE + LOWER CRESCENT S-WAVE LOCKS ---
    # Smoothly merges from Hair_ScalpCap dome (z=1.592 tucked -1mm inside scalp -> proud +2mm below z=1.55)
    # so top crown & upper back are 100% spotless silk (ZERO pole circle, ZERO serrated mid-back triangles!)
    n_mantle_z = 16
    n_mantle_u = 23
    mantle_rings = []
    for iz in range(n_mantle_z):
        s_z = iz / (n_mantle_z - 1)
        ring = []
        for iu in range(n_mantle_u):
            u_b = iu / (n_mantle_u - 1) * 2.0 - 1.0
            ang = u_b * math.radians(68.0 + 6.0 * s_z)
            # Graceful scalloped crescent hem down around z=1.08..1.16 where lower S-waves cascade out from UNDERNEATH!
            z_hem = 1.085 + 0.075 * (u_b * u_b) + 0.018 * math.cos(u_b * math.pi * 3.0) - 0.010 * math.sin(u_b * math.pi * 5.0)
            s_curve = (s_z ** 1.28)
            z_val = 1.590 * (1.0 - s_curve) + z_hem * s_curve

            if z_val > 1.480:
                # Tucked -1.5mm INSIDE Hair_ScalpCap at z=1.590 -> seamlessly emerging +2.0mm proud by z=1.535!
                emerge = _smoothstep(1.588, 1.535, z_val)
                pad = -0.0018 * (1.0 - emerge) + 0.0022 * emerge
                rx_d = _interp_curve(dome_rx_knots, z_val) + pad
                yb_d = _interp_curve(dome_yb_knots, z_val) + pad
                r_x = rx_d
                r_y = yb_d - 0.008
                part_tuck = -0.0025 * _gauss(u_b, 0.0, 0.14) * _smoothstep(1.555, 1.588, z_val)
                px = r_x * math.sin(ang)
                py = 0.008 + (r_y + part_tuck) * (math.cos(ang) ** 0.96)
            else:
                t_d = (1.480 - z_val) / max(0.05, 1.480 - z_hem)
                rx_base = _interp_curve(dome_rx_knots, 1.480) + 0.0022
                ry_base = _interp_curve(dome_yb_knots, 1.480) + 0.0022 - 0.008
                r_x = rx_base + 0.056 * (t_d ** 1.22) + 0.018 * abs(u_b) * t_d
                r_y = ry_base + 0.050 * (t_d ** 1.22) + 0.016 * abs(u_b) * t_d
                flute_env = _smoothstep(0.08, 0.55, t_d)
                # Sculpted anime back-hair silky flow & subtle central V-drape matching ref_head_back 1:1!
                center_v = -0.0065 * _gauss(u_b, 0.0, 0.14) * _smoothstep(0.18, 0.65, t_d)
                flute = (0.0072 * math.cos(u_b * math.pi * 4.0) + 0.0034 * math.sin(u_b * math.pi * 7.0 + t_d * 1.8)) * flute_env + center_v
                x_sway = 0.008 * math.sin(t_d * math.pi * 1.3 + u_b * 2.2) * flute_env
                px = (r_x + flute) * math.sin(ang) + x_sway
                py = 0.008 + (r_y + flute) * (math.cos(ang) ** 0.96)
            ring.append(Vector((px, py, z_val)))
        mantle_rings.append(ring)

    mantle_obj = build_lofted_mesh(
        "Hair_BackCurtain_Main",
        mantle_rings,
        col,
        mat=mats["hair_main"],
        closed_u=False,
        subsurf=1,
        render_subsurf=2,
        uv_fn=lambda i, j, pos, wrap: (j / max(1, n_mantle_u - 1), 0.92 * ((i / max(1, n_mantle_z - 1)) ** 1.15)),
    )
    sol_m = mantle_obj.modifiers.new("Solidify", "SOLIDIFY")
    sol_m.thickness = 0.011
    sol_m.offset = -1.0
    _add_crown_normal_blend(mantle_obj, normal_proxy, mix=0.38)
    objs.append(mantle_obj)

    # Lower Flowing S-Wave Back Locks — tucked cleanly UNDERNEATH the mantle down to z~1.20 so they cascade
    # organically below the upper silky waterfall with ZERO mid-back poke-through spikes!
    n_back_waves = 13
    for i in range(n_back_waves):
        u = i / (n_back_waves - 1) * 2.0 - 1.0
        ang = u * math.radians(66.0)
        z_tip = 0.965 + 0.115 * (u * u) + 0.026 * math.sin(i * 2.1 + 0.5) + 0.014 * math.cos(i * 3.4)
        r_start = 0.095 + 0.010 * abs(u)
        r_mid = 0.128 + 0.018 * abs(u)
        r_low = 0.158 + 0.034 * abs(u)
        r_tip = 0.172 + 0.048 * abs(u)
        wave_dir = 1.0 if (i % 2 == 0) else -1.0
        wave_x = (0.018 + 0.010 * abs(u)) * math.sin(i * 1.75)
        curl_x = -0.016 * u + 0.012 * wave_dir
        ctrl = [
            (r_start * math.sin(ang), -0.008 + r_start * math.cos(ang), 1.380),
            (r_mid * math.sin(ang),   -0.002 + r_mid * math.cos(ang),   1.270),
            (r_low * math.sin(ang) + wave_x * 0.70, 0.018 + r_low * math.cos(ang), 1.145),
            (r_tip * math.sin(ang) + wave_x * 0.65 + curl_x * 0.6, 0.024 + r_tip * math.cos(ang) * 1.04, z_tip + 0.025),
            (r_tip * math.sin(ang) + curl_x * 1.15, 0.016 + r_tip * math.cos(ang) * 0.96, z_tip),
        ]
        w_lock = 0.044 + 0.012 * (1.0 - abs(u)) + 0.006 * math.cos(i * 2.5)
        objs.append(
            build_hair_strand(
                f"Hair_BackWave_{i:02d}",
                ctrl,
                col,
                mat=mats["hair_main"],
                width=w_lock,
                thickness=0.014,
                n_len=15,
                root_scale=0.18,
                mid_scale=1.10,
                mid_pos=0.45,
                tip_scale=0.025,
                ridge=0.45,
                outward_ref=Vector((0.0, 0.0, 1.24)),
                twist_deg=12.0 * math.sin(i * 1.9),
                subsurf=0,
                taper_power=1.32,
                tip_ext_ratio=0.06,
            )
        )

    # Fine Wispy Flowing Lower Back Accent Strands — tucked strictly beneath upper mantle (zero mid-back white triangles!)
    for i in range(6):
        u = (i / 5.0 * 2.0 - 1.0) * 0.82
        ang = u * math.radians(60.0)
        z_tip = 0.985 + 0.085 * (u * u) + 0.020 * math.cos(i * 2.7)
        sw = 0.022 * (1.0 if i % 2 == 0 else -1.0)
        ctrl = [
            (0.105 * math.sin(ang), -0.006 + 0.105 * math.cos(ang), 1.320),
            (0.132 * math.sin(ang) + sw * 0.3, 0.008 + 0.132 * math.cos(ang), 1.220),
            (0.160 * math.sin(ang) + sw * 0.9, 0.028 + 0.160 * math.cos(ang), 1.115),
            (0.172 * math.sin(ang) + sw * 0.4, 0.032 + 0.172 * math.cos(ang), z_tip),
        ]
        objs.append(
            build_hair_strand(
                f"Hair_BackWisp_{i:02d}",
                ctrl,
                col,
                mat=mats["hair_main"],
                width=0.021,
                thickness=0.010,
                n_len=13,
                root_scale=0.16,
                mid_scale=1.04,
                mid_pos=0.42,
                tip_scale=0.02,
                ridge=0.42,
                outward_ref=Vector((0.0, 0.0, 1.22)),
                twist_deg=18.0 * (1.0 if i % 2 == 0 else -1.0),
                subsurf=0,
                taper_power=1.22,
                tip_ext_ratio=0.06,
            )
        )

    # Recessed Dark-Lavender Under-Hair Curtain
    n_back_inner = 7
    for i in range(n_back_inner):
        u = i / (n_back_inner - 1) * 2.0 - 1.0
        ang = u * math.radians(52.0)
        z_tip = 1.025 + 0.065 * (u * u)
        ctrl = [
            (0.038 * math.sin(ang), 0.014 + 0.038 * math.cos(ang), 1.540),
            (0.098 * math.sin(ang), 0.012 + 0.098 * math.cos(ang), 1.465),
            (0.106 * math.sin(ang), 0.012 + 0.106 * math.cos(ang), 1.345),
            (0.122 * math.sin(ang), 0.016 + 0.122 * math.cos(ang), 1.190),
            (0.118 * math.sin(ang), 0.018 + 0.118 * math.cos(ang), z_tip),
        ]
        objs.append(
            build_hair_strand(
                f"Hair_BackInner_{i:02d}",
                ctrl,
                col,
                mat=mats["hair_inner"],
                width=0.052,
                thickness=0.014,
                n_len=13,
                root_scale=0.36,
                mid_scale=1.12,
                mid_pos=0.44,
                tip_scale=0.04,
                ridge=0.25,
                outward_ref=Vector((0.0, 0.0, 1.28)),
                subsurf=0,
            )
        )

    # --- 4. HIGH SIDE TWIN-TAILS + PINCHED DOUBLE SATIN BOWS + GRACEFUL ARCHED STREAMERS ---
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        anchor = Vector((side * 0.100, 0.048, 1.522))

        bow = build_ribbon_bow(
            f"HairBow_{sname}",
            center=anchor + Vector((side * 0.008, 0.002, 0.005)),
            col=col,
            mat=mats["ribbon_navy"],
            scale=0.92,
            rot_euler=(math.radians(-22), math.radians(side * 4), math.radians(side * 86)),
            include_tails=True,
            tail_len=0.044,
            double_layer=True,
        )
        objs.append(bow)

        # Graceful arched OUTER ribbon flutter curve matching ref_head_front & ref_head_back 1:1!
        s_a_pts = [
            anchor + Vector((side * 0.006,  0.004, -0.008)),
            anchor + Vector((side * 0.052,  0.014, -0.040)),
            anchor + Vector((side * 0.094,  0.020, -0.096)),
            anchor + Vector((side * 0.114,  0.014, -0.168)),
        ]
        objs.append(
            build_ribbon_streamer(
                f"HairRibbon_Outer_{sname}",
                s_a_pts,
                col,
                mat=mats["ribbon_navy"],
                width_start=0.010,
                width_end=0.014,
                thickness=0.0024,
                n_len=16,
                outward_ref=head_c,
                twist_deg=side * 12.0,
            )
        )
        objs.append(
            build_star_charm(
                f"HairRibbonStar_Outer_{sname}",
                center=s_a_pts[-1] + Vector((side * 0.003, -0.002, -0.012)),
                col=col,
                mat=mats["gold_accent"],
                radius=0.013,
                inner_ratio=0.35,
                thickness=0.0036,
                points=4,
                rot_euler=(0.0, 0.0, math.radians(side * 20)),
            )
        )

        # Flowing INNER ribbon streamer draping gracefully OVER FRONT of twin-tail (100% unclipped in Front & Profile!)
        s_b_pts = [
            anchor + Vector((side * 0.008,  0.002, -0.010)),
            anchor + Vector((side * 0.032, -0.010, -0.068)),
            anchor + Vector((side * 0.048, -0.026, -0.138)),
            anchor + Vector((side * 0.050, -0.034, -0.208)),
        ]
        objs.append(
            build_ribbon_streamer(
                f"HairRibbon_Inner_{sname}",
                s_b_pts,
                col,
                mat=mats["ribbon_navy"],
                width_start=0.0095,
                width_end=0.0135,
                thickness=0.0023,
                n_len=16,
                outward_ref=head_c,
                twist_deg=-side * 14.0,
            )
        )
        objs.append(
            build_star_charm(
                f"HairRibbonStar_Inner_{sname}",
                center=s_b_pts[-1] + Vector((0.0, -0.004, -0.011)),
                col=col,
                mat=mats["gold_accent"],
                radius=0.012,
                inner_ratio=0.35,
                thickness=0.0034,
                points=4,
                rot_euler=(0.0, 0.0, math.radians(side * 24)),
            )
        )

        # Plump Cohesive High Twin-Tail Core + Flowing S-Wave Layers + Floating Wispy Curls
        tt_specs = [
            (0.030,  0.020,  0.145,  0.125, 0.965, 0.046, 0.022,  12, -0.018, -0.022, "hair_main", 1.32),
            (0.048,  0.004,  0.178,  0.088, 0.995, 0.044, 0.020, -14, -0.020, -0.018, "hair_main", 1.30),
            (0.018,  0.034,  0.108,  0.152, 0.985, 0.044, 0.020,  16, -0.012, -0.024, "hair_main", 1.30),
            (0.056, -0.004,  0.156,  0.045, 1.055, 0.034, 0.015, -18,  0.016, -0.016, "hair_main", 1.25),
            (0.038,  0.040,  0.155,  0.148, 1.030, 0.036, 0.016,  14, -0.016, -0.020, "hair_main", 1.25),
            (0.062,  0.014,  0.192,  0.098, 1.080, 0.030, 0.013, -12,  0.018, -0.014, "hair_main", 1.22),
            (0.024,  0.012,  0.115,  0.082, 1.110, 0.028, 0.013,  10, -0.014, -0.018, "hair_inner", 1.26),
            (0.058,  0.002,  0.222,  0.070, 1.050, 0.017, 0.0085, -24, -0.026, -0.016, "hair_main", 1.18),
            (0.048,  0.026,  0.205,  0.128, 1.135, 0.016, 0.0080,  22,  0.022, -0.012, "hair_main", 1.18),
            (0.036,  0.032,  0.128,  0.164, 1.045, 0.030, 0.013,  16, -0.012, -0.020, "hair_inner", 1.26),
        ]
        for idx, (dxm, dym, dxt, dyt, zt, tw, tt, twist, cdx, cdy, mkey, tp) in enumerate(tt_specs):
            p0 = anchor + Vector((side * 0.002, 0.002, -0.004))
            p1 = anchor + Vector((side * dxm * 0.55, dym * 0.42 + 0.006, -0.058))
            p2 = anchor + Vector((side * dxm * 1.12, dym * 1.05 + 0.016, -0.175))
            p3 = Vector((anchor.x + side * dxt * 0.80, anchor.y + dyt * 0.78, 0.52 * p2.z + 0.48 * zt))
            p4 = Vector((anchor.x + side * dxt, anchor.y + dyt, zt + 0.018))
            p5 = p4 + Vector((side * cdx, cdy, -0.018))
            objs.append(
                build_hair_strand(
                    f"TwinTail_{sname}_{idx:02d}",
                    [p0, p1, p2, p3, p4, p5],
                    col,
                    mat=mats[mkey],
                    width=tw,
                    thickness=tt,
                    n_len=18,
                    root_scale=0.22,
                    mid_scale=1.18,
                    mid_pos=0.34,
                    tip_scale=0.025,
                    ridge=0.46,
                    outward_ref=anchor + Vector((0.0, -0.06, -0.18)),
                    twist_deg=side * twist,
                    subsurf=0,
                    taper_power=tp,
                    tip_ext_ratio=0.07,
                )
            )

    # --- 5. EXACT BVH FLUSH-MOUNTED FINELY BEVELED GOLD STAR HAIRPINS ON BANGS ---
    # Build combined BVH of front bangs so every hairpin rests 100% PROUD & FLUSH on outer lavender hair (zero clipping!)
    bm_bangs = bmesh.new()
    for bo in bang_objs_for_pins:
        bm_bangs.from_mesh(bo.data)
    bvh_bangs = BVHTree.FromBMesh(bm_bangs)
    bm_bangs.free()

    def pin_pos_on_bang(x_tgt, z_tgt, side_bias, proud=0.0038):
        # Cast ray inward from front-side toward crown axis (0, 0.01, z_tgt)
        ray_o = Vector((x_tgt + side_bias * 0.14, -0.22, z_tgt))
        ray_d = (Vector((0.0, 0.01, z_tgt)) - ray_o).normalized()
        loc, norm, _, _ = bvh_bangs.ray_cast(ray_o, ray_d)
        if loc is not None and norm is not None:
            if norm.dot(ray_d) > 0:
                norm = -norm
            n_hat = norm.normalized()
            return loc + n_hat * proud, n_hat
        return Vector((x_tgt, -0.105, z_tgt)), Vector((side_bias * 0.5, -0.86, 0.0)).normalized()

    # Left bangs (+X, viewer's right in Front view, visible in ref_head_profile_l): ornate gold celestial barrette + 2 bars!
    p_l1, n_l1 = pin_pos_on_bang(0.068, 1.490, 1.0, proud=0.0040)
    rot_l1 = (-n_l1).to_track_quat("Y", "Z").to_euler()
    objs.append(
        build_star_charm(
            "Hairpin_Star5_L",
            center=p_l1,
            col=col,
            mat=mats["gold_accent"],
            radius=0.014,
            inner_ratio=0.44,
            thickness=0.0042,
            points=5,
            rot_euler=rot_l1,
        )
    )
    p_l2, n_l2 = pin_pos_on_bang(0.080, 1.498, 1.0, proud=0.0036)
    objs.append(
        build_star_charm(
            "Hairpin_StarSub_L",
            center=p_l2,
            col=col,
            mat=mats["gold_accent"],
            radius=0.0085,
            inner_ratio=0.38,
            thickness=0.0032,
            points=4,
            rot_euler=(-n_l2).to_track_quat("Y", "Z").to_euler(),
        )
    )
    for k, (x_b, z_b, tilt_d) in enumerate(((0.072, 1.474, -8), (0.076, 1.466, -14))):
        p_b, n_b = pin_pos_on_bang(x_b, z_b, 1.0, proud=0.0028)
        bm_bar = bmesh.new()
        uv_bar = bm_bar.loops.layers.uv.new("UVMap")
        bmesh.ops.create_cube(bm_bar, size=1.0, matrix=Matrix.Diagonal((0.022, 0.0032, 0.0030, 1.0)))
        bmesh.ops.bevel(bm_bar, geom=list(bm_bar.edges), offset=0.0007, segments=2, affect="EDGES")
        for f in bm_bar.faces:
            f.smooth = True
            for lp in f.loops:
                lp[uv_bar].uv = (0.5, 0.5)
        bar = create_mesh_object(f"Hairpin_Bar_L_{k}", bm_bar, col, mat=mats["gold_accent"], subsurf=0)
        bar.location = p_b
        e_b = (-n_b).to_track_quat("Y", "Z").to_euler()
        e_b.y += math.radians(tilt_d)
        bar.rotation_euler = e_b
        objs.append(bar)

    # Right bangs (-X, viewer's left in Front view, visible in ref_head_profile_r): delicate 4-point star clip flush on bangs!
    p_r, n_r = pin_pos_on_bang(-0.068, 1.484, -1.0, proud=0.0038)
    objs.append(
        build_star_charm(
            "Hairpin_Star4_R",
            center=p_r,
            col=col,
            mat=mats["gold_accent"],
            radius=0.0125,
            inner_ratio=0.34,
            thickness=0.0038,
            points=4,
            rot_euler=(-n_r).to_track_quat("Y", "Z").to_euler(),
        )
    )
    return objs


def build_stage1_head_and_hair(mats):
    _LAST_HEAD_DATA.clear()
    col_head = ensure_collection("01_Head_Face")
    col_hair = ensure_collection("02_Hair_Accessories")
    head, neck = build_anime_head_and_neck(col_head, mats)
    ears = build_ears(col_head, mats)
    feats = build_anime_eyes_and_face_features(col_head, mats)
    choker = build_choker_collar(col_head, mats)
    hair = build_hair_system(col_hair, mats)
    return {"head": head, "neck": neck, "ears": ears, "features": feats, "choker": choker, "hair": hair}
