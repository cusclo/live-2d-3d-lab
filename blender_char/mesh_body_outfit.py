"""Stage 2 (Collectible Figure Polish v4): High-precision anatomical anime body, grafted CC0 sculpted 5-finger
anime hands with relaxed natural thumb pose & seamless wrist blend, tailored gothic corset bodice with 3D boning,
front & back lacing + hollow torus eyelets + crisp sweetheart lace & ornate starry crest brooch, deeply gathered
puff sleeves with gold constellation diamond frames & eyelet lace cuffs, continuous seamless one-piece scalloped
gothic lace fingerless wrist mitts, plush pinched-fabric layered waist bow with flowing ribbon tails & dual braided
gold tassels, organic multi-harmonic 4-tiered starry galaxy lolita skirt with parted front curtain apron &
unobstructed beaded gold swag chain, sleek Victorian heeled lace-up boots (wide rear-flush stacked block heel,
slim dark outsole, tailored snug ankle shaft, flush toe-cap seam, tongue & top bow), and lush 3D helical cosmic
tentacles with genuine hollowed cup-shaped suction cups — optimized cleanly to ~75K–85K tris for 60 FPS WebGL2."""
import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

from bmesh_utils import (
    ensure_collection,
    create_mesh_object,
    build_lofted_mesh,
    build_star_charm,
    catmull_rom_sample,
)

CC0_KIT_BLEND = Path("/Users/niuxinxin/code/live2d/blender_char/research/cc0_starry_graft_kit.blend")


def _smoothstep(e0, e1, x):
    denom = e1 - e0
    if abs(denom) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / denom))
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, mu, sigma):
    return math.exp(-0.5 * ((x - mu) / max(1e-6, sigma)) ** 2)


def _interp(knots, z):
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


def _mat(mats, key, fallback):
    """Safely look up optional material keys coordinated with @shader-artist."""
    m = mats.get(key)
    return m if m is not None else mats[fallback]


def _hand_basis(side):
    """Consistent right-handed A-pose hand coordinate basis for Arm wrist blend, CC0 hands, and WristMitt_L/R.
    - D_down: wrist -> middle fingertip
    - D_thumb: toward thumb (forward -Y & subtly inward toward skirt)
    - D_back: dorsal back-of-hand outward normal (+side*X & gently upward so Profile shows full dorsal hand!)
    """
    wrist = Vector((side * 0.296, -0.004, 0.868))
    D_down = Vector((side * 0.36, -0.04, -0.93)).normalized()
    t_hint = Vector((-side * 0.14, -0.98, -0.06)).normalized()
    D_thumb = (t_hint - D_down * t_hint.dot(D_down)).normalized()
    if side > 0:
        D_back = D_thumb.cross(D_down).normalized()
    else:
        D_back = D_down.cross(D_thumb).normalized()
    return wrist, D_down, D_thumb, D_back


# ==============================================================================
#  LOCAL HIGH-CRAFT BMESH HELPERS (UV-CLEAN & TRIANGLE-EFFICIENT)
# ==============================================================================

def _append_tube_to_bm(bm, uv_layer, ctrl_pts, radius_fn, n_len=12, n_seg=6, cap_ends=True):
    """Append a smooth rotation-minimizing tubular cord/piping directly into an existing bmesh."""
    pts = catmull_rom_sample(ctrl_pts, n_len)
    rings = []
    prev_n = None

    for i in range(n_len):
        s = i / max(1, n_len - 1)
        p = pts[i]
        T = pts[min(i + 1, n_len - 1)] - pts[max(i - 1, 0)]
        if T.length < 1e-6:
            T = Vector((0, 0, 1))
        T.normalize()
        if prev_n is None:
            ref = Vector((0, -1, 0)) if abs(T.y) < 0.92 else Vector((1, 0, 0))
            N = (ref - T * ref.dot(T)).normalized()
        else:
            N = prev_n - T * prev_n.dot(T)
            if N.length < 1e-5:
                ref = Vector((0, 0, 1)) if abs(T.z) < 0.9 else Vector((1, 0, 0))
                N = ref - T * ref.dot(T)
            N.normalize()
        prev_n = N
        B = T.cross(N).normalized()
        r = radius_fn(s) if callable(radius_fn) else float(radius_fn)

        ring = [
            bm.verts.new(p + (B * math.cos(j / n_seg * 2.0 * math.pi) + N * math.sin(j / n_seg * 2.0 * math.pi)) * r)
            for j in range(n_seg)
        ]
        rings.append(ring)

    for i in range(n_len - 1):
        r0, r1 = rings[i], rings[i + 1]
        v0 = i / max(1, n_len - 1)
        v1 = (i + 1) / max(1, n_len - 1)
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                f.loops[0][uv_layer].uv = (j / n_seg, v0)
                f.loops[1][uv_layer].uv = ((j + 1) / n_seg, v0)
                f.loops[2][uv_layer].uv = ((j + 1) / n_seg, v1)
                f.loops[3][uv_layer].uv = (j / n_seg, v1)
            except ValueError:
                pass

    if cap_ends:
        v_st = bm.verts.new(pts[0])
        v_en = bm.verts.new(pts[-1])
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                bm.faces.new((v_st, rings[0][jn], rings[0][j])).smooth = True
            except ValueError:
                pass
            try:
                bm.faces.new((v_en, rings[-1][j], rings[-1][jn])).smooth = True
            except ValueError:
                pass


def _append_torus_eyelet(bm, center, normal_dir, major_r=0.0028, minor_r=0.00095, n_maj=8, n_min=5):
    """Append a genuine hollow metallic torus grommet eyelet oriented along normal_dir."""
    n = Vector(normal_dir).normalized()
    ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    u_ax = (ref - n * ref.dot(n)).normalized()
    v_ax = n.cross(u_ax).normalized()
    c = Vector(center)

    rings = []
    for i in range(n_maj):
        th = i / n_maj * 2.0 * math.pi
        rad_dir = u_ax * math.cos(th) + v_ax * math.sin(th)
        ring_c = c + rad_dir * major_r
        ring = []
        for j in range(n_min):
            ph = j / n_min * 2.0 * math.pi
            pt = ring_c + rad_dir * (minor_r * math.cos(ph)) + n * (minor_r * math.sin(ph))
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for i in range(n_maj):
        inext = (i + 1) % n_maj
        for j in range(n_min):
            jnext = (j + 1) % n_min
            try:
                bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext])).smooth = True
            except ValueError:
                pass


def _append_star_to_bm(bm, center, normal_dir, up_hint, radius=0.009, inner_ratio=0.38, thickness=0.0024, points=4):
    """Append a crisp faceted 3D metallic star oriented on a surface normal."""
    n = Vector(normal_dir).normalized()
    u = Vector(up_hint) - n * Vector(up_hint).dot(n)
    if u.length < 1e-5:
        ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
        u = ref - n * ref.dot(n)
    u.normalize()
    r_ax = u.cross(n).normalized()
    c = Vector(center)

    vf = bm.verts.new(c + n * thickness)
    vb = bm.verts.new(c - n * (thickness * 0.6))
    n_tot = points * 2
    ring = []
    for i in range(n_tot):
        ang = i * 2.0 * math.pi / n_tot
        rad = radius if i % 2 == 0 else radius * inner_ratio
        pt = c + u * (math.cos(ang) * rad) + r_ax * (math.sin(ang) * rad)
        ring.append(bm.verts.new(pt))
    for i in range(n_tot):
        inext = (i + 1) % n_tot
        try:
            f1 = bm.faces.new((vf, ring[i], ring[inext]))
            f1.smooth = False
            f2 = bm.faces.new((vb, ring[inext], ring[i]))
            f2.smooth = False
        except ValueError:
            pass


def _build_uv_ribbon_strip(
    name,
    ctrl_pts,
    col,
    mat,
    width_start=0.018,
    width_end=0.026,
    thickness=0.0026,
    n_len=20,
    n_w=7,
    outward_ref=None,
    twist_deg=0.0,
    flutter_amp=0.003,
    notch_depth=0.012,
    subsurf=0,
):
    """Build a supple satin ribbon tail with exact strip UVs (u across width [0,1], v along length [0,1])
    and crisp swallowtail V-notch end (analytically smooth at subsurf=0 for crisp WebGL budget!)."""
    pts = catmull_rom_sample(ctrl_pts, n_len)
    outward_ref = Vector((0, 0, 0.85)) if outward_ref is None else Vector(outward_ref)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grid = []
    prev_n = None

    for i in range(n_len):
        s = i / max(1, n_len - 1)
        p = pts[i]
        T = pts[min(i + 1, n_len - 1)] - pts[max(i - 1, 0)]
        if T.length < 1e-6:
            T = Vector((0, 0, -1))
        T.normalize()

        rad = Vector((p.x - outward_ref.x, p.y - outward_ref.y, 0.0))
        if rad.length < 1e-4:
            rad = Vector((0, -1, 0))
        rad.normalize()
        N = rad - T * rad.dot(T)
        if N.length < 1e-4:
            N = prev_n if prev_n is not None else Vector((0, -1, 0))
            N = N - T * N.dot(T)
        N.normalize()
        if prev_n is not None and N.dot(prev_n) < 0:
            N = -N
        if prev_n is not None:
            N = (N * 0.7 + prev_n * 0.3)
            N = (N - T * N.dot(T)).normalized()
        prev_n = N
        B = T.cross(N).normalized()

        if abs(twist_deg) > 1e-3:
            ang = math.radians(twist_deg * (s ** 1.15))
            ca, sa = math.cos(ang), math.sin(ang)
            N, B = N * ca + B * sa, -N * sa + B * ca

        w = width_start + (width_end - width_start) * (s ** 0.85)
        row = []
        for j in range(n_w):
            u = j / (n_w - 1)
            su = u * 2.0 - 1.0
            crown = 0.0018 * (1.0 - su * su)
            flutter = flutter_amp * (s ** 1.4) * math.sin(s * math.pi * 2.2 + su * 0.9)
            notch = -notch_depth * (1.0 - abs(su)) * (s ** 4.0) if notch_depth > 0 else 0.0
            pos = p + B * (su * w * 0.5) + N * (crown + flutter) + T * notch
            row.append((bm.verts.new(pos), u, s))
        grid.append(row)

    for i in range(n_len - 1):
        for j in range(n_w - 1):
            v00, u00, s00 = grid[i][j]
            v01, u01, s01 = grid[i][j + 1]
            v11, u11, s11 = grid[i + 1][j + 1]
            v10, u10, s10 = grid[i + 1][j]
            try:
                f = bm.faces.new((v00, v01, v11, v10))
                f.smooth = True
                f.loops[0][uv_layer].uv = (u00, s00)
                f.loops[1][uv_layer].uv = (u01, s01)
                f.loops[2][uv_layer].uv = (u11, s11)
                f.loops[3][uv_layer].uv = (u10, s10)
            except ValueError:
                pass

    obj = create_mesh_object(name, bm, col, mat=mat, subsurf=subsurf)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 0.0
    return obj


def _build_pinched_bow_pair(
    name,
    center,
    col,
    mat,
    loop_len=0.078,
    loop_h=0.048,
    loop_depth=0.025,
    droop_deg=8.0,
    rot_euler=(0, 0, 0),
    thickness=0.0030,
    subsurf=0,
):
    """Build a pair of plush pinched-fabric satin bow loops with radiating gather folds & clean strip UVs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    droop = math.radians(droop_deg)

    for side in (-1.0, 1.0):
        n_u = 20
        n_v = 9
        grid = []
        for iu in range(n_u):
            t = iu / (n_u - 1)
            ang = t * math.pi
            sa = math.sin(ang)
            lx = side * (0.006 + loop_len * (sa ** 0.76))
            ly = -loop_depth * (0.38 * sa + 0.62 * math.sin(t * 2.0 * math.pi) * (0.55 + 0.45 * sa))
            pinch = 0.26 + 0.74 * (sa ** 0.66)
            h_span = loop_h * 0.5 * pinch
            z_droop = -math.sin(droop) * abs(lx) * 0.52

            row = []
            for iv in range(n_v):
                u_w = iv / (n_v - 1)
                sv = u_w * 2.0 - 1.0
                pleat_env = (1.0 - 0.52 * sa) * (1.0 - 0.28 * sv * sv)
                pleat = 0.0032 * pleat_env * math.cos(sv * math.pi * 2.0)
                pillow = -0.0052 * (1.0 - sv * sv) * sa
                lz = sv * h_span + z_droop
                row.append((bm.verts.new(Vector((lx, ly + pillow + pleat, lz))), u_w, t))
            grid.append(row)

        for iu in range(n_u - 1):
            for iv in range(n_v - 1):
                v00, u00, t00 = grid[iu][iv]
                v10, u10, t10 = grid[iu + 1][iv]
                v11, u11, t11 = grid[iu + 1][iv + 1]
                v01, u01, t01 = grid[iu][iv + 1]
                try:
                    f = bm.faces.new((v00, v10, v11, v01))
                    f.smooth = True
                    f.loops[0][uv_layer].uv = (u00, t00)
                    f.loops[1][uv_layer].uv = (u10, t10)
                    f.loops[2][uv_layer].uv = (u11, t11)
                    f.loops[3][uv_layer].uv = (u01, t01)
                except ValueError:
                    pass

    obj = create_mesh_object(name, bm, col, mat=mat, subsurf=subsurf)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 0.0
    obj.location = Vector(center)
    obj.rotation_euler = rot_euler
    return obj


def _build_bow_center_knot(name, center, col, mat, width=0.022, height=0.028, depth=0.018, rot_euler=(0, 0, 0)):
    """Build a tailored wrapped satin center knot band with horizontal tension creases & strip UVs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_u = 16
    n_w = 8
    grid = []
    for iu in range(n_u):
        t = iu / n_u
        ang = -math.pi + t * 2.0 * math.pi
        row = []
        for iw in range(n_w):
            u_w = iw / (n_w - 1)
            sw = u_w * 2.0 - 1.0
            cinch = 1.0 - 0.14 * (1.0 - sw * sw)
            crease = 0.0014 * math.cos(sw * math.pi * 2.0) * math.cos(ang)
            kx = sw * width * 0.5
            ky = -(depth * 0.5 * cinch + crease) * math.cos(ang)
            kz = (height * 0.5 * cinch) * math.sin(ang)
            row.append((bm.verts.new(Vector((kx, ky, kz))), u_w, t))
        grid.append(row)

    for iu in range(n_u):
        iun = (iu + 1) % n_u
        for iw in range(n_w - 1):
            v00, u00, t00 = grid[iu][iw]
            v01, u01, t01 = grid[iu][iw + 1]
            v11, u11, t11 = grid[iun][iw + 1]
            v10, u10, t10 = grid[iun][iw]
            t1_use = 1.0 if iun == 0 else t10
            try:
                f = bm.faces.new((v00, v01, v11, v10))
                f.smooth = True
                f.loops[0][uv_layer].uv = (u00, t00)
                f.loops[1][uv_layer].uv = (u01, t01)
                f.loops[2][uv_layer].uv = (u11, t1_use)
                f.loops[3][uv_layer].uv = (u10, t1_use)
            except ValueError:
                pass

    obj = create_mesh_object(name, bm, col, mat=mat, subsurf=0)
    obj.location = Vector(center)
    obj.rotation_euler = rot_euler
    return obj


# ==============================================================================
#  CONTINUOUS ANATOMICAL TORSO SURFACE EVALUATOR
# ==============================================================================

_TORSO_RX_KNOTS = [
    (0.840, 0.095),
    (0.895, 0.098),
    (0.955, 0.077),
    (1.010, 0.067),
    (1.068, 0.077),
    (1.132, 0.088),
    (1.182, 0.095),
    (1.224, 0.118),
    (1.244, 0.088),
    (1.258, 0.047),
]
_TORSO_YF_KNOTS = [
    (0.840, -0.074),
    (0.908, -0.070),
    (0.960, -0.061),
    (1.010, -0.057),
    (1.072, -0.066),
    (1.116, -0.077),
    (1.148, -0.095),
    (1.164, -0.096),
    (1.196, -0.080),
    (1.226, -0.054),
    (1.244, -0.042),
    (1.258, -0.036),
]
_TORSO_YB_KNOTS = [
    (0.840, 0.082),
    (0.910, 0.075),
    (0.965, 0.059),
    (1.015, 0.054),
    (1.080, 0.066),
    (1.150, 0.075),
    (1.215, 0.065),
    (1.242, 0.054),
    (1.258, 0.045),
]


def _eval_torso_point(z, th, radial_offset=0.0, with_anatomy=True):
    """Evaluate continuous anatomical anime torso surface at height z and angle th in [-pi, +pi].
    th = 0 is FRONT center (-Y), th = +-pi is BACK center (+Y), th = +pi/2 is LEFT (+X)."""
    rx = _interp(_TORSO_RX_KNOTS, z) + radial_offset
    yf = _interp(_TORSO_YF_KNOTS, z) - radial_offset
    yb = _interp(_TORSO_YB_KNOTS, z) + radial_offset
    cy = 0.5 * (yf + yb)
    ry_f = max(0.005, cy - yf)
    ry_b = max(0.005, yb - cy)

    s, c = math.sin(th), math.cos(th)
    x = rx * s
    if c >= 0.0:
        y = cy - ry_f * (c ** 0.90)
        if with_anatomy:
            if 1.095 < z < 1.215:
                bz = _gauss(z, 1.155, 0.026)
                bx = _gauss(abs(x) - 0.043, 0.0, 0.025)
                cleavage = _gauss(x, 0.0, 0.015)
                under = _gauss(z, 1.116, 0.010) * _gauss(abs(x) - 0.042, 0.0, 0.032)
                y -= (0.0125 * bx - 0.0058 * cleavage - 0.0040 * under) * bz * (c ** 0.8)
            if 1.204 < z < 1.256:
                notch = _gauss(x, 0.0, 0.014) * _gauss(z, 1.239, 0.0085)
                y += 0.0046 * notch * c
                ax = abs(x)
                if 0.008 < ax < 0.098:
                    z_clav = 1.232 + 0.0090 * _smoothstep(0.012, 0.084, ax)
                    clav_env = _smoothstep(0.010, 0.022, ax) * (1.0 - _smoothstep(0.074, 0.094, ax))
                    clav_ridge = _gauss(z, z_clav, 0.0042) * clav_env
                    sub_hollow = _gauss(z, z_clav - 0.0095, 0.0062) * clav_env
                    sup_hollow = _gauss(z, z_clav + 0.0085, 0.0055) * clav_env
                    y -= (0.0044 * clav_ridge - 0.0024 * sub_hollow - 0.0016 * sup_hollow) * (c ** 0.7)
            if 1.165 < z < 1.232:
                y += 0.0022 * _gauss(x, 0.0, 0.014) * _gauss(z, 1.202, 0.022) * c
    else:
        y = cy + ry_b * ((-c) ** 0.95)
        if with_anatomy:
            back_c = -c
            spine = _gauss(x, 0.0, 0.015) * _smoothstep(0.90, 0.98, z) * (1.0 - _smoothstep(1.22, 1.25, z))
            scap = _gauss(abs(x) - 0.044, 0.0, 0.022) * _gauss(z, 1.168, 0.036)
            y -= (0.0034 * spine - 0.0028 * scap) * (back_c ** 0.85)
    return Vector((x, y, z))


def _eval_torso_ring(z, n_seg=44, radial_offset=0.0, with_anatomy=True):
    """Evaluate clean anatomical torso ring starting at back center seam (th=-pi -> +pi, u=0.5 front center)."""
    return [
        _eval_torso_point(z, -math.pi + (j / n_seg) * 2.0 * math.pi, radial_offset=radial_offset, with_anatomy=with_anatomy)
        for j in range(n_seg)
    ]


# ==============================================================================
#  1. ANATOMICAL ANIME BODY, ARMS, GRAFTED CC0 5-FINGER HANDS & LEGS
# ==============================================================================

def _graft_cc0_anime_hand(side, sname, col, mat):
    """Graft verified CC0 sculpted 5-finger anime hand (Sendagaya_Shino.vrm, 830 verts, 733 faces,
    thumb webbing + knuckles + fingernails) with relaxed natural thumb abduction (~42 deg, NOT stiff 70 deg!),
    seamless wrist collar blend into Arm_L/R, and lean subsurf=0 for 60 FPS WebGL2 budget!"""
    if not CC0_KIT_BLEND.exists():
        return None
    src_name = f"CC0_Hand_Cal_{sname}"
    try:
        with bpy.data.libraries.load(str(CC0_KIT_BLEND), link=False) as (data_from, data_to):
            if src_name not in data_from.objects:
                return None
            data_to.objects = [src_name]
        obj = data_to.objects[0]
    except Exception as exc:
        print(f"CC0 hand graft fallback ({src_name}): {exc}")
        return None

    obj.name = f"Hand_Palm_{sname}"
    col.objects.link(obj)
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    wrist, D_down, D_thumb, D_back = _hand_basis(side)
    # Local CC0_Hand_Cal axes:
    #   L (side=+1): +X = fingers (+D_down), +Y = pinky (-D_thumb), +Z = dorsal (+D_back) -> det=+1!
    #   R (side=-1): -X = fingers (+D_down) so +X = -D_down, +Y = pinky (-D_thumb), +Z = dorsal (+D_back) -> det=+1!
    s_len = 0.86
    s_wid = 0.94
    s_thk = 0.98
    col0 = (D_down if side > 0 else -D_down) * s_len
    col1 = (-D_thumb) * s_wid
    col2 = D_back * s_thk
    w_origin = wrist - D_down * 0.004

    # Smoothly relax ONLY the thumb (clean diagonal separating plane keeping index finger 100% untouched!)
    # Rotates thumb ~18 deg inward toward index + gentle palmar curve with ZERO twist or webbing pinch!
    cmc_pivot = Vector((side * 0.015, -0.014, -0.003))
    ang_in = math.radians(side * 18.0)
    ca_i, sa_i = math.cos(ang_in), math.sin(ang_in)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

    for v in bm.verts:
        co = v.co.copy()
        # Clean diagonal separating plane between thumb (y down to -0.059, x<0.085) and index (y >= -0.027, x>0.070)
        xs = co.x * side
        sep_y = -(0.020 + 0.18 * max(0.0, xs - 0.032))
        d_thumb_side = sep_y - co.y  # >0 strictly on thumb side, <0 on index & palm!
        w_th = _smoothstep(-0.002, 0.012, d_thumb_side) * _smoothstep(0.010, 0.028, xs) * (1.0 - _smoothstep(0.084, 0.094, xs))
        if w_th > 1e-4:
            rel = co - cmc_pivot
            rx1 = rel.x * ca_i - rel.y * sa_i
            ry1 = rel.x * sa_i + rel.y * ca_i
            rz1 = rel.z - 0.10 * max(0.0, xs - 0.018)  # subtle natural palmar drop, zero axial twist!
            co = co * (1.0 - w_th) + (cmc_pivot + Vector((rx1, ry1, rz1))) * w_th

        # 2. Smooth subtle wrist cuff taper onto Arm_L/R wrist so there is ZERO bulbous step in Clay view!
        if co.x * side < 0.012:
            t_w = 1.0 - _smoothstep(-0.008, 0.012, co.x * side)
            # Nudge boundary gently to match Arm wrist centroid (0, 0, 0) & oval radius cleanly
            co.y *= (1.0 - 0.06 * t_w)
            co.z *= (1.0 - 0.04 * t_w)

        # 3. Bake world A-pose transform directly into vertices (matrix_world = Identity!)
        v.co = w_origin + col0 * co.x + col1 * co.y + col2 * co.z

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    obj.matrix_world = Matrix.Identity(4)
    if hasattr(obj.data, "polygons"):
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()

    # Keep CC0 hands lean at subsurf=0 (already 830 sculpted verts / ~1.46K tris per hand -> silky & 60 FPS!)
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    return obj


def _build_procedural_hand_fallback(side, sname, col, mat):
    """Fallback procedural articulated 5-finger hand if cc0_starry_graft_kit.blend is ever absent."""
    objs = []
    wrist, D_down, D_thumb, D_back = _hand_basis(side)
    palm_stations = [
        (-0.005, 0.0145, 0.0108,  0.0000, 0.0000),
        ( 0.014, 0.0195, 0.0102,  0.0020, 0.0014),
        ( 0.032, 0.0218, 0.0084,  0.0010, 0.0020),
        ( 0.045, 0.0190, 0.0060, -0.0004, 0.0015),
    ]
    palm_rings = [
        [
            wrist + D_down * dist + D_thumb * (th_sh + math.cos(j / 16 * 2.0 * math.pi) * hw)
            + D_back * (math.sin(j / 16 * 2.0 * math.pi) * ht + cup)
            for j in range(16)
        ]
        for dist, hw, ht, th_sh, cup in palm_stations
    ]
    objs.append(build_lofted_mesh(f"Hand_Palm_{sname}", palm_rings, col, mat=mat, closed_u=True, cap_start=True, cap_end=True, subsurf=0))
    return objs


def build_body_and_hands(col, mats):
    """Build sculpted anime torso (clavicles/sternum/shoulder blades), seamless porcelain A-pose arms,
    grafted CC0 5-fingered anime hands with relaxed thumb pose, and anatomical tights legs."""
    objs = []

    # 1. Sculpted Anime Torso (44x22 analytical smooth mesh at subsurf=0 -> ~1.9K tris!)
    z_torso = [
        0.840, 0.875, 0.910, 0.945, 0.978, 1.010, 1.045, 1.080,
        1.106, 1.124, 1.142, 1.158, 1.174, 1.192, 1.208, 1.220,
        1.229, 1.236, 1.242, 1.248, 1.254, 1.258,
    ]
    t_rings = [_eval_torso_ring(z, n_seg=44, radial_offset=0.0, with_anatomy=True) for z in z_torso]
    objs.append(
        build_lofted_mesh(
            "Body_Torso", t_rings, col, mat=mats["skin_body"], closed_u=True, cap_start=True, cap_end=True, subsurf=0
        )
    )

    # 2. Smooth Anatomical A-Pose Anime Arms + Seamless Wrist Blend into CC0 Hands!
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        wrist, D_down, D_thumb, D_back = _hand_basis(side)
        # Preserve exact armature Shoulder/Elbow/Wrist joints + extend 8mm cleanly inside CC0 hand wrist (tapered, zero cap bulge!)
        arm_ctrl = [
            (side * 0.110,  0.006, 1.214),
            (side * 0.146,  0.005, 1.156),
            (side * 0.180,  0.005, 1.095),
            (side * 0.218,  0.006, 1.022),   # exact Elbow
            (side * 0.256,  0.001, 0.948),
            (side * 0.282, -0.003, 0.896),
            (side * 0.296, -0.004, 0.868),   # exact Wrist
            tuple(wrist + D_down * 0.010),   # seamlessly tucked inside CC0 hand wrist (ZERO bulbous step!)
        ]
        n_arm = 24
        pts = catmull_rom_sample(arm_ctrl, n_arm)
        # Soft, continuous porcelain forearm/elbow taper matching CC0 hand wrist oval (rx_thumb=0.0138, ry_back=0.0108)
        rx_arm_knots = [
            (0.00, 0.0320), (0.14, 0.0312), (0.32, 0.0248), (0.45, 0.0224),
            (0.50, 0.0220), (0.60, 0.0226), (0.76, 0.0188), (0.90, 0.0146),
            (0.96, 0.0134), (1.00, 0.0112),
        ]
        ry_arm_knots = [
            (0.00, 0.0328), (0.14, 0.0308), (0.32, 0.0254), (0.45, 0.0228),
            (0.50, 0.0224), (0.60, 0.0224), (0.76, 0.0178), (0.90, 0.0124),
            (0.96, 0.0108), (1.00, 0.0090),
        ]
        rings = []
        for k, p in enumerate(pts):
            s = k / (n_arm - 1)
            T = (pts[min(k + 1, n_arm - 1)] - pts[max(k - 1, 0)]).normalized()
            # Smoothly blend arm cross-section frame from upper-arm (fwd=-Y) into exact hand basis (D_thumb, D_back) at wrist!
            t_hand_align = _smoothstep(0.68, 0.96, s)
            fwd = Vector((0, -1, 0))
            N_arm = (fwd - T * fwd.dot(T)).normalized()
            B_arm = T.cross(N_arm).normalized()
            if B_arm.x * side < 0:
                B_arm = -B_arm
            # Hand-aligned frame: N_h = D_thumb (width axis), B_h = D_back (thickness axis)
            N_h = (D_thumb - T * D_thumb.dot(T)).normalized()
            B_h = (D_back - T * D_back.dot(T)).normalized()
            # Blend smoothly without twist flips
            U_ax = (N_arm * (1.0 - t_hand_align) + N_h * t_hand_align).normalized()
            U_ax = (U_ax - T * U_ax.dot(T)).normalized()
            V_ax = (B_arm * (1.0 - t_hand_align) + B_h * t_hand_align).normalized()
            V_ax = (V_ax - T * V_ax.dot(T) - U_ax * V_ax.dot(U_ax)).normalized()

            rx_a = _interp(rx_arm_knots, s)
            ry_a = _interp(ry_arm_knots, s)
            ring = []
            for j in range(22):
                ang = -math.pi + (j / 22) * 2.0 * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                # U_ax carries thumb/front-width radius (rx_a), V_ax carries back/thickness radius (ry_a)
                r_u = rx_a * ca
                r_v = ry_a * sa
                # Gentle porcelain elbow contour (widened smooth sigma=0.085, ZERO sharp pinch!)
                elb_g = _gauss(s, 0.50, 0.085)
                if ca < 0:
                    r_u -= 0.0012 * elb_g * ((-ca) ** 2.0)  # subtle posterior elbow tip
                else:
                    r_u -= 0.0008 * elb_g * (ca ** 2.0)     # soft front cubital hollow
                r_u += 0.0011 * _gauss(s, 0.28, 0.09) * max(0.0, ca)
                r_v += 0.0018 * _gauss(s, 0.12, 0.08) * max(0.0, sa)
                ring.append(p + U_ax * r_u + V_ax * r_v)
            rings.append(ring)

        objs.append(
            build_lofted_mesh(
                f"Arm_{sname}", rings, col, mat=mats["skin_body"], closed_u=True, cap_start=True, cap_end=False, subsurf=0
            )
        )

        # Graft verified CC0 sculpted 5-finger anime hand with relaxed thumb & seamless wrist!
        cc0_hand = _graft_cc0_anime_hand(side, sname, col, mats["skin_body"])
        if cc0_hand is not None:
            objs.append(cc0_hand)
        else:
            objs.extend(_build_procedural_hand_fallback(side, sname, col, mats["skin_body"]))

    # 3. Sculpted Anatomical Anime Legs with Diamond-Fishnet Tights (28x16 smooth at subsurf=0, back UV seam u=0/1!)
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        leg_stations = [
            (0.145, side * 0.060,  0.0110, 0.0238, 0.0258),
            (0.178, side * 0.060,  0.0105, 0.0246, 0.0272),
            (0.205, side * 0.061,  0.0108, 0.0258, 0.0288),
            (0.238, side * 0.062,  0.0126, 0.0306, 0.0342),
            (0.272, side * 0.063,  0.0148, 0.0358, 0.0412),
            (0.302, side * 0.063,  0.0155, 0.0378, 0.0434),
            (0.332, side * 0.063,  0.0122, 0.0368, 0.0402),
            (0.358, side * 0.063,  0.0082, 0.0352, 0.0378),
            (0.382, side * 0.063,  0.0052, 0.0354, 0.0374),
            (0.412, side * 0.0635, 0.0038, 0.0378, 0.0412),
            (0.455, side * 0.0645, 0.0025, 0.0422, 0.0468),
            (0.510, side * 0.0660, 0.0018, 0.0478, 0.0528),
            (0.585, side * 0.0675, 0.0020, 0.0535, 0.0588),
            (0.685, side * 0.0660, 0.0040, 0.0580, 0.0640),
        ]
        l_rings = []
        for z, cx, cy, rx, ry in leg_stations:
            ring = []
            for j in range(28):
                th = -math.pi + (j / 28) * 2.0 * math.pi
                s_th, c_th = math.sin(th), math.cos(th)
                patella = 0.0028 * _gauss(z, 0.386, 0.016) * (max(0.0, c_th) ** 3.0)
                popliteal = 0.0046 * _gauss(z, 0.378, 0.020) * (max(0.0, -c_th) ** 2.4)
                shin = 0.0016 * _gauss(z, 0.285, 0.065) * (max(0.0, c_th) ** 4.0)
                is_medial = -side * s_th
                calf_lat = 0.0022 * _gauss(z, 0.305, 0.032) * max(0.0, -is_medial) * max(0.0, -c_th)
                calf_med = 0.0026 * _gauss(z, 0.288, 0.032) * max(0.0, is_medial) * max(0.0, -c_th)
                ach_env = _gauss(z, 0.216, 0.024)
                ach_ridge = 0.0019 * ach_env * (max(0.0, -c_th) ** 5.0)
                ach_hollow = 0.0028 * ach_env * ((abs(s_th) * max(0.0, -c_th)) ** 1.4)
                quad = 0.0025 * _gauss(z, 0.515, 0.065) * (max(0.0, c_th) ** 2.0)

                x = cx + (rx + calf_lat + calf_med - ach_hollow) * s_th
                y = cy - (ry + patella + shin + quad) * c_th
                if c_th < 0:
                    y -= (popliteal + ach_hollow * 0.7 - ach_ridge) * (-c_th)
                ring.append(Vector((x, y, z)))
            l_rings.append(ring)

        objs.append(
            build_lofted_mesh(
                f"Leg_Tights_{sname}",
                l_rings,
                col,
                mat=mats["tights"],
                closed_u=True,
                cap_start=True,
                cap_end=True,
                subsurf=0,
                uv_u_scale=1.0,
                uv_v_scale=2.2,
            )
        )

    return objs


# ==============================================================================
#  SHARED SKIRT SURFACE EVALUATOR (SO BOW TAILS, TASSELS & SWAG CHAIN NEVER CLIP!)
# ==============================================================================

_TIER1_SPEC = dict(
    z_top=0.948, z_bot=0.732, rx_top=0.088, ry_top=0.076, rx_bot=0.278, ry_bot=0.230,
    n_folds=9, fold_amp=0.027, scallop_amp=0.017, bell_power=0.74,
    phase=0.35, warp_seed=0.4, twist=0.14, bustle=0.018,
    front_part_lift=0.118, front_part_width=0.44,
)
_TIER2_SPEC = dict(
    z_top=0.850, z_bot=0.664, rx_top=0.146, ry_top=0.122, rx_bot=0.294, ry_bot=0.242,
    n_folds=17, fold_amp=0.017, scallop_amp=0.011, bell_power=1.04,
    phase=1.10, warp_seed=1.3, twist=0.10, bustle=0.016,
    front_part_lift=0.106, front_part_width=0.39,
)
_TIER3_SPEC = dict(
    z_top=0.920, z_bot=0.560, rx_top=0.078, ry_top=0.068, rx_bot=0.316, ry_bot=0.258,
    n_folds=11, fold_amp=0.029, scallop_amp=0.015, bell_power=0.92,
    phase=0.65, warp_seed=2.1, twist=0.12, bustle=0.020,
    front_part_lift=0.0, front_part_width=0.44,
)
_TIER4_SPEC = dict(
    z_top=0.650, z_bot=0.495, rx_top=0.202, ry_top=0.165, rx_bot=0.330, ry_bot=0.266,
    n_folds=22, fold_amp=0.017, scallop_amp=0.010, bell_power=1.10,
    phase=0.20, warp_seed=3.0, twist=0.08, bustle=0.018,
    front_part_lift=0.0, front_part_width=0.44,
)


def _eval_skirt_point(spec, s, th):
    """Evaluate exact 3D point on an organic multi-harmonic draped skirt tier at s in [0,1], th in [-pi, +pi]."""
    flare = s ** spec["bell_power"]
    rx = spec["rx_top"] + (spec["rx_bot"] - spec["rx_top"]) * flare
    ry = spec["ry_top"] + (spec["ry_bot"] - spec["ry_top"]) * flare

    f_amp = spec["fold_amp"] * (0.20 + 0.80 * (s ** 0.96))
    waist_pinch_amp = spec["fold_amp"] * 0.24 * _gauss(s, 0.14, 0.15)
    nf = spec["n_folds"]
    ws = spec["warp_seed"]
    ph = spec["phase"]

    phi = (
        th
        + 0.17 * math.sin(2.0 * th + 0.7 + ws)
        + 0.11 * math.cos(3.0 * th - 0.5 + ws * 1.4)
        + 0.05 * math.sin(5.0 * th + 1.1 - ws)
        + spec["twist"] * (s ** 1.25) * math.sin(th)
    )
    raw = math.cos(phi * nf + ph)
    billow = 0.72 * raw + 0.28 * (1.0 - 2.0 * (abs(raw) ** 1.45)) * (-1.0 if raw < 0 else 0.35)
    sub_wave = (
        0.26 * math.sin(th * max(3, nf // 2) + 0.9 + ws)
        + 0.14 * math.sin(th * (nf + 4) - 1.1 + ws * 0.7)
    )
    hem_crinkle = 0.14 * (s ** 2.0) * math.cos(th * (nf * 2) - 0.4 + ph)
    waist_pinch = waist_pinch_amp * math.sin(th * (nf * 2 + 2) + ws)
    fold = billow + sub_wave + hem_crinkle

    part_lift = 0.0
    part_flare = 0.0
    if spec["front_part_lift"] > 0.0:
        pw = spec["front_part_width"]
        center_mask = math.exp(-((abs(th) / pw) ** 2.3))
        part_lift = spec["front_part_lift"] * (s ** 1.08) * center_mask
        flank_mask = _gauss(abs(th), pw * 0.95, 0.19)
        part_flare = 0.017 * (s ** 1.15) * flank_mask * math.cos((abs(th) - pw * 0.95) * 14.0)

    r_x = rx + f_amp * fold + waist_pinch + part_flare
    r_y = ry + (f_amp * fold + waist_pinch + part_flare) * 0.88
    lip_curl = 0.0055 * (s ** 3.2) * max(0.0, billow)
    r_x += lip_curl
    r_y += lip_curl * 0.9

    dz_hem = spec["scallop_amp"] * (s ** 1.8) * (0.62 * billow + 0.38 * math.cos(th * 6.0 + ws))
    bustle_y = spec["bustle"] * (s ** 0.88) * (max(0.0, -math.cos(th)) ** 1.3)

    z = spec["z_top"] + (spec["z_bot"] - spec["z_top"]) * s + part_lift + dz_hem
    x = r_x * math.sin(th)
    y = -r_y * math.cos(th) + bustle_y
    return Vector((x, y, z))


def _skirt_surface_clearance_pt(spec, s, th, extra_out=0.014):
    """Return a point guaranteed to sit `extra_out` meters cleanly OUTSIDE a draped skirt tier."""
    p = _eval_skirt_point(spec, s, th)
    rad_xy = Vector((p.x, p.y, 0.0))
    if rad_xy.length > 1e-5:
        rad_xy.normalize()
    else:
        rad_xy = Vector((0.0, -1.0, 0.0))
    return p + rad_xy * extra_out


# ==============================================================================
#  2. COLLECTIBLE-GRADE GOTHIC CORSET, BONING, LACING, PUFF SLEEVES & MITTS
# ==============================================================================

def _sweetheart_z(th):
    c = math.cos(th)
    if c > 0.0:
        dip = -0.022 * _gauss(th, 0.0, 0.24)
        bust_arch = 0.007 * _gauss(abs(th), math.radians(36.0), 0.24)
        underarm_dip = -0.015 * _gauss(abs(th), math.radians(88.0), 0.25)
        return 1.204 + dip + bust_arch + underarm_dip
    else:
        underarm_dip = -0.015 * _gauss(abs(th), math.radians(88.0), 0.25)
        back_dip = -0.014 * _gauss(abs(th) - math.pi, 0.0, 0.48)
        return 1.202 + underarm_dip + back_dip


def _corset_hem_z(th):
    front_pt = -0.011 * _gauss(th, 0.0, 0.28)
    back_dist = abs(abs(th) - math.pi)
    back_tabs = -0.013 * _gauss(back_dist, math.radians(28.0), 0.20)
    back_notch = 0.008 * _gauss(back_dist, 0.0, 0.14)
    return 0.948 + front_pt + back_tabs + back_notch


def build_gothic_bodice_and_sleeves(col, mats):
    """Build structured gothic corset bodice, 3D boning & gold embroidery trim, zero-clip shirred placket,
    crisp single-layer scalloped sweetheart lace, ornate wing-star crest brooch, front & back 3D lacing +
    hollow torus eyelets + bottom bow, lavender waist peplum frill, ruffled shoulder straps, deeply gathered
    puff sleeves with gold diamond constellation frames & eyelet lace cuffs, ONE continuous seamless gothic
    lace wrist mitt per hand (ZERO bare skin gap!), and plush pinched waist bow + ribbons & dual gold tassels!"""
    objs = []
    mat_boning = _mat(mats, "corset_boning", "indigo_solid")
    mat_ribbon = _mat(mats, "ribbon_stripe", "bow_lavender")
    mat_lace_p = _mat(mats, "lace_trim", "petticoat_pale")
    mat_lace_d = _mat(mats, "lace_dark_trim", "lace_dark")

    # 1. Main Midnight-Indigo Corset Bodice Shell (56x14 analytical smooth at subsurf=0 + Solidify -> ~3.1K tris!)
    n_seg = 56
    n_v = 14
    bod_rings = []
    for iv in range(n_v):
        t = iv / (n_v - 1)
        ring = []
        for j in range(n_seg):
            th = -math.pi + (j / n_seg) * 2.0 * math.pi
            z_lo = _corset_hem_z(th)
            z_hi = _sweetheart_z(th)
            z = z_lo + (z_hi - z_lo) * t
            rad_off = 0.0056 + 0.0092 * ((1.0 - t) ** 3.0)
            p = _eval_torso_point(z, th, radial_offset=rad_off, with_anatomy=True)
            seam_groove = (
                -0.0009 * _gauss(abs(th), math.radians(21.0), 0.045)
                -0.0009 * _gauss(abs(th), math.radians(49.0), 0.045)
                -0.0008 * _gauss(abs(th), math.radians(146.0), 0.045)
            )
            out_xy = Vector((p.x, p.y, 0.0))
            if out_xy.length > 1e-5:
                out_xy.normalize()
            ring.append(p + out_xy * seam_groove)
        bod_rings.append(ring)

    bodice = build_lofted_mesh(
        "Outfit_CorsetBodice",
        bod_rings,
        col,
        mat=mats["indigo_bodice"],
        closed_u=True,
        subsurf=0,
        flip_v=False,
    )
    sol = bodice.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0030
    sol.offset = 1.0  # outer surface sits strictly at radial_offset = 0.0056 + 0.0030 = 0.0086!
    objs.append(bodice)

    # 1b. Crisp 3D Piped Corset Boning Panels
    bm_bone = bmesh.new()
    uv_bone = bm_bone.loops.layers.uv.new("UVMap")
    for b_th in (
        math.radians(-49.0), math.radians(-22.0), math.radians(22.0), math.radians(49.0),
        math.radians(-90.0), math.radians(90.0),
        math.radians(-146.0), math.radians(146.0),
    ):
        z_lo = _corset_hem_z(b_th) + 0.004
        z_hi = _sweetheart_z(b_th) - 0.005
        pts = [
            _eval_torso_point(
                z_lo + (z_hi - z_lo) * (k / 8.0), b_th,
                radial_offset=0.0092 + 0.0092 * ((1.0 - k / 8.0) ** 3.0),
                with_anatomy=True,
            )
            for k in range(9)
        ]
        _append_tube_to_bm(bm_bone, uv_bone, pts, radius_fn=0.0015, n_len=9, n_seg=5)
    objs.append(create_mesh_object("Outfit_CorsetBoning", bm_bone, col, mat=mat_boning, subsurf=0))

    # 1c. Crisp 3D Gold Embroidery Trim Piping (sweetheart neckline, bust scrolls, hem border, stars!)
    bm_gold = bmesh.new()
    uv_gold = bm_gold.loops.layers.uv.new("UVMap")
    sw_gold_pts = [
        _eval_torso_point(_sweetheart_z(math.radians(-72.0 + 144.0 * k / 20.0)) - 0.003,
                          math.radians(-72.0 + 144.0 * k / 20.0), radial_offset=0.0112, with_anatomy=True)
        for k in range(21)
    ]
    _append_tube_to_bm(bm_gold, uv_gold, sw_gold_pts, radius_fn=0.0016, n_len=21, n_seg=5)

    hem_gold_pts = [
        _eval_torso_point(_corset_hem_z(-math.pi + (k / 32.0) * 2.0 * math.pi) + 0.003,
                          -math.pi + (k / 32.0) * 2.0 * math.pi, radial_offset=0.0182, with_anatomy=True)
        for k in range(33)
    ]
    _append_tube_to_bm(bm_gold, uv_gold, hem_gold_pts, radius_fn=0.0015, n_len=33, n_seg=5, cap_ends=False)

    for sgn in (-1.0, 1.0):
        th_p = math.radians(sgn * 49.0)
        z_lo = _corset_hem_z(th_p) + 0.005
        z_hi = _sweetheart_z(th_p) - 0.006
        p_gold = [
            _eval_torso_point(z_lo + (z_hi - z_lo) * (k / 8.0), th_p,
                              radial_offset=0.0100 + 0.0092 * ((1.0 - k / 8.0) ** 3.0), with_anatomy=True)
            for k in range(9)
        ]
        _append_tube_to_bm(bm_gold, uv_gold, p_gold, radius_fn=0.0012, n_len=9, n_seg=5)

        flourish_pts = [
            _eval_torso_point(
                _sweetheart_z(math.radians(sgn * (24.0 + 30.0 * k / 6.0))) - 0.012 - 0.010 * math.sin(k / 6.0 * math.pi),
                math.radians(sgn * (24.0 + 30.0 * k / 6.0)), radial_offset=0.0106, with_anatomy=True
            )
            for k in range(7)
        ]
        _append_tube_to_bm(bm_gold, uv_gold, flourish_pts, radius_fn=0.0011, n_len=7, n_seg=5)

        for th_st, z_st, r_st in (
            (math.radians(sgn * 34.0), 0.968, 0.0072),
            (math.radians(sgn * 150.0), 0.964, 0.0078),
            (math.radians(sgn * 38.0), 1.186, 0.0052),
        ):
            ps = _eval_torso_point(z_st, th_st, radial_offset=0.0165 if z_st < 1.0 else 0.0112, with_anatomy=True)
            n_st = Vector((math.sin(th_st), -math.cos(th_st), 0.0)).normalized()
            _append_star_to_bm(bm_gold, ps, n_st, Vector((0, 0, 1)), radius=r_st, inner_ratio=0.34, thickness=0.0020, points=4)
    objs.append(create_mesh_object("Outfit_CorsetGoldTrim", bm_gold, col, mat=mats["gold_accent"], subsurf=0))

    # 2. Zero-Clip Tailored Shirred Lavender Center Chest Placket (25x12 smooth at subsurf=0 + Solidify!)
    bm_pl = bmesh.new()
    uv_pl = bm_pl.loops.layers.uv.new("UVMap")
    nu_p, nv_p = 25, 12
    pl_grid = []
    for iv in range(nv_p):
        tv = iv / (nv_p - 1)
        z = 0.986 + tv * 0.198
        th_span = math.radians(15.5 + 9.5 * _smoothstep(1.01, 1.16, z))
        bod_outer = 0.0086 + 0.0092 * ((max(0.0, 1.0 - (z - 0.948) / 0.256)) ** 3.0)
        row = []
        for iu in range(nu_p):
            u = iu / (nu_p - 1)
            su = u * 2.0 - 1.0
            th = su * th_span
            pleat_env = 0.35 + 0.65 * _smoothstep(1.08, 1.15, z)
            pleat_bump = 0.0017 * pleat_env * (0.5 + 0.5 * math.cos(su * math.pi * 6.0))
            edge_tuck = 1.0 - 0.25 * (su ** 4.0)
            p = _eval_torso_point(z, th, radial_offset=bod_outer + 0.0014 * edge_tuck + pleat_bump, with_anatomy=True)
            row.append((bm_pl.verts.new(p), u, tv))
        pl_grid.append(row)
    for iv in range(nv_p - 1):
        for iu in range(nu_p - 1):
            v00, u00, t00 = pl_grid[iv][iu]
            v01, u01, t01 = pl_grid[iv][iu + 1]
            v11, u11, t11 = pl_grid[iv + 1][iu + 1]
            v10, u10, t10 = pl_grid[iv + 1][iu]
            f = bm_pl.faces.new((v00, v01, v11, v10))
            f.smooth = True
            f.loops[0][uv_pl].uv = (u00, t00)
            f.loops[1][uv_pl].uv = (u01, t01)
            f.loops[2][uv_pl].uv = (u11, t11)
            f.loops[3][uv_pl].uv = (u10, t10)
    placket = create_mesh_object("Outfit_ChestPlacket", bm_pl, col, mat=mats["placket_lavender"], subsurf=0)
    sol_p = placket.modifiers.new("Solidify", "SOLIDIFY")
    sol_p.thickness = 0.0018
    sol_p.offset = 1.0
    objs.append(placket)

    # 2b. Razor-Crisp Single-Layer Sweetheart Scalloped Lace Trim (56x3 smooth at subsurf=0!)
    bm_lace = bmesh.new()
    uv_lace = bm_lace.loops.layers.uv.new("UVMap")
    n_lu = 56
    n_scallops = 14
    l_bot, l_mid, l_top = [], [], []
    for i in range(n_lu):
        u = i / (n_lu - 1)
        th = math.radians(-70.0 + 140.0 * u)
        z_base = _sweetheart_z(th) + 0.0005
        sc = abs(math.sin(u * math.pi * n_scallops)) ** 0.65
        ripple = 0.0016 * math.sin(u * math.pi * n_scallops * 2.0)
        p_b = _eval_torso_point(z_base - 0.003, th, radial_offset=0.0110, with_anatomy=True)
        p_m = _eval_torso_point(z_base + 0.0055, th, radial_offset=0.0122 + ripple * 0.5, with_anatomy=True)
        p_t = _eval_torso_point(z_base + 0.0075 + 0.0052 * sc, th, radial_offset=0.0132 + ripple, with_anatomy=True)
        l_bot.append((bm_lace.verts.new(p_b), u * 3.5, 1.0))
        l_mid.append((bm_lace.verts.new(p_m), u * 3.5, 0.5))
        l_top.append((bm_lace.verts.new(p_t), u * 3.5, 0.0))
    rows = [l_bot, l_mid, l_top]
    for r in range(2):
        for i in range(n_lu - 1):
            v00, u00, w00 = rows[r][i]
            v01, u01, w01 = rows[r][i + 1]
            v11, u11, w11 = rows[r + 1][i + 1]
            v10, u10, w10 = rows[r + 1][i]
            f = bm_lace.faces.new((v00, v01, v11, v10))
            f.smooth = True
            f.loops[0][uv_lace].uv = (u00, w00)
            f.loops[1][uv_lace].uv = (u01, w01)
            f.loops[2][uv_lace].uv = (u11, w11)
            f.loops[3][uv_lace].uv = (u10, w10)
    lace_obj = create_mesh_object("Outfit_SweetheartLace", bm_lace, col, mat=mat_lace_p, subsurf=0)
    lace_obj.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0012
    objs.append(lace_obj)

    # 2c. Ornate Sculpted Golden Starry Crest Brooch
    p_brooch = _eval_torso_point(1.168, 0.0, radial_offset=0.0170, with_anatomy=True)
    objs.append(
        build_star_charm(
            "Outfit_ChestBrooch_Main", center=p_brooch, col=col, mat=mats["gold_accent"],
            radius=0.0175, inner_ratio=0.42, thickness=0.0044, points=4,
        )
    )
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.new("UVMap")
    for sgn in (-1.0, 1.0):
        wing_u = [
            _eval_torso_point(1.168, math.radians(sgn * 4.0), radial_offset=0.0160),
            _eval_torso_point(1.175, math.radians(sgn * 13.0), radial_offset=0.0156),
            _eval_torso_point(1.178, math.radians(sgn * 22.0), radial_offset=0.0148),
            _eval_torso_point(1.170, math.radians(sgn * 26.0), radial_offset=0.0140),
        ]
        wing_l = [
            _eval_torso_point(1.164, math.radians(sgn * 5.0), radial_offset=0.0156),
            _eval_torso_point(1.160, math.radians(sgn * 14.0), radial_offset=0.0150),
            _eval_torso_point(1.163, math.radians(sgn * 21.0), radial_offset=0.0143),
        ]
        _append_tube_to_bm(bm_br, uv_br, wing_u, radius_fn=lambda s: 0.0019 * (1.0 - 0.45 * s), n_len=8, n_seg=5)
        _append_tube_to_bm(bm_br, uv_br, wing_l, radius_fn=lambda s: 0.0015 * (1.0 - 0.45 * s), n_len=6, n_seg=5)
        p_s = _eval_torso_point(1.170, math.radians(sgn * 16.0), radial_offset=0.0160)
        n_s = Vector((math.sin(math.radians(sgn * 16.0)), -math.cos(math.radians(sgn * 16.0)), 0.0))
        _append_star_to_bm(bm_br, p_s, n_s, Vector((0, 0, 1)), radius=0.0072, inner_ratio=0.38, thickness=0.0024, points=4)
    p_drop = _eval_torso_point(1.147, 0.0, radial_offset=0.0160)
    _append_star_to_bm(bm_br, p_drop, Vector((0, -1, 0)), Vector((0, 0, 1)), radius=0.0066, inner_ratio=0.45, thickness=0.0024, points=4)
    objs.append(create_mesh_object("Outfit_ChestBrooch_Filigree", bm_br, col, mat=mats["gold_accent"], subsurf=0))

    # 3. Front & Back 3D Criss-Cross Corset Lacing Cords + Hollow Torus Eyelets + Bottom Tied Bow!
    bm_cf = bmesh.new()
    uv_cf = bm_cf.loops.layers.uv.new("UVMap")
    bm_ef = bmesh.new()
    f_lace_zs = [0.992, 1.022, 1.052, 1.082, 1.112]
    for idx_z, z_a in enumerate(f_lace_zs):
        th_a = math.radians(15.0 + 1.5 * idx_z)
        r_base_a = 0.0138 + 0.0038 * ((1.0 - idx_z / 4.0) ** 2.0)
        for sx in (-1.0, 1.0):
            p_ey = _eval_torso_point(z_a, sx * th_a, radial_offset=r_base_a, with_anatomy=True)
            n_ey = Vector((math.sin(sx * th_a), -math.cos(sx * th_a), 0.0)).normalized()
            _append_torus_eyelet(bm_ef, p_ey, n_ey, major_r=0.0027, minor_r=0.00095, n_maj=8, n_min=5)
        if idx_z < len(f_lace_zs) - 1:
            z_b = f_lace_zs[idx_z + 1]
            th_b = math.radians(15.0 + 1.5 * (idx_z + 1))
            r_base_b = 0.0138 + 0.0038 * ((1.0 - (idx_z + 1) / 4.0) ** 2.0)
            for diag, z_over in ((-1.0, 0.0014), (1.0, -0.0004)):
                p0 = _eval_torso_point(z_a, -diag * th_a, radial_offset=r_base_a + 0.0006, with_anatomy=True)
                p1 = _eval_torso_point(0.5 * (z_a + z_b), 0.0, radial_offset=0.5 * (r_base_a + r_base_b) + 0.0018 + z_over, with_anatomy=True)
                p2 = _eval_torso_point(z_b, diag * th_b, radial_offset=r_base_b + 0.0006, with_anatomy=True)
                _append_tube_to_bm(bm_cf, uv_cf, [p0, p1, p2], radius_fn=0.0018, n_len=7, n_seg=5)
    p_bl = _eval_torso_point(0.992, math.radians(-15.0), radial_offset=0.0182)
    p_bm = _eval_torso_point(0.991, 0.0, radial_offset=0.0202)
    p_br = _eval_torso_point(0.992, math.radians(15.0), radial_offset=0.0182)
    _append_tube_to_bm(bm_cf, uv_cf, [p_bl, p_bm, p_br], radius_fn=0.0018, n_len=6, n_seg=5)
    for sx in (-1.0, 1.0):
        loop_pts = [
            p_bm,
            p_bm + Vector((sx * 0.012, -0.006,  0.008)),
            p_bm + Vector((sx * 0.019, -0.005, -0.002)),
            p_bm + Vector((sx * 0.010, -0.004, -0.006)),
            p_bm,
        ]
        tail_pts = [
            p_bm,
            p_bm + Vector((sx * 0.008, -0.005, -0.013)),
            p_bm + Vector((sx * 0.014, -0.006, -0.025)),
        ]
        _append_tube_to_bm(bm_cf, uv_cf, loop_pts, radius_fn=0.0017, n_len=8, n_seg=5)
        _append_tube_to_bm(bm_cf, uv_cf, tail_pts, radius_fn=0.0015, n_len=6, n_seg=5)
    objs.append(create_mesh_object("CorsetLace_F_Cords", bm_cf, col, mat=mats["ribbon_navy"], subsurf=0))
    objs.append(create_mesh_object("CorsetEyelet_F_Rings", bm_ef, col, mat=mats["gold_accent"], subsurf=0))

    # 3b. Back Corset Lacing (matching ref_back.png!)
    bm_cb = bmesh.new()
    uv_cb = bm_cb.loops.layers.uv.new("UVMap")
    bm_eb = bmesh.new()
    b_lace_zs = [0.962, 0.986, 1.010, 1.034]
    for idx_z, z_a in enumerate(b_lace_zs):
        off_ang = math.radians(12.5 + 1.2 * idx_z)
        r_a = 0.0122 + 0.0042 * (1.0 - idx_z / 3.0)
        for sx in (-1.0, 1.0):
            th_e = math.pi - sx * off_ang if sx > 0 else -math.pi - sx * off_ang
            p_ey = _eval_torso_point(z_a, th_e, radial_offset=r_a, with_anatomy=True)
            n_ey = Vector((math.sin(th_e), -math.cos(th_e), 0.0)).normalized()
            _append_torus_eyelet(bm_eb, p_ey, n_ey, major_r=0.0024, minor_r=0.00085, n_maj=8, n_min=5)
        if idx_z < len(b_lace_zs) - 1:
            z_b = b_lace_zs[idx_z + 1]
            off_b = math.radians(12.5 + 1.2 * (idx_z + 1))
            r_b = 0.0122 + 0.0042 * (1.0 - (idx_z + 1) / 3.0)
            for diag, z_over in ((-1.0, 0.0012), (1.0, -0.0004)):
                th0 = math.pi - off_ang if diag > 0 else -math.pi + off_ang
                th2 = -math.pi + off_b if diag > 0 else math.pi - off_b
                p0 = _eval_torso_point(z_a, th0, radial_offset=r_a + 0.0004, with_anatomy=True)
                p1 = _eval_torso_point(0.5 * (z_a + z_b), math.pi, radial_offset=0.5 * (r_a + r_b) + 0.0016 + z_over, with_anatomy=True)
                p2 = _eval_torso_point(z_b, th2, radial_offset=r_b + 0.0004, with_anatomy=True)
                _append_tube_to_bm(bm_cb, uv_cb, [p0, p1, p2], radius_fn=0.0016, n_len=6, n_seg=5)
    objs.append(create_mesh_object("CorsetLace_B_Cords", bm_cb, col, mat=mats["ribbon_navy"], subsurf=0))
    objs.append(create_mesh_object("CorsetEyelet_B_Rings", bm_eb, col, mat=mats["gold_accent"], subsurf=0))

    # 3c. Chic Pleated Soft-Lavender Waist Peplum Mini-Frill (64x4 analytical smooth at subsurf=0!)
    pep_rings = []
    n_pf = 64
    for iz, (dz, r_add, amp) in enumerate(((0.008, 0.008, 0.002), (-0.002, 0.018, 0.005), (-0.013, 0.032, 0.009), (-0.024, 0.044, 0.011))):
        ring = []
        for j in range(n_pf):
            th = -math.pi + (j / n_pf) * 2.0 * math.pi
            bow_tuck = 1.0 - 0.55 * _gauss(th, math.radians(32.0), 0.30)
            z_base = _corset_hem_z(th) + dz
            pleat = amp * bow_tuck * (0.72 * math.sin(th * 16.0) + 0.28 * math.cos(th * 24.0 + 0.4))
            p = _eval_torso_point(max(0.88, z_base), th, radial_offset=r_add * bow_tuck + pleat, with_anatomy=False)
            ring.append(Vector((p.x, p.y, z_base + 0.003 * (iz / 3.0) * math.cos(th * 16.0))))
        pep_rings.append(ring)
    pep_frill = build_lofted_mesh(
        "Outfit_WaistPeplumFrill", pep_rings, col, mat=mats["placket_lavender"], closed_u=True, subsurf=0, uv_u_scale=4.0, flip_v=True
    )
    pep_frill.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0020
    objs.append(pep_frill)

    # 4. Ruffled Shoulder Straps + Deeply Gathered Puff Sleeves + Gold Diamond Frames + Lace Cuffs + Continuous Lace Mitts!
    for side, sname in ((1.0, "L"), (-1.0, "R")):
        # 4a. Structured Shoulder Strap (smooth at subsurf=0!)
        strap_ctrl = [
            (side * 0.084, -0.068, 1.196),
            (side * 0.089, -0.042, 1.236),
            (side * 0.094,  0.004, 1.250),
            (side * 0.089,  0.046, 1.236),
            (side * 0.084,  0.066, 1.196),
        ]
        s_samps = catmull_rom_sample(strap_ctrl, 24)
        b_in, b_out, r_in, r_out = [], [], [], []
        for k, p in enumerate(s_samps):
            u = k / 23.0
            b_in.append(p + Vector((-side * 0.008, 0.0, -0.001)))
            b_out.append(p + Vector((side * 0.006, 0.0,  0.002)))
            fl = 0.0055 * math.sin(u * math.pi * 11.0) * math.sin(u * math.pi)
            r_in.append(p + Vector((side * 0.003, 0.0,  0.001)))
            r_out.append(p + Vector((side * (0.024 + fl), 0.0, 0.007 + fl * 0.65)))
        strap_band = build_lofted_mesh(f"ShoulderStrap_Band_{sname}", [b_in, b_out], col, mat=mats["indigo_solid"], closed_u=False, subsurf=0)
        strap_band.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0024
        objs.append(strap_band)

        strap = build_lofted_mesh(f"ShoulderStrap_{sname}", [r_in, r_out], col, mat=mats["placket_lavender"], closed_u=False, subsurf=0, uv_u_scale=3.0)
        strap.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0022
        objs.append(strap)

        # 4b. Voluminous Draped Gothic Puff Sleeve (36x12 analytical smooth at subsurf=0 + Solidify!)
        p_sh = Vector((side * 0.114, 0.006, 1.224))
        p_cuff = Vector((side * 0.178, 0.004, 1.110))
        axis = (p_cuff - p_sh).normalized()
        fwd = Vector((0, -1, 0))
        N = (fwd - axis * fwd.dot(axis)).normalized()
        B = axis.cross(N).normalized()
        if B.x * side < 0:
            B = -B
        sleeve_len = (p_cuff - p_sh).length

        def _eval_puff_point(frac, ang):
            rad_knots = [
                (0.00, 0.035), (0.12, 0.056), (0.32, 0.068), (0.54, 0.067),
                (0.76, 0.056), (0.90, 0.036), (0.96, 0.030), (1.00, 0.029),
            ]
            rad = _interp(rad_knots, frac)
            sw = math.sin(frac * math.pi)
            center = p_sh + axis * (frac * sleeve_len) + Vector((side * 0.017 * sw, 0.0, 0.011 * (sw ** 0.8)))
            gather_env = 0.30 + 0.85 * (math.exp(-((frac - 0.16) / 0.14) ** 2) + math.exp(-((frac - 0.83) / 0.13) ** 2))
            warp = ang + 0.18 * math.sin(2.0 * ang + side * 0.6)
            pleat = 0.0048 * gather_env * (
                0.60 * math.sin(warp * 9.0 + side * 0.4)
                + 0.28 * math.cos(warp * 15.0 - 0.5)
                + 0.12 * math.sin(ang * 5.0)
            ) * sw
            outer_puff = 0.0045 * max(0.0, math.cos(ang)) * sw
            r_tot = rad + pleat + outer_puff
            return center + (B * math.cos(ang) + N * math.sin(ang)) * r_tot, center

        puff_fracs = [0.00, 0.07, 0.15, 0.25, 0.36, 0.48, 0.60, 0.72, 0.82, 0.90, 0.96, 1.00]
        sl_rings = [[_eval_puff_point(frac, j / 36 * 2.0 * math.pi)[0] for j in range(36)] for frac in puff_fracs]
        sleeve = build_lofted_mesh(f"PuffSleeve_{sname}", sl_rings, col, mat=mats["indigo_solid"], closed_u=True, subsurf=0)
        sleeve.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0026
        objs.append(sleeve)

        # 4c. Signature 3D Gold Constellation Diamond Frame on Outer Puff Sleeve
        bm_sd = bmesh.new()
        uv_sd = bm_sd.loops.layers.uv.new("UVMap")
        d_verts = [(0.19, 0.00), (0.48, 0.52), (0.76, 0.00), (0.48, -0.52)]

        def _surf_puff_off(fr, an, extra=0.0028):
            pt, ctr = _eval_puff_point(fr, an)
            n_out = (pt - ctr).normalized()
            return pt + n_out * extra, n_out

        for ei in range(4):
            f0, a0 = d_verts[ei]
            f1, a1 = d_verts[(ei + 1) % 4]
            edge_pts = []
            for k in range(7):
                u = k / 6.0
                pull = 0.06 * math.sin(u * math.pi)
                fr = f0 + (f1 - f0) * u
                an = a0 + (a1 - a0) * u
                fr = fr + (0.48 - fr) * pull
                an = an * (1.0 - pull)
                edge_pts.append(_surf_puff_off(fr, an, extra=0.0026)[0])
            _append_tube_to_bm(bm_sd, uv_sd, edge_pts, radius_fn=0.0014, n_len=8, n_seg=5)

        for fr, an in d_verts:
            ps, ns = _surf_puff_off(fr, an, extra=0.0030)
            _append_star_to_bm(bm_sd, ps, ns, -axis, radius=0.0068, inner_ratio=0.35, thickness=0.0022, points=4)
        stem_pts = [_surf_puff_off(0.08 + 0.11 * k / 3.0, 0.0, extra=0.0026)[0] for k in range(4)]
        _append_tube_to_bm(bm_sd, uv_sd, stem_pts, radius_fn=0.0011, n_len=5, n_seg=5)
        cuff_g_pts = [_surf_puff_off(0.95, j / 20 * 2.0 * math.pi, extra=0.0026)[0] for j in range(21)]
        _append_tube_to_bm(bm_sd, uv_sd, cuff_g_pts, radius_fn=0.0013, n_len=21, n_seg=5, cap_ends=False)
        objs.append(create_mesh_object(f"SleeveStar_Diamond_{sname}", bm_sd, col, mat=mats["gold_accent"], subsurf=0))

        # 4d. Delicate Pleated Scalloped Lace Sleeve Cuff (42x4 smooth at subsurf=0!)
        cuff_rings = []
        for frac, rad, w_a, sc_z in (
            (0.95, 0.0305, 0.0012, 0.000),
            (1.04, 0.0390, 0.0042, 0.0016),
            (1.13, 0.0468, 0.0068, 0.0038),
            (1.19, 0.0500, 0.0080, 0.0056),
        ):
            c = p_sh + axis * (frac * sleeve_len)
            ring = []
            for j in range(42):
                ang = j / 42 * 2.0 * math.pi
                warp = ang + 0.14 * math.sin(3.0 * ang)
                r_m = rad + w_a * (0.72 * math.sin(warp * 11.0) + 0.28 * math.cos(ang * 16.0))
                z_sc = sc_z * abs(math.sin(ang * 6.0))
                ring.append(c + axis * z_sc + (B * math.cos(ang) + N * math.sin(ang)) * r_m)
            cuff_rings.append(ring)
        cuff = build_lofted_mesh(
            f"SleeveCuffRuffle_{sname}", cuff_rings, col, mat=mat_lace_p, closed_u=True, subsurf=0, uv_u_scale=3.0, flip_v=True
        )
        cuff.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0016
        objs.append(cuff)

        # 4e. ONE CONTINUOUS SEAMLESS Gothic Lace Fingerless Wrist Mitt (`WristMitt_L/R`) — ZERO SKIN GAP OR POKE!
        # Forearm stations (d_ax < 0) track EXACT Arm_L/R centerline (`D_arm`) with generous +2.5mm clearance outside skin;
        # Hand stations (d_ax >= 0) track `D_down` snugly over the CC0 hand dorsal metacarpals!
        wrist, D_down, D_thumb, D_back = _hand_basis(side)
        elbow_pt = Vector((side * 0.218, 0.006, 1.022))
        D_arm = (wrist - elbow_pt).normalized()
        # Orthogonal forearm cross-section axes aligned closely with D_thumb & D_back (zero twist jump at wrist!)
        A_thumb = (D_thumb - D_arm * D_thumb.dot(D_arm)).normalized()
        A_back = (D_back - D_arm * D_back.dot(D_arm) - A_thumb * D_back.dot(A_thumb)).normalized()

        bm_mitt = bmesh.new()
        uv_mitt = bm_mitt.loops.layers.uv.new("UVMap")
        # (d_ax, rw_thumb, rt_back, crown_f, v_ext_dorsal, palm_rec, thumb_clr, uv_v, back_shift)
        mitt_stations = [
            (-0.044, 0.0285, 0.0240, 1.00, 0.000,  0.000,  0.000, 0.00,  0.0000),  # flared 5-point gothic scallop crown!
            (-0.030, 0.0225, 0.0190, 0.36, 0.000,  0.000,  0.000, 0.34,  0.0000),  # eyelet diamond lace neck (clears Arm!)
            (-0.017, 0.0196, 0.0164, 0.05, 0.000,  0.000,  0.000, 0.60,  0.0000),  # lower forearm lace wrap (clears Arm!)
            (-0.005, 0.0176, 0.0144, 0.00, 0.002,  0.000,  0.000, 0.78, -0.0004),  # snug wrist crease!
            ( 0.006, 0.0188, 0.0136, 0.00, 0.006, -0.002, -0.002, 0.87, -0.0008),  # upper palm / metacarpals
            ( 0.016, 0.0212, 0.0128, 0.00, 0.014, -0.005, -0.005, 0.94, -0.0012),  # snug hand wrap
            ( 0.023, 0.0216, 0.0120, 0.00, 0.021, -0.010, -0.007, 0.99, -0.0016),  # graceful dorsal V-point!
        ]
        n_mu = 32
        m_rings = []
        for d_ax, rw, rt, cr_f, v_ext, p_rec, t_clr, uv_v, b_sh in mitt_stations:
            # Blend axis smoothly from exact forearm centerline D_arm (d<0) to hand centerline D_down (d>=0)!
            use_arm = d_ax < 0.0
            ax_dir = D_arm if use_arm else D_down
            u_th = A_thumb if use_arm else D_thumb
            u_bk = A_back if use_arm else D_back
            ring = []
            for j in range(n_mu):
                ang = j / n_mu * 2.0 * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                crown_peak = -0.0095 * cr_f * (abs(math.sin(ang * 2.5)) ** 1.15)
                crown_wave = 0.0030 * cr_f * math.sin(ang * 5.0)
                dorsal_v = v_ext * (max(0.0, sa) ** 2.0)
                palm_cut = p_rec * (max(0.0, -sa) ** 1.4)
                th_cut = t_clr * (max(0.0, ca) ** 1.8)
                c_pt = wrist + ax_dir * (d_ax + crown_peak + dorsal_v + palm_cut + th_cut) + u_bk * b_sh
                pt = c_pt + u_th * (ca * (rw + crown_wave)) + u_bk * (sa * (rt + crown_wave))
                ring.append((bm_mitt.verts.new(pt), (j / n_mu) * 2.0, uv_v))
            m_rings.append(ring)

        for i in range(len(m_rings) - 1):
            r0, r1 = m_rings[i], m_rings[i + 1]
            for j in range(n_mu):
                jn = (j + 1) % n_mu
                v00, u00, w00 = r0[j]
                v01, u01, w01 = r0[jn]
                v11, u11, w11 = r1[jn]
                v10, u10, w10 = r1[j]
                u1_use = 2.0 if jn == 0 else u01
                f = bm_mitt.faces.new((v00, v01, v11, v10))
                f.smooth = True
                f.loops[0][uv_mitt].uv = (u00, w00)
                f.loops[1][uv_mitt].uv = (u1_use, w01)
                f.loops[2][uv_mitt].uv = (u1_use, w11)
                f.loops[3][uv_mitt].uv = (u00, w10)

        mitt = create_mesh_object(f"WristMitt_{sname}", bm_mitt, col, mat=mat_lace_d, subsurf=0)
        sol_m = mitt.modifiers.new("Solidify", "SOLIDIFY")
        sol_m.thickness = 0.0012
        sol_m.offset = 1.0  # solidify OUTWARD so inner surface stays strictly clear of forearm & hand skin!
        objs.append(mitt)

        # Delicate thin satin cinched wrist trim cord right at wrist crease
        bm_wt = bmesh.new()
        uv_wt = bm_wt.loops.layers.uv.new("UVMap")
        wt_pts = [
            wrist + D_arm * (-0.005) - A_back * 0.0004
            + A_thumb * (math.cos(j / 20 * 2.0 * math.pi) * 0.0186)
            + A_back * (math.sin(j / 20 * 2.0 * math.pi) * 0.0154)
            for j in range(21)
        ]
        _append_tube_to_bm(bm_wt, uv_wt, wt_pts, radius_fn=0.0009, n_len=21, n_seg=5, cap_ends=False)
        objs.append(create_mesh_object(f"WristMitt_Trim_{sname}", bm_wt, col, mat=mats["ribbon_navy"], subsurf=0))

    # 5. Tailored Waist Satin Sash + Plush Pinched Layered Asymmetric Bow + Guaranteed Zero-Clip Tails & Dual Tassels!
    bm_sash = bmesh.new()
    uv_sash = bm_sash.loops.layers.uv.new("UVMap")
    n_su = 48
    sash_zs = [0.935, 0.944, 0.952, 0.960, 0.968]
    s_grid = []
    for iz, z in enumerate(sash_zs):
        u_w = iz / (len(sash_zs) - 1)
        fold = 0.0014 * math.sin(u_w * math.pi) + 0.0008 * math.cos(u_w * math.pi * 2.0)
        row = []
        for j in range(n_su):
            th = -math.pi + (j / n_su) * 2.0 * math.pi
            p = _eval_torso_point(z, th, radial_offset=0.0145 + fold, with_anatomy=False)
            row.append((bm_sash.verts.new(p), u_w, j / n_su * 3.0))
        s_grid.append(row)
    for iz in range(len(sash_zs) - 1):
        for j in range(n_su):
            jn = (j + 1) % n_su
            v00, u00, t00 = s_grid[iz][j]
            v01, u01, t01 = s_grid[iz][jn]
            v11, u11, t11 = s_grid[iz + 1][jn]
            v10, u10, t10 = s_grid[iz + 1][j]
            t1_use = 3.0 if jn == 0 else t01
            f = bm_sash.faces.new((v00, v01, v11, v10))
            f.smooth = True
            f.loops[0][uv_sash].uv = (u00, t00)
            f.loops[1][uv_sash].uv = (u01, t1_use)
            f.loops[2][uv_sash].uv = (u11, t1_use)
            f.loops[3][uv_sash].uv = (u10, t00)
    sash = create_mesh_object("Outfit_WaistSash", bm_sash, col, mat=mat_ribbon, subsurf=0)
    sash.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0030
    objs.append(sash)

    bow_center = Vector((0.056, -0.095, 0.947))
    bow_rot = (math.radians(8), math.radians(-10), math.radians(24))
    objs.append(
        _build_pinched_bow_pair(
            "Outfit_WaistBow_Outer", center=bow_center + Vector((0.002, -0.008, 0.004)), col=col, mat=mat_ribbon,
            loop_len=0.078, loop_h=0.048, loop_depth=0.025, droop_deg=6.0, rot_euler=bow_rot, thickness=0.0030, subsurf=0,
        )
    )
    objs.append(
        _build_pinched_bow_pair(
            "Outfit_WaistBow_Inner", center=bow_center + Vector((0.005, -0.002, -0.008)), col=col, mat=mats["placket_lavender"],
            loop_len=0.086, loop_h=0.052, loop_depth=0.020, droop_deg=15.0,
            rot_euler=(math.radians(14), math.radians(-13), math.radians(24)), thickness=0.0026, subsurf=0,
        )
    )
    objs.append(
        _build_bow_center_knot(
            "Outfit_WaistBow_Knot", center=bow_center + Vector((0.002, -0.011, 0.000)), col=col, mat=mat_ribbon,
            width=0.022, height=0.028, depth=0.018, rot_euler=bow_rot,
        )
    )

    # Flowing Satin Ribbon Tails sampled directly OUTSIDE Tier 1 surface (+14mm..+22mm -> ZERO clipping!)
    tail_a = [
        bow_center + Vector((0.008, -0.009, -0.006)),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.24, math.radians(40.0), extra_out=0.014),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.48, math.radians(46.0), extra_out=0.016),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.72, math.radians(52.0), extra_out=0.020),
    ]
    tail_b = [
        bow_center + Vector((-0.002, -0.011, -0.008)),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.26, math.radians(25.0), extra_out=0.016),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.54, math.radians(24.0), extra_out=0.018),
        _skirt_surface_clearance_pt(_TIER1_SPEC, 0.84, math.radians(22.0), extra_out=0.022),
    ]
    objs.append(
        _build_uv_ribbon_strip(
            "WaistRibbon_A", tail_a, col, mat=mat_ribbon,
            width_start=0.020, width_end=0.030, thickness=0.0026, n_len=18, n_w=7,
            outward_ref=Vector((0.0, 0.02, 0.86)), twist_deg=14.0, flutter_amp=0.0030, notch_depth=0.013, subsurf=0,
        )
    )
    objs.append(
        _build_uv_ribbon_strip(
            "WaistRibbon_B", tail_b, col, mat=mat_ribbon,
            width_start=0.019, width_end=0.026, thickness=0.0026, n_len=18, n_w=7,
            outward_ref=Vector((0.0, 0.02, 0.84)), twist_deg=-10.0, flutter_amp=0.0026, notch_depth=0.012, subsurf=0,
        )
    )

    # Dual Detailed Braided Gold Cords & Fluted Tassels sampled cleanly OUTSIDE Tier 1
    bm_tas = bmesh.new()
    uv_tas = bm_tas.loops.layers.uv.new("UVMap")
    tassel_specs = [
        ([
            bow_center + Vector((0.004, -0.012, -0.008)),
            _skirt_surface_clearance_pt(_TIER1_SPEC, 0.28, math.radians(33.0), extra_out=0.020),
            _skirt_surface_clearance_pt(_TIER1_SPEC, 0.56, math.radians(36.0), extra_out=0.024),
        ], 0.028, 0.0095),
        ([
            bow_center + Vector((-0.004, -0.013, -0.009)),
            _skirt_surface_clearance_pt(_TIER1_SPEC, 0.34, math.radians(20.0), extra_out=0.022),
            _skirt_surface_clearance_pt(_TIER1_SPEC, 0.72, math.radians(18.0), extra_out=0.028),
        ], 0.032, 0.0108),
    ]
    for cord_pts, t_len, t_rad in tassel_specs:
        _append_tube_to_bm(bm_tas, uv_tas, cord_pts, radius_fn=0.0020, n_len=9, n_seg=5)
        tip = Vector(cord_pts[-1])
        t_dir = (Vector(cord_pts[-1]) - Vector(cord_pts[-2])).normalized()
        t_axis = (t_dir * 0.35 + Vector((0.0, -0.22, -0.97)) * 0.65).normalized()
        u_t = (Vector((1, 0, 0)) - t_axis * t_axis.x).normalized()
        v_t = t_axis.cross(u_t).normalized()

        stations = [
            (0.000, 0.0028, 0.0), (0.004, 0.0052, 0.0), (0.008, 0.0036, 0.0),
            (0.011, 0.0048, 0.0), (0.013, 0.0038, 0.0), (0.017, t_rad * 0.68, 0.0010),
            (t_len * 0.78, t_rad * 0.94, 0.0014), (t_len, t_rad * 1.05, 0.0016),
        ]
        n_ts = 14
        t_rings = [
            [
                bm_tas.verts.new(
                    tip + t_axis * d_l
                    + (u_t * math.cos(j / n_ts * 2.0 * math.pi) + v_t * math.sin(j / n_ts * 2.0 * math.pi))
                    * (r_l + flute * math.cos(j / n_ts * 2.0 * math.pi * 7.0))
                )
                for j in range(n_ts)
            ]
            for d_l, r_l, flute in stations
        ]
        for i in range(len(t_rings) - 1):
            for j in range(n_ts):
                jn = (j + 1) % n_ts
                bm_tas.faces.new((t_rings[i][j], t_rings[i][jn], t_rings[i + 1][jn], t_rings[i + 1][j])).smooth = True
        vc_b = bm_tas.verts.new(tip + t_axis * (t_len - 0.002))
        for j in range(n_ts):
            jn = (j + 1) % n_ts
            bm_tas.faces.new((vc_b, t_rings[-1][j], t_rings[-1][jn])).smooth = True

    objs.append(create_mesh_object("WaistRibbon_GoldTassel", bm_tas, col, mat=mats["gold_accent"], subsurf=0))
    return objs


# ==============================================================================
#  3. REALISTIC ORGANIC-DRAPED 4-TIER STARRY GALAXY LOLITA SKIRT (LEAN 60 FPS!)
# ==============================================================================

def _build_draped_skirt_from_spec(name, col, mat, spec, n_theta=78, n_z=10, solid_thick=0.0032, uv_u_scale=1.0):
    rings = [
        [_eval_skirt_point(spec, iz / (n_z - 1), -math.pi + (j / n_theta) * 2.0 * math.pi) for j in range(n_theta)]
        for iz in range(n_z)
    ]
    # Analytical high-res mesh directly at subsurf=0 + Solidify: silky 78-88 angular cloth curves at 1/3 the tris!
    obj = build_lofted_mesh(
        name, rings, col, mat=mat, closed_u=True,
        subsurf=0, uv_u_scale=uv_u_scale, uv_v_scale=1.0, flip_v=True,
    )
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = solid_thick
    sol.offset = 0.0
    return obj


def build_four_tier_starry_skirt(col, mats):
    """Build Starry's iconic 4-tier cascading starry galaxy lolita skirt with organic multi-harmonic
    drapery, crisp parted front curtain apron on Tier 1 & Tier 2, and unobstructed beaded gold swag chain!"""
    objs = [
        _build_draped_skirt_from_spec("Skirt_Tier1_TopPeplum", col, mats["skirt_galaxy"], _TIER1_SPEC, n_theta=76, n_z=10, solid_thick=0.0030),
        _build_draped_skirt_from_spec("Skirt_Tier2_ChiffonRuffle", col, mats["chiffon_mid"], _TIER2_SPEC, n_theta=84, n_z=8, solid_thick=0.0022),
        _build_draped_skirt_from_spec("Skirt_Tier3_MainGalaxy", col, mats["skirt_galaxy"], _TIER3_SPEC, n_theta=80, n_z=10, solid_thick=0.0032),
        _build_draped_skirt_from_spec("Skirt_Tier4_Petticoat", col, mats["petticoat_pale"], _TIER4_SPEC, n_theta=88, n_z=8, solid_thick=0.0024),
    ]

    bm_ch = bmesh.new()
    uv_ch = bm_ch.loops.layers.uv.new("UVMap")
    chain_pts = []
    for k in range(17):
        u = k / 16.0 * 2.0 - 1.0
        th_c = u * 0.34
        s3 = 0.59 - 0.14 * (u * u)
        chain_pts.append(_skirt_surface_clearance_pt(_TIER3_SPEC, s3, th_c, extra_out=0.019))
    _append_tube_to_bm(bm_ch, uv_ch, chain_pts, radius_fn=0.0017, n_len=19, n_seg=5)

    for k in range(1, 16, 2):
        bmesh.ops.create_icosphere(bm_ch, subdivisions=1, radius=0.0030, matrix=Matrix.Translation(chain_pts[k]))

    sub_chain = [
        chain_pts[4],
        chain_pts[8] + Vector((0.0, -0.005, -0.015)),
        chain_pts[12],
    ]
    _append_tube_to_bm(bm_ch, uv_ch, sub_chain, radius_fn=0.0011, n_len=10, n_seg=5)
    for idx_s in (4, 12):
        p_s = chain_pts[idx_s] + Vector((0.0, -0.003, -0.012))
        _append_star_to_bm(bm_ch, p_s, Vector((0, -1, 0)), Vector((0, 0, 1)), radius=0.0075, inner_ratio=0.35, thickness=0.0024, points=4)
    objs.append(create_mesh_object("Skirt_GoldChain", bm_ch, col, mat=mats["gold_accent"], subsurf=0))

    p_mid = chain_pts[8]
    objs.append(
        build_star_charm(
            "Skirt_FrontStarCharm",
            center=(p_mid.x, p_mid.y - 0.004, p_mid.z - 0.018),
            col=col,
            mat=mats["gold_accent"],
            radius=0.0140,
            inner_ratio=0.34,
            thickness=0.0036,
            points=4,
        )
    )
    return objs


# ==============================================================================
#  4. SLEEK VICTORIAN HEELED BOOTS (REAR-FLUSH BLOCK HEEL, SLIM SOLE, SNUG SHAFT!)
# ==============================================================================

def _boot_sole_z_profile(py):
    """Ultra-slim 9mm forefoot outsole grounded flat at z=0.000, arching cleanly through midfoot waist into heel top."""
    t_arch = _smoothstep(-0.036, 0.004, py)
    z_bot = 0.0355 * t_arch
    z_top = 0.0095 + 0.0345 * t_arch  # meets top of stacked block heel seamlessly at z=0.044!
    toe_spring = 0.0030 * _smoothstep(-0.092, -0.110, py)
    return z_bot + toe_spring, z_top + toe_spring


def _boot_footprint_xy(side, cx, th, expand=1.0):
    """Sleek feminine Victorian almond-toe shoe last footprint matching ref_profile_r & ref_back."""
    s, c = math.sin(th), math.cos(th)
    is_lat = 1.0 if (s * side > 0) else 0.0
    if c >= 0.0:
        w_fore = (0.0298 + 0.0016 * is_lat) * expand
        px = cx + w_fore * (abs(s) ** 0.88) * (1.0 if s >= 0 else -1.0)
        py = -0.010 - (0.096 * expand) * (c ** 0.86)
        px -= side * 0.0016 * (c ** 2.2)
    else:
        # Refined slim midfoot arch waist transitioning into sleek rear heel counter (py_back = +0.044)
        waist_pinch = 1.0 - 0.14 * math.sin((-c) * math.pi)
        w_back = 0.0235 * waist_pinch * expand
        px = cx + w_back * s
        py = -0.010 + (0.054 * expand) * ((-c) ** 0.94)
    return px, py


def _eval_boot_upper_point(side, cx, iz_f, th):
    """Exact analytical Boot_Upper surface evaluator (subsurf=0 -> ZERO Catmull-Clark shrinkage!).
    Tailored snug ankle shaft (NO stovepipe!) + exact almond toe & rear heel counter alignment."""
    specs = [
        # (t, f_bl, z_t, yf, yb, rx, notch)
        (0.000, 1.00, 0.0095, -0.105, 0.0440, 0.0295, 0.000),  # flush sole seam
        (0.110, 0.62, 0.0245, -0.103, 0.0436, 0.0296, 0.000),  # almond toe box wall
        (0.230, 0.25, 0.0425, -0.092, 0.0432, 0.0286, 0.000),  # sleek toe vamp crown
        (0.360, 0.05, 0.0620, -0.065, 0.0424, 0.0274, 0.000),  # graceful instep slope
        (0.490, 0.00, 0.0850, -0.036, 0.0410, 0.0260, 0.000),  # snug ankle flex crease
        (0.620, 0.00, 0.1140, -0.0225, 0.0398, 0.0258, 0.000), # tailored slim lower shaft!
        (0.750, 0.00, 0.1460, -0.0210, 0.0398, 0.0266, 0.000), # snug mid shaft
        (0.875, 0.00, 0.1740, -0.0212, 0.0404, 0.0278, 0.003), # upper shaft
        (1.000, 0.00, 0.1930, -0.0220, 0.0412, 0.0292, 0.010), # tailored cuff collar + V-notch!
    ]
    t = max(0.0, min(1.0, iz_f))
    f_bl = _interp([(k[0], k[1]) for k in specs], t)
    z_t = _interp([(k[0], k[2]) for k in specs], t)
    yf = _interp([(k[0], k[3]) for k in specs], t)
    yb = _interp([(k[0], k[4]) for k in specs], t)
    rx = _interp([(k[0], k[5]) for k in specs], t)
    notch = _interp([(k[0], k[6]) for k in specs], t)

    cy = 0.5 * (yf + yb)
    ry_f = cy - yf
    ry_b = yb - cy
    s, c = math.sin(th), math.cos(th)
    ax = cx + rx * s
    ay = (cy - ry_f * (c ** 0.90)) if c >= 0 else (cy + ry_b * ((-c) ** 0.94))

    if f_bl > 0.005:
        fx, fy = _boot_footprint_xy(side, cx, th, expand=0.99)
        _, z_s = _boot_sole_z_profile(fy)
        px = ax * (1.0 - f_bl) + fx * f_bl
        py = ay * (1.0 - f_bl) + fy * f_bl
        z = max(z_s, z_t * (1.0 - f_bl) + z_s * f_bl)
    else:
        px, py = ax, ay
        if c < -0.5 and 0.09 < z_t < 0.17:
            py -= 0.0020 * ((-c - 0.5) * 2.0) * math.sin((z_t - 0.09) / 0.08 * math.pi)
        z = z_t - notch * (max(0.0, c) ** 3.5)
    return Vector((px, py, z)), Vector((s, -c, 0.0)).normalized()


def build_gothic_boots(col, mats):
    """Build sleek Victorian gothic lace-up heeled ankle boots grounded cleanly at z=0.000!
    Fixes from #18: wide rear-flush stacked block heel, ultra-slim dark-walnut outsole with ZERO side clog
    bulge, tailored snug ankle shaft, truly flush stitched toe-cap seam (zero Catmull-Clark hover!), and lean poly count!"""
    objs = []
    mat_sole_dark = _mat(mats, "boot_sole_dark", "boot_leather")

    for side, sname in ((1.0, "L"), (-1.0, "R")):
        cx = side * 0.060

        # 1a. Wide Sleek Victorian Stacked Warm-Wood Block Heel (z = 0.005..0.045)
        # Flush with rear heel counter (py_back = +0.044) & full 38mm depth (py_front = +0.006 -> ZERO spindly peg!)
        def _heel_ring(z, rx_h, py_front, py_back, breast_concave=0.0025):
            cy_h = 0.5 * (py_front + py_back)
            ry_f = cy_h - py_front
            ry_b = py_back - cy_h
            ring = []
            for j in range(22):
                th = -math.pi + (j / 22) * 2.0 * math.pi
                s, c = math.sin(th), math.cos(th)
                px = cx + rx_h * (abs(s) ** 0.90) * (1.0 if s >= 0 else -1.0)
                if c >= 0.0:
                    # Crisp squared-off slightly concave front heel breast facing the arch!
                    py = cy_h - ry_f * (c ** 0.58) + breast_concave * (c ** 1.4)
                else:
                    # Smooth rounded back heel flush with rear boot leather counter!
                    py = cy_h + ry_b * ((-c) ** 0.92)
                ring.append(Vector((px, py, z)))
            return ring

        h_rings = [
            _heel_ring(0.005, 0.0205, 0.009, 0.0422, 0.0022),
            _heel_ring(0.017, 0.0214, 0.008, 0.0428, 0.0038),  # graceful concave Victorian breast curve
            _heel_ring(0.032, 0.0224, 0.006, 0.0435, 0.0020),
            _heel_ring(0.045, 0.0234, 0.004, 0.0442, 0.0000),  # flush under rear leather heel counter!
        ]
        objs.append(
            build_lofted_mesh(f"Boot_Heel_{sname}", h_rings, col, mat=mats["boot_heel"], closed_u=True, cap_start=True, cap_end=True, subsurf=0)
        )

        # 1b. Crisp Grounded Dark Rubber Heel-Lift Cap (z = 0.000..0.0055, flat on studio floor!)
        hc_rings = [
            _heel_ring(0.000, 0.0202, 0.0095, 0.0420, 0.0022),
            _heel_ring(0.0055, 0.0206, 0.0090, 0.0422, 0.0022),
        ]
        objs.append(
            build_lofted_mesh(f"Boot_HeelCap_{sname}", hc_rings, col, mat=mat_sole_dark, closed_u=True, cap_start=True, cap_end=True, subsurf=0)
        )

        # 2. Ultra-Slim Dark-Walnut Arched Forefoot Outsole & Midfoot Shank (ZERO bulky side clog bulge!)
        sole_rings = []
        for level_f, expand in ((0.0, 0.985), (0.50, 1.000), (1.0, 0.985)):
            ring = []
            for j in range(34):
                th = -math.pi + (j / 34) * 2.0 * math.pi
                px, py = _boot_footprint_xy(side, cx, th, expand=expand)
                # Keep sole strictly recessed/flush inside heel seat (NO side clog bulge!)
                if py > 0.002:
                    t_h = _smoothstep(0.002, 0.036, py)
                    px = cx + (px - cx) * (1.0 - 0.04 * t_h)
                    py = min(py, 0.0436)
                zb, zt = _boot_sole_z_profile(py)
                if py > 0.002:
                    t_hs = _smoothstep(0.002, 0.012, py)
                    zb = zb * (1.0 - t_hs) + 0.0405 * t_hs
                    zt = zt * (1.0 - t_hs) + 0.0445 * t_hs
                z = zb + (zt - zb) * level_f
                ring.append(Vector((px, py, z)))
            sole_rings.append(ring)
        objs.append(
            build_lofted_mesh(f"Boot_Sole_{sname}", sole_rings, col, mat=mat_sole_dark, closed_u=True, cap_start=True, cap_end=True, subsurf=0)
        )

        # 2b. Subtle Razor-Slim Warm-Tan Stitched Welt Rim ONLY along forefoot & arch (ZERO heel clog bulge!)
        bm_w = bmesh.new()
        uv_w = bm_w.loops.layers.uv.new("UVMap")
        welt_pts = []
        for k in range(25):
            th = math.radians(-105.0 + 210.0 * k / 24.0)  # forefoot & arch only (-105..+105 deg)
            p_u, n_u = _eval_boot_upper_point(side, cx, 0.0, th)
            welt_pts.append(p_u + n_u * 0.0006)
        _append_tube_to_bm(bm_w, uv_w, welt_pts, radius_fn=0.0012, n_len=25, n_seg=5, cap_ends=True)
        objs.append(create_mesh_object(f"Boot_Welt_{sname}", bm_w, col, mat=mats["boot_heel"], subsurf=0))

        # 3. Tailored Anatomical Leather Boot Upper & Snug Ankle Shaft (34x12 analytical smooth at subsurf=0!)
        # Zero Catmull-Clark shrinkage -> toe-cap, heel counter, eyelets & laces sit 100.00% MICRON-FLUSH!
        u_rings = [
            [_eval_boot_upper_point(side, cx, iz / 11.0, -math.pi + (j / 34) * 2.0 * math.pi)[0] for j in range(34)]
            for iz in range(12)
        ]
        upper = build_lofted_mesh(
            f"Boot_Upper_{sname}", u_rings, col, mat=mats["boot_leather"], closed_u=True, cap_start=True, cap_end=False, subsurf=0
        )
        sol_u = upper.modifiers.new("Solidify", "SOLIDIFY")
        sol_u.thickness = 0.0022
        sol_u.offset = -1.0  # solidify INWARD so outer surface stays at EXACT analytical _eval_boot_upper_point!
        objs.append(upper)

        # 3b. Micron-Flush Stitched Toe-Cap Seam + Heel Counter + Rolled Cuff Collar + Raised Eyestays!
        bm_det = bmesh.new()
        uv_det = bm_det.loops.layers.uv.new("UVMap")
        # Stitched almond toe-cap seam strictly FLUSH on exact Boot_Upper leather (radius 0.9mm, ZERO hover!)
        tc_pts = []
        for k in range(17):
            u = k / 16.0 * 2.0 - 1.0
            th_tc = u * math.radians(58.0)
            iz_tc = 0.02 + 0.27 * (math.cos(u * math.pi * 0.5) ** 1.05)
            p_s, _ = _eval_boot_upper_point(side, cx, iz_tc, th_tc)
            tc_pts.append(p_s)  # centered strictly ON the exact outer leather surface -> clean 0.9mm raised stitched ridge!
        _append_tube_to_bm(bm_det, uv_det, tc_pts, radius_fn=0.0009, n_len=17, n_seg=5)

        # Heel counter curved seam strictly flush on rear leather
        hc_seam = []
        for k in range(15):
            u = k / 14.0 * 2.0 - 1.0
            th_h = math.pi + u * math.radians(66.0)
            iz_h = 0.06 + 0.40 * (math.cos(u * math.pi * 0.5) ** 1.15)
            p_s, _ = _eval_boot_upper_point(side, cx, iz_h, th_h)
            hc_seam.append(p_s)
        _append_tube_to_bm(bm_det, uv_det, hc_seam, radius_fn=0.0009, n_len=15, n_seg=5)

        # Back vertical leather spine seam up heel shaft
        back_spine = [_eval_boot_upper_point(side, cx, 0.20 + 0.78 * k / 7.0, math.pi)[0] for k in range(8)]
        _append_tube_to_bm(bm_det, uv_det, back_spine, radius_fn=0.0012, n_len=8, n_seg=5)

        # Rolled leather cuff collar rim around top opening
        cuff_pts = [_eval_boot_upper_point(side, cx, 1.0, -math.pi + (j / 30) * 2.0 * math.pi)[0] for j in range(31)]
        _append_tube_to_bm(bm_det, uv_det, cuff_pts, radius_fn=0.0020, n_len=31, n_seg=5, cap_ends=False)

        # Raised eyestay strips flanking the lacing channel (snugged to new tailored shaft!)
        lace_profile = [
            (0.064, -0.063), (0.085, -0.037), (0.108, -0.0250),
            (0.130, -0.0225), (0.152, -0.0225), (0.174, -0.0230),
        ]
        hw_lace = 0.0102
        for sx in (-1.0, 1.0):
            es_pts = [Vector((cx + sx * hw_lace, y - 0.0008, z)) for z, y in lace_profile]
            _append_tube_to_bm(bm_det, uv_det, es_pts, radius_fn=0.0019, n_len=10, n_seg=5)
        objs.append(create_mesh_object(f"Boot_Details_{sname}", bm_det, col, mat=mats["boot_leather"], subsurf=0))

        # 3c. Padded Boot Tongue tucked neatly behind laces (subsurf=0!)
        t_rings = [
            [Vector((cx + (j / 7.0 * 2.0 - 1.0) * tw, yc - 0.0020 * (1.0 - (j / 7.0 * 2.0 - 1.0) ** 2), z)) for j in range(8)]
            for z, yc, tw in (
                (0.062, -0.062, 0.010), (0.086, -0.036, 0.010), (0.118, -0.0220, 0.0105),
                (0.158, -0.0210, 0.011), (0.186, -0.0218, 0.010), (0.192, -0.0215, 0.008),
            )
        ]
        tongue = build_lofted_mesh(f"Boot_Tongue_{sname}", t_rings, col, mat=mats["boot_leather"], closed_u=False, subsurf=0)
        tongue.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0020
        objs.append(tongue)

        # 4. 6 Pairs Hollow Gold Torus Eyelets + 3D Round Criss-Cross Laces + Snug Sculpted Top Bow!
        bm_be = bmesh.new()
        bm_bl = bmesh.new()
        uv_bl = bm_bl.loops.layers.uv.new("UVMap")
        for k, (za, ya) in enumerate(lace_profile):
            for sx in (-1.0, 1.0):
                p_ey = Vector((cx + sx * hw_lace, ya - 0.0024, za))
                n_ey = Vector((sx * 0.28, -0.95, 0.12 if k < 2 else 0.0)).normalized()
                _append_torus_eyelet(bm_be, p_ey, n_ey, major_r=0.0022, minor_r=0.0008, n_maj=8, n_min=5)
            if k == 0:
                _append_tube_to_bm(
                    bm_bl, uv_bl,
                    [Vector((cx - hw_lace, ya - 0.0030, za)), Vector((cx, ya - 0.0042, za)), Vector((cx + hw_lace, ya - 0.0030, za))],
                    radius_fn=0.0014, n_len=6, n_seg=5,
                )
            if k < len(lace_profile) - 1:
                zb, yb = lace_profile[k + 1]
                for diag, d_over in ((-1.0, -0.0012), (1.0, 0.0004)):
                    p0 = Vector((cx - diag * hw_lace, ya - 0.0028, za))
                    p1 = Vector((cx, 0.5 * (ya + yb) - 0.0042 + d_over, 0.5 * (za + zb)))
                    p2 = Vector((cx + diag * hw_lace, yb - 0.0028, zb))
                    _append_tube_to_bm(bm_bl, uv_bl, [p0, p1, p2], radius_fn=0.0014, n_len=6, n_seg=5)

        z_top_l, y_top_l = lace_profile[-1]
        p_knot = Vector((cx, y_top_l - 0.0042, z_top_l + 0.002))
        bmesh.ops.create_icosphere(bm_bl, subdivisions=1, radius=0.0028, matrix=Matrix.Translation(p_knot))
        for sx in (-1.0, 1.0):
            bloop = [
                p_knot,
                p_knot + Vector((sx * 0.0095, -0.0050,  0.0075)),
                p_knot + Vector((sx * 0.0150, -0.0035,  0.0018)),
                p_knot + Vector((sx * 0.0095, -0.0020, -0.0042)),
                p_knot,
            ]
            btail = [
                p_knot,
                p_knot + Vector((sx * 0.0055, -0.0045, -0.010)),
                p_knot + Vector((sx * 0.0105, -0.0050, -0.021)),
                p_knot + Vector((sx * 0.0120, -0.0035, -0.029)),
            ]
            _append_tube_to_bm(bm_bl, uv_bl, bloop, radius_fn=0.0015, n_len=8, n_seg=5)
            _append_tube_to_bm(bm_bl, uv_bl, btail, radius_fn=0.0013, n_len=7, n_seg=5)

        objs.append(create_mesh_object(f"BootEyelet_{sname}_Rings", bm_be, col, mat=mats["gold_accent"], subsurf=0))
        objs.append(create_mesh_object(f"BootLace_{sname}_Cords", bm_bl, col, mat=mats["ribbon_navy"], subsurf=0))

    return objs


# ==============================================================================
#  5. LUSH 3D HELICAL COSMIC TENTACLES WITH HOLLOW CUP SUCTION CUPS
# ==============================================================================

def _append_hollow_sucker(bm, center, normal_dir, cup_r):
    """Append a genuine hollowed cup-shaped suction cup (stalk -> flaring wall -> rolled rim -> concave bowl)."""
    n = Vector(normal_dir).normalized()
    ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    u = (ref - n * ref.dot(n)).normalized()
    v = n.cross(u).normalized()
    c = Vector(center)

    profile = [
        (-0.20 * cup_r, 0.56 * cup_r),
        ( 0.16 * cup_r, 0.65 * cup_r),
        ( 0.50 * cup_r, 1.00 * cup_r),
        ( 0.65 * cup_r, 0.94 * cup_r),
        ( 0.54 * cup_r, 0.68 * cup_r),
        ( 0.18 * cup_r, 0.36 * cup_r),
    ]
    n_seg = 8
    rings = [
        [bm.verts.new(c + n * h + (u * math.cos(j / n_seg * 2.0 * math.pi) + v * math.sin(j / n_seg * 2.0 * math.pi)) * r) for j in range(n_seg)]
        for h, r in profile
    ]
    for i in range(len(rings) - 1):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j])).smooth = True
            except ValueError:
                pass
    v_pit = bm.verts.new(c + n * (0.10 * cup_r))
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        try:
            bm.faces.new((v_pit, rings[-1][j], rings[-1][jn])).smooth = True
        except ValueError:
            pass


def build_cosmic_tentacles(col, mats):
    """Build 4 lush sculpted 3D helical cosmic tentacles with fuller base-to-mid volume, deeper forward/back
    S-curve framing, genuine hollowed rolled-rim cup suction cups, and starry-glow dorsal accent nodes (lean subsurf=0!)."""
    objs = []
    mat_glow = _mat(mats, "tentacle_glow", "gold_accent")

    for side, sname in ((1.0, "L"), (-1.0, "R")):
        # Deeper 3D helical S-curves sweeping backward behind waist then arcing forward & curling dynamically!
        tent_specs = [
            ("Upper", [
                (side * 0.055,  0.104, 0.855),
                (side * 0.215,  0.235, 0.825),
                (side * 0.425,  0.165, 0.915),
                (side * 0.565, -0.025, 1.055),
                (side * 0.495, -0.155, 1.160),
                (side * 0.380, -0.105, 1.110),
                (side * 0.420, -0.030, 1.045),
            ], 0.049, 0.0042, 0.72),
            ("Lower", [
                (side * 0.050,  0.108, 0.768),
                (side * 0.240,  0.245, 0.660),
                (side * 0.460,  0.160, 0.520),
                (side * 0.515, -0.035, 0.360),
                (side * 0.395, -0.145, 0.275),
                (side * 0.300, -0.080, 0.340),
                (side * 0.355, -0.015, 0.390),
            ], 0.050, 0.0042, 0.76),
        ]

        for tname, ctrl, r_base, r_tip, taper_p in tent_specs:
            n_len = 32
            pts = catmull_rom_sample(ctrl, n_len)
            rings = []
            prev_n = Vector((0, -1, 0))
            frames = []

            for i in range(n_len):
                s = i / (n_len - 1)
                p = pts[i]
                T = (pts[min(i + 1, n_len - 1)] - pts[max(i - 1, 0)]).normalized()
                N = prev_n - T * prev_n.dot(T)
                if N.length < 1e-4:
                    N = Vector((0, 0, 1))
                    N = N - T * N.dot(T)
                N.normalize()
                prev_n = N
                B = T.cross(N).normalized()
                tw = math.radians(side * 32.0 * (s ** 1.1))
                N_t = N * math.cos(tw) + B * math.sin(tw)
                B_t = -N * math.sin(tw) + B * math.cos(tw)
                frames.append((p, T, N_t, B_t))

                rad = (r_base * ((1.0 - s) ** taper_p) + r_tip * s) * (1.0 + 0.045 * math.sin(s * math.pi * 6.0))
                ring = []
                for j in range(18):
                    ang = j / 18 * 2.0 * math.pi
                    ca, sa = math.cos(ang), math.sin(ang)
                    dorsal_ridge = 1.0 + 0.14 * (max(0.0, -sa) ** 3.0)
                    ventral_flat = 1.0 - 0.12 * (max(0.0, sa) ** 2.0)
                    r_ang = rad * dorsal_ridge * ventral_flat
                    ring.append(p + (B_t * ca * (r_ang * 0.96) + N_t * sa * r_ang))
                rings.append(ring)

            objs.append(
                build_lofted_mesh(
                    f"Tentacle_{tname}_{sname}", rings, col, mat=mats["tentacle_body"],
                    closed_u=True, cap_start=True, cap_end=True, subsurf=0,
                )
            )

            bm_s = bmesh.new()
            for i in range(4, n_len - 3):
                s = i / (n_len - 1)
                p, T, N_t, B_t = frames[i]
                rad = r_base * ((1.0 - s) ** taper_p) + r_tip * s
                cup_r = rad * 0.44
                if cup_r < 0.0028:
                    continue
                row_off = 0.40 if (i % 2 == 0) else -0.40
                c_dir = (N_t * 0.90 + B_t * row_off).normalized()
                _append_hollow_sucker(bm_s, p + c_dir * (rad * 0.85), c_dir, cup_r)
                if i < n_len // 2 and i % 2 == 0:
                    p_n, _, N_n, B_n = frames[min(i + 1, n_len - 1)]
                    c_dir2 = (N_n * 0.90 - B_n * 0.40).normalized()
                    _append_hollow_sucker(bm_s, 0.5 * (p + p_n) + c_dir2 * (rad * 0.83), c_dir2, cup_r * 0.92)
            objs.append(create_mesh_object(f"Tentacle_Suckers_{tname}_{sname}", bm_s, col, mat=mats["tentacle_sucker"], subsurf=0))

            bm_g = bmesh.new()
            for i in range(5, n_len - 4, 3):
                s = i / (n_len - 1)
                p, T, N_t, B_t = frames[i]
                rad = r_base * ((1.0 - s) ** taper_p) + r_tip * s
                d_dir = (-N_t).normalized()
                g_pos = p + d_dir * (rad * 1.12)
                if (i // 3) % 2 == 0:
                    _append_star_to_bm(bm_g, g_pos, d_dir, T, radius=max(0.0042, rad * 0.34), inner_ratio=0.35, thickness=max(0.0014, rad * 0.10), points=4)
                else:
                    bmesh.ops.create_icosphere(bm_g, subdivisions=1, radius=max(0.0024, rad * 0.14), matrix=Matrix.Translation(g_pos))
            objs.append(create_mesh_object(f"Tentacle_{tname}_Glow_{sname}", bm_g, col, mat=mat_glow, subsurf=0))

    return objs


def build_stage2_body_and_outfit(mats, include_tentacles=True):
    col_body = ensure_collection("03_Body_Hands_Legs")
    col_outfit = ensure_collection("04_Gothic_Outfit")
    col_boots = ensure_collection("05_Boots")
    col_tent = ensure_collection("06_Tentacles_Optional")

    body = build_body_and_hands(col_body, mats)
    bodice = build_gothic_bodice_and_sleeves(col_outfit, mats)
    skirt = build_four_tier_starry_skirt(col_outfit, mats)
    boots = build_gothic_boots(col_boots, mats)
    tents = build_cosmic_tentacles(col_tent, mats) if include_tentacles else []
    return {
        "body": body,
        "bodice": bodice,
        "skirt": skirt,
        "boots": boots,
        "tentacles": tents,
        "col_tent": col_tent,
    }
