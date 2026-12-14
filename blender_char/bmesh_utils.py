"""Reusable high-precision bmesh modeling helpers for anime character creation in Blender."""
import math
import bpy
import bmesh
from mathutils import Vector, Matrix


def ensure_collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def link_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_smooth_shading(obj):
    mesh = obj.data
    if hasattr(mesh, "polygons"):
        vals = [True] * len(mesh.polygons)
        mesh.polygons.foreach_set("use_smooth", vals)
    mesh.update()


def add_subsurf(obj, levels=1, render_levels=2):
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = render_levels
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    return mod


def create_mesh_object(name, bm, col, mat=None, subsurf=0, render_subsurf=None, recalc_normals=True):
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    link_to_collection(obj, col)
    set_smooth_shading(obj)
    if mat is not None:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat
    if subsurf > 0 or (render_subsurf is not None and render_subsurf > 0):
        rl = render_subsurf if render_subsurf is not None else subsurf
        add_subsurf(obj, levels=subsurf, render_levels=rl)
    return obj


def _centripetal_catmull_point(p0, p1, p2, p3, u, alpha=0.5):
    """Evaluate a single point on centripetal Catmull-Rom segment [p1, p2] for u in [0, 1]."""
    d01 = max(1e-5, (p1 - p0).length ** alpha)
    d12 = max(1e-5, (p2 - p1).length ** alpha)
    d23 = max(1e-5, (p3 - p2).length ** alpha)
    t0 = 0.0
    t1 = t0 + d01
    t2 = t1 + d12
    t3 = t2 + d23
    t = t1 + u * (t2 - t1)

    A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3

    B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
    B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3

    return (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2


def catmull_rom_sample(ctrl_pts, n_samples):
    """Smooth centripetal Catmull-Rom interpolation through 3D control points (zero overshoot/cusps)."""
    pts = [Vector(p) for p in ctrl_pts]
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        return [pts[0].lerp(pts[1], i / max(1, n_samples - 1)) for i in range(n_samples)]
    # Pad endpoints smoothly by reflecting local curvature gently
    p_start = pts[0] + (pts[0] - pts[1])
    p_end = pts[-1] + (pts[-1] - pts[-2])
    ext = [p_start] + pts + [p_end]
    n_seg = len(pts) - 1
    out = []
    for i in range(n_samples):
        u_glob = i / max(1, n_samples - 1) * n_seg
        seg = min(int(u_glob), n_seg - 1)
        u = u_glob - seg
        pos = _centripetal_catmull_point(ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3], u, alpha=0.5)
        out.append(pos)
    return out


def build_lofted_mesh(
    name,
    rings,
    col,
    mat=None,
    closed_u=True,
    cap_start=False,
    cap_end=False,
    subsurf=1,
    render_subsurf=None,
    uv_u_scale=1.0,
    uv_v_scale=1.0,
    flip_v=False,
    uv_fn=None,
):
    """Build a clean quad-topology lofted mesh from a list of vertex rings (each ring same length).
    Optional uv_fn(i_ring, j_seg, pos_vec, is_wrap_end) -> (u, v) overrides default cylindrical UVs.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_rings = len(rings)
    n_seg = len(rings[0])

    bm_rings = []
    pos_rings = []
    for ring in rings:
        p_ring = [Vector(p) for p in ring]
        pos_rings.append(p_ring)
        bm_rings.append([bm.verts.new(p) for p in p_ring])

    def get_uv(i, j, wrap_end=False):
        if uv_fn is not None:
            return uv_fn(i, j, pos_rings[i][j % n_seg], wrap_end)
        v = i / max(1, n_rings - 1) * uv_v_scale
        if flip_v:
            v = uv_v_scale - v
        denom = max(1, n_seg if closed_u else n_seg - 1)
        u = (n_seg if wrap_end else j) / denom * uv_u_scale
        return (u, v)

    for i in range(n_rings - 1):
        r0 = bm_rings[i]
        r1 = bm_rings[i + 1]
        limit = n_seg if closed_u else n_seg - 1
        for j in range(limit):
            jn = (j + 1) % n_seg
            wrap_end = closed_u and (j == n_seg - 1)
            uv00 = get_uv(i, j, False)
            uv10 = get_uv(i, jn, wrap_end)
            uv11 = get_uv(i + 1, jn, wrap_end)
            uv01 = get_uv(i + 1, j, False)
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                f.loops[0][uv_layer].uv = uv00
                f.loops[1][uv_layer].uv = uv10
                f.loops[2][uv_layer].uv = uv11
                f.loops[3][uv_layer].uv = uv01
            except ValueError:
                pass

    if cap_start and closed_u:
        center = sum(pos_rings[0], Vector((0, 0, 0))) / n_seg
        vc = bm.verts.new(center)
        r0 = bm_rings[0]
        v_cap = uv_v_scale if flip_v else 0.0
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            wrap_end = j == n_seg - 1
            uv0 = get_uv(0, j, False)
            uv1 = get_uv(0, jn, wrap_end)
            uvc = (0.5 * (uv0[0] + uv1[0]), v_cap if uv_fn is None else uv0[1])
            try:
                f = bm.faces.new((vc, r0[jn], r0[j]))
                f.smooth = True
                f.loops[0][uv_layer].uv = uvc
                f.loops[1][uv_layer].uv = uv1
                f.loops[2][uv_layer].uv = uv0
            except ValueError:
                pass

    if cap_end and closed_u:
        center = sum(pos_rings[-1], Vector((0, 0, 0))) / n_seg
        vc = bm.verts.new(center)
        r1 = bm_rings[-1]
        v_cap = 0.0 if flip_v else uv_v_scale
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            wrap_end = j == n_seg - 1
            uv0 = get_uv(n_rings - 1, j, False)
            uv1 = get_uv(n_rings - 1, jn, wrap_end)
            uvc = (0.5 * (uv0[0] + uv1[0]), v_cap if uv_fn is None else uv0[1])
            try:
                f = bm.faces.new((vc, r1[j], r1[jn]))
                f.smooth = True
                f.loops[0][uv_layer].uv = uvc
                f.loops[1][uv_layer].uv = uv0
                f.loops[2][uv_layer].uv = uv1
            except ValueError:
                pass

    return create_mesh_object(name, bm, col, mat=mat, subsurf=subsurf, render_subsurf=render_subsurf)


def build_hair_strand(
    name,
    ctrl_pts,
    col,
    mat=None,
    width=0.022,
    thickness=0.011,
    n_len=16,
    root_scale=0.65,
    mid_scale=1.12,
    mid_pos=0.35,
    tip_scale=0.05,
    ridge=0.55,
    outward_ref=None,
    twist_deg=0.0,
    subsurf=1,
    taper_power=1.42,
    tip_ext_ratio=0.08,
    back_cup=0.22,
):
    """Build a sculpted silky anime hair lock with 8-point crescent-ribbon cross-section,
    organic tapered curved tip (never stiff icicle spikes!), and clean root-to-tip UVs
    (u=0.5 front center ridge, UV seam hidden on back underside; v=0.0 root -> 1.0 tip)."""
    pts = catmull_rom_sample(ctrl_pts, n_len)
    if outward_ref is None:
        outward_ref = Vector((0.0, 0.0, 1.46))
    else:
        outward_ref = Vector(outward_ref)

    tangents = []
    for i in range(n_len):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n_len - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        if t.length < 1e-6:
            t = Vector((0, 0, -1))
        tangents.append(t.normalized())

    # 8-point sculpted anime crescent-ribbon profile ordered so:
    # j=0 is hidden back center (u=0.0/1.0 seam), j=4 is front center silky ridge (u=0.50)!
    sh_y = 0.42 + 0.30 * max(0.0, min(1.0, ridge))
    profile = [
        (0.00, -0.44 + back_cup * 0.25),   # 0: back center (u=0.0 / 1.0 seam)
        (-0.64, -0.32),                    # 1: back-left bevel
        (-1.00, -0.06),                    # 2: crisp sleek left ribbon edge (u=0.25)
        (-0.56,  sh_y),                    # 3: front-left silky shoulder
        (0.00,   1.00),                    # 4: front center highlight ridge (u=0.50)
        (0.56,   sh_y),                    # 5: front-right silky shoulder
        (1.00,  -0.06),                    # 6: crisp sleek right ribbon edge (u=0.75)
        (0.64,  -0.32),                    # 7: back-right bevel
    ]
    u_coords = [0.00, 0.14, 0.25, 0.38, 0.50, 0.62, 0.75, 0.86]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    prev_n = None

    for i in range(n_len):
        s = i / max(1, n_len - 1)
        p = pts[i]
        T = tangents[i]

        radial = Vector((p.x - outward_ref.x, p.y - outward_ref.y, (p.z - outward_ref.z) * 0.35))
        if radial.length < 1e-4:
            radial = Vector((0.0, -1.0, 0.0))
        radial.normalize()
        N = radial - T * radial.dot(T)
        if N.length < 1e-4:
            N = prev_n if prev_n is not None else Vector((0.0, -1.0, 0.0))
            N = N - T * N.dot(T)
        if N.length < 1e-5:
            N = Vector((0.0, -1.0, 0.0))
        N.normalize()
        if prev_n is not None and N.dot(prev_n) < 0:
            N = -N
        if prev_n is not None:
            N = N * 0.62 + prev_n * 0.38
            N = (N - T * N.dot(T))
            if N.length > 1e-5:
                N.normalize()
        prev_n = N
        B = T.cross(N)
        if B.length < 1e-5:
            B = Vector((1.0, 0.0, 0.0))
        B.normalize()

        # Gentle progressive twist along length (smooth S-ramp so root blends seamlessly)
        if abs(twist_deg) > 1e-3:
            ang = math.radians(twist_deg * (s * s * (3.0 - 2.0 * s)))
            ca, sa = math.cos(ang), math.sin(ang)
            N, B = N * ca + B * sa, -N * sa + B * ca

        # Smooth silky width & thickness envelope (plump root/mid -> graceful organic feather taper!)
        if s < mid_pos:
            u_m = s / max(1e-5, mid_pos)
            ease = 0.5 * (math.sin(u_m * math.pi * 0.5) + (0.5 - 0.5 * math.cos(u_m * math.pi)))
            env = root_scale + (mid_scale - root_scale) * ease
        else:
            u_t = (s - mid_pos) / max(1e-5, 1.0 - mid_pos)
            # Soft feather taper: avoids blunt sausage drop-off at bottom!
            taper = (1.0 - u_t ** taper_power) * (1.0 - 0.12 * (u_t ** 3.0))
            env = tip_scale + (mid_scale - tip_scale) * max(0.0, taper)

        # Slightly flatten thickness faster toward tip so ends look silky & delicate, never carrot-thick!
        env_thick = env * (1.0 - 0.32 * (s ** 1.8))
        w_i = width * 0.5 * env
        t_i = thickness * 0.5 * env_thick

        ring_v = []
        for px, pn in profile:
            pos = p + B * (px * w_i) + N * (pn * t_i)
            ring_v.append(bm.verts.new(pos))
        rings.append(ring_v)

    n_p = len(profile)
    for i in range(n_len - 1):
        r0, r1 = rings[i], rings[i + 1]
        v0 = i / max(1, n_len - 1)
        v1 = (i + 1) / max(1, n_len - 1)
        for j in range(n_p):
            jn = (j + 1) % n_p
            u0 = u_coords[j]
            u1 = 1.0 if j == n_p - 1 else u_coords[jn]
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass

    # Clean UV-mapped root cap (v=0.0)
    root_c = bm.verts.new(pts[0])
    for j in range(n_p):
        jn = (j + 1) % n_p
        u0 = u_coords[j]
        u1 = 1.0 if j == n_p - 1 else u_coords[jn]
        try:
            f = bm.faces.new((root_c, rings[0][jn], rings[0][j]))
            f.smooth = True
            f.loops[0][uv_layer].uv = (0.5, 0.0)
            f.loops[1][uv_layer].uv = (u1, 0.0)
            f.loops[2][uv_layer].uv = (u0, 0.0)
        except ValueError:
            pass

    # Graceful curved short tip cap (v=1.0) — NO stiff protruded icicle spike!
    tip_pt = pts[-1] + tangents[-1] * (width * tip_ext_ratio)
    tip_v = bm.verts.new(tip_pt)
    for j in range(n_p):
        jn = (j + 1) % n_p
        u0 = u_coords[j]
        u1 = 1.0 if j == n_p - 1 else u_coords[jn]
        try:
            f = bm.faces.new((tip_v, rings[-1][j], rings[-1][jn]))
            f.smooth = True
            f.loops[0][uv_layer].uv = (0.5, 1.0)
            f.loops[1][uv_layer].uv = (u0, 0.99)
            f.loops[2][uv_layer].uv = (u1, 0.99)
        except ValueError:
            pass

    return create_mesh_object(name, bm, col, mat=mat, subsurf=subsurf, render_subsurf=subsurf)


def build_star_charm(name, center, col, mat, radius=0.014, inner_ratio=0.36, thickness=0.004, points=4, rot_euler=(0, 0, 0)):
    """Crisp beveled 3D faceted metallic anime star ornament with clean UVs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Raised beveled jewel facets: center apex -> inner bevel ring -> outer beveled edge band -> back
    vf = bm.verts.new(Vector((0.0, -thickness, 0.0)))
    vb = bm.verts.new(Vector((0.0,  thickness, 0.0)))

    n_tot = points * 2
    rim_f = []
    rim_b = []
    mid_f = []
    mid_b = []
    edge_t = thickness * 0.28
    mid_t = thickness * 0.68

    for i in range(n_tot):
        ang = math.pi * 0.5 + i * 2.0 * math.pi / n_tot
        r = radius if i % 2 == 0 else radius * inner_ratio
        ca, sa = math.cos(ang), math.sin(ang)
        rim_f.append(bm.verts.new(Vector((ca * r, -edge_t, sa * r))))
        rim_b.append(bm.verts.new(Vector((ca * r,  edge_t, sa * r))))
        r_m = r * 0.56
        mid_f.append(bm.verts.new(Vector((ca * r_m, -mid_t, sa * r_m))))
        mid_b.append(bm.verts.new(Vector((ca * r_m,  mid_t, sa * r_m))))

    def set_planar_uv(face):
        for loop in face.loops:
            co = loop.vert.co
            u = 0.5 + co.x / max(1e-5, 2.0 * radius)
            v = 0.5 + co.z / max(1e-5, 2.0 * radius)
            loop[uv_layer].uv = (u, v)

    for i in range(n_tot):
        inext = (i + 1) % n_tot
        for verts in (
            (vf, mid_f[i], mid_f[inext]),
            (mid_f[i], rim_f[i], rim_f[inext], mid_f[inext]),
            (rim_f[i], rim_b[i], rim_b[inext], rim_f[inext]),
            (mid_b[inext], rim_b[inext], rim_b[i], mid_b[i]),
            (vb, mid_b[inext], mid_b[i]),
        ):
            try:
                f = bm.faces.new(verts)
                f.smooth = False
                set_planar_uv(f)
            except ValueError:
                pass

    obj = create_mesh_object(name, bm, col, mat=mat, subsurf=0)
    for p in obj.data.polygons:
        p.use_smooth = False
    obj.location = Vector(center)
    obj.rotation_euler = rot_euler
    return obj


def build_ribbon_bow(
    name,
    center,
    col,
    mat,
    scale=1.0,
    rot_euler=(0, 0, 0),
    include_tails=False,
    tail_len=0.044,
    double_layer=True,
):
    """Sculpted plush 3D pinched-fabric satin bow (closed folded fabric loops with midline gather crease,
    wrapped center knot band, optional short notched tails, and clean ribbon UVs: u across ribbon width [0,1]
    so striped edge piping maps crisply along every loop, knot & tail!)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def add_folded_loop(side, width_s, height_s, depth_s, z_tilt=0.0, y_shift=0.0):
        """Build a TRUE closed 3D pinched ribbon loop (front wall -> outer fold -> back wall -> inner pinch)."""
        n_u = 20  # full perimeter around loop (0..0.5 front, 0.5..1.0 back)
        n_v = 9   # across ribbon height (u_tex = 0..1 across width!)
        rings = []
        for iu in range(n_u):
            t = iu / n_u  # periodic around closed loop
            phi = t * 2.0 * math.pi  # 0 at knot front -> pi at outer apex -> 2pi back to knot
            # Smooth teardrop/satin loop profile in X-Y plane
            s_out = 0.5 * (1.0 - math.cos(phi))  # 0 at knot, 1 at outer loop peak
            # Front/back thickness separation around loop (pinched near knot, plump satin puff near outer bend!)
            y_puff = math.sin(phi) * depth_s * (0.28 + 0.72 * (s_out ** 0.55))
            lx = side * scale * (0.0045 + width_s * (s_out ** 0.76))
            ly = scale * (y_shift - 0.008 * s_out - y_puff)
            # Ribbon flares wider from pinched knot out to full loop width
            half_h = scale * height_s * (0.34 + 0.66 * (s_out ** 0.52))
            z_center = scale * z_tilt * s_out

            ring = []
            for iv in range(n_v):
                u_rib = iv / (n_v - 1)        # 0..1 across ribbon width (UV u!)
                sv = u_rib * 2.0 - 1.0        # -1..+1
                # Subtle fabric pinch pleat indentation along center midline near the knot!
                pleat_pinch = 1.0 - 0.55 * (1.0 - s_out) * math.exp(-((sv / 0.36) ** 2))
                lz = z_center + sv * half_h
                # Gentle curved satin puff across ribbon height + subtle center crease valley
                crease = -scale * 0.0028 * math.exp(-((sv / 0.24) ** 2)) * (0.4 + 0.6 * (1.0 - s_out))
                puff_v = scale * 0.0030 * (1.0 - sv * sv) * s_out * (1.0 if math.sin(phi) >= 0 else -1.0)
                ly_v = ly - puff_v - crease * (1.0 if math.sin(phi) >= 0 else -0.5)
                lx_v = lx * (0.94 + 0.06 * pleat_pinch)
                ring.append(bm.verts.new(Vector((lx_v, ly_v, lz))))
            rings.append(ring)

        for iu in range(n_u):
            iu_n = (iu + 1) % n_u
            v0 = iu / n_u
            v1 = (iu + 1) / n_u
            for iv in range(n_v - 1):
                u0 = iv / (n_v - 1)
                u1 = (iv + 1) / (n_v - 1)
                try:
                    f = bm.faces.new((rings[iu][iv], rings[iu_n][iv], rings[iu_n][iv + 1], rings[iu][iv + 1]))
                    f.smooth = True
                    # u = across ribbon width (stripes at u≈0.12 & 0.88!), v = along loop perimeter!
                    f.loops[0][uv_layer].uv = (u0, v0)
                    f.loops[1][uv_layer].uv = (u0, v1)
                    f.loops[2][uv_layer].uv = (u1, v1)
                    f.loops[3][uv_layer].uv = (u1, v0)
                except ValueError:
                    pass

    # Primary crisp gothic satin loops (slightly angled gracefully downward like ref_head_profile_r!)
    for side in (-1.0, 1.0):
        add_folded_loop(side, width_s=0.044, height_s=0.020, depth_s=0.0115, z_tilt=0.004, y_shift=0.0)
        if double_layer:
            # Subtle inner/lower secondary ruffle loop peeking gracefully below main loop
            add_folded_loop(side, width_s=0.036, height_s=0.014, depth_s=0.0085, z_tilt=-0.012, y_shift=0.003)

    # Wrapped rectangular center satin knot band (with gentle vertical gather creases & clean UVs!)
    n_ku = 16
    n_kv = 7
    knot_rings = []
    for iu in range(n_ku):
        phi = iu / n_ku * 2.0 * math.pi
        # Vertical wrap around Y-Z cross-section of center knot
        ky = scale * 0.0115 * math.cos(phi) - scale * 0.002
        kz = scale * 0.0135 * math.sin(phi)
        # Slight pillow rounding
        ring = []
        for iv in range(n_kv):
            u_k = iv / (n_kv - 1)
            sx = u_k * 2.0 - 1.0
            kx = scale * 0.0095 * sx
            pinch = 1.0 - 0.14 * (sx * sx) - 0.06 * math.cos(sx * math.pi * 2.0)
            ring.append(bm.verts.new(Vector((kx, ky * pinch, kz * pinch))))
        knot_rings.append(ring)
    for iu in range(n_ku):
        iu_n = (iu + 1) % n_ku
        v0 = iu / n_ku
        v1 = (iu + 1) / n_ku
        for iv in range(n_kv - 1):
            u0 = iv / (n_kv - 1)
            u1 = (iv + 1) / (n_kv - 1)
            try:
                f = bm.faces.new((knot_rings[iu][iv], knot_rings[iu_n][iv], knot_rings[iu_n][iv + 1], knot_rings[iu][iv + 1]))
                f.smooth = True
                # Keep knot center clean dark satin (u in [0.28, 0.72]) so double stripes don't clutter tiny knot!
                f.loops[0][uv_layer].uv = (0.28 + 0.44 * u0, v0)
                f.loops[1][uv_layer].uv = (0.28 + 0.44 * u0, v1)
                f.loops[2][uv_layer].uv = (0.28 + 0.44 * u1, v1)
                f.loops[3][uv_layer].uv = (0.28 + 0.44 * u1, v0)
            except ValueError:
                pass

    # Optional crisp short angled notched bow tails directly under knot (matches ref_head_profile_r!)
    if include_tails:
        for side in (-1.0, 1.0):
            n_tl = 9
            n_tw = 7
            tail_f, tail_b = [], []
            thick = scale * 0.0026
            for il in range(n_tl):
                s = il / (n_tl - 1)
                # Sweep gently outward & downward in X-Z plane with slight forward flutter
                cx = side * scale * (0.008 + 0.025 * (s ** 0.92))
                cz = -scale * (0.006 + tail_len * s)
                cy = scale * (0.004 - 0.007 * math.sin(s * math.pi * 0.85))
                hw = scale * (0.0065 + 0.0075 * (s ** 0.7))
                # Direction perpendicular to tail axis in X-Z
                ang_t = side * math.radians(24.0)
                tx_dir = math.cos(ang_t)
                tz_dir = math.sin(ang_t)
                rf, rb = [], []
                for iw in range(n_tw):
                    u_w = iw / (n_tw - 1)
                    sw = u_w * 2.0 - 1.0
                    # Gentle swallowtail V-notch at the very bottom (s == 1.0)
                    notch_z = scale * 0.0075 * (1.0 - abs(sw)) * (s ** 4.0)
                    px = cx + tx_dir * (sw * hw)
                    pz = cz + tz_dir * (sw * hw) + notch_z
                    py_dome = cy - scale * 0.0018 * (1.0 - sw * sw) * s
                    rf.append(bm.verts.new(Vector((px, py_dome - thick * 0.5, pz))))
                    rb.append(bm.verts.new(Vector((px, py_dome + thick * 0.5, pz))))
                tail_f.append(rf)
                tail_b.append(rb)

            for il in range(n_tl - 1):
                v0 = il / (n_tl - 1)
                v1 = (il + 1) / (n_tl - 1)
                for iw in range(n_tw - 1):
                    u0 = iw / (n_tw - 1)
                    u1 = (iw + 1) / (n_tw - 1)
                    # Front face
                    try:
                        ff = bm.faces.new((tail_f[il][iw], tail_f[il][iw + 1], tail_f[il + 1][iw + 1], tail_f[il + 1][iw]))
                        ff.smooth = True
                        ff.loops[0][uv_layer].uv = (u0, v0)
                        ff.loops[1][uv_layer].uv = (u1, v0)
                        ff.loops[2][uv_layer].uv = (u1, v1)
                        ff.loops[3][uv_layer].uv = (u0, v1)
                    except ValueError:
                        pass
                    # Back face
                    try:
                        fb = bm.faces.new((tail_b[il][iw + 1], tail_b[il][iw], tail_b[il + 1][iw], tail_b[il + 1][iw + 1]))
                        fb.smooth = True
                        fb.loops[0][uv_layer].uv = (u1, v0)
                        fb.loops[1][uv_layer].uv = (u0, v0)
                        fb.loops[2][uv_layer].uv = (u0, v1)
                        fb.loops[3][uv_layer].uv = (u1, v1)
                    except ValueError:
                        pass
                # Stitch left & right thin cloth edges
                for edge_iw, u_e in ((0, 0.0), (n_tw - 1, 1.0)):
                    try:
                        fe = bm.faces.new((tail_f[il][edge_iw], tail_b[il][edge_iw], tail_b[il + 1][edge_iw], tail_f[il + 1][edge_iw]))
                        fe.smooth = True
                        for lp in fe.loops:
                            lp[uv_layer].uv = (u_e, 0.5 * (v0 + v1))
                    except ValueError:
                        pass
            # Stitch bottom notched edge
            for iw in range(n_tw - 1):
                u0 = iw / (n_tw - 1)
                u1 = (iw + 1) / (n_tw - 1)
                try:
                    fe = bm.faces.new((tail_f[-1][iw], tail_f[-1][iw + 1], tail_b[-1][iw + 1], tail_b[-1][iw]))
                    fe.smooth = True
                    fe.loops[0][uv_layer].uv = (u0, 1.0)
                    fe.loops[1][uv_layer].uv = (u1, 1.0)
                    fe.loops[2][uv_layer].uv = (u1, 1.0)
                    fe.loops[3][uv_layer].uv = (u0, 1.0)
                except ValueError:
                    pass

    obj = create_mesh_object(name, bm, col, mat=mat, subsurf=0, render_subsurf=0)
    obj.location = Vector(center)
    obj.rotation_euler = rot_euler
    return obj


def build_ribbon_streamer(
    name,
    ctrl_pts,
    col,
    mat,
    width_start=0.012,
    width_end=0.017,
    thickness=0.0025,
    n_len=16,
    outward_ref=None,
    twist_deg=0.0,
):
    """Flowing creased satin ribbon tail with clean width-mapped UVs (u in [0,1] across ribbon width
    on BOTH front and back so double-stripe piping runs crisply from knot to gold star tip!)."""
    pts = catmull_rom_sample(ctrl_pts, n_len)
    if outward_ref is None:
        outward_ref = Vector((0, 0, 1.45))
    else:
        outward_ref = Vector(outward_ref)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_w = 5  # 5 verts across ribbon width on front & back for silky curved dome + crease!
    front_rings = []
    back_rings = []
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
        N.normalize()
        if prev_n is not None and N.dot(prev_n) < 0:
            N = -N
        if prev_n is not None:
            N = (N * 0.65 + prev_n * 0.35)
            N = (N - T * N.dot(T)).normalized()
        prev_n = N
        B = T.cross(N).normalized()

        if abs(twist_deg) > 1e-3:
            ang = math.radians(twist_deg * s)
            ca, sa = math.cos(ang), math.sin(ang)
            N, B = N * ca + B * sa, -N * sa + B * ca

        w = (width_start * (1.0 - s) + width_end * s) * 0.5
        t_h = thickness * 0.5
        rf, rb = [], []
        for iw in range(n_w):
            u_w = iw / (n_w - 1)
            sw = u_w * 2.0 - 1.0
            # Soft satin bow across width + tiny crisp center cloth fold
            dome = t_h * (0.45 * (1.0 - sw * sw) - 0.15 * math.exp(-((sw / 0.28) ** 2)))
            # Taper neatly into a crisp swallowtail/V-tip right at the end
            tip_t = (s ** 6.0)
            tip_offset = T * (width_end * 0.28 * (1.0 - abs(sw)) * tip_t)
            base_p = p + B * (sw * w) + tip_offset
            rf.append(bm.verts.new(base_p + N * (t_h + dome)))
            rb.append(bm.verts.new(base_p - N * (t_h - dome * 0.5)))
        front_rings.append(rf)
        back_rings.append(rb)

    for i in range(n_len - 1):
        v0 = i / max(1, n_len - 1)
        v1 = (i + 1) / max(1, n_len - 1)
        for iw in range(n_w - 1):
            u0 = iw / (n_w - 1)
            u1 = (iw + 1) / (n_w - 1)
            try:
                ff = bm.faces.new((front_rings[i][iw], front_rings[i][iw + 1], front_rings[i + 1][iw + 1], front_rings[i + 1][iw]))
                ff.smooth = True
                ff.loops[0][uv_layer].uv = (u0, v0)
                ff.loops[1][uv_layer].uv = (u1, v0)
                ff.loops[2][uv_layer].uv = (u1, v1)
                ff.loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass
            try:
                fb = bm.faces.new((back_rings[i][iw + 1], back_rings[i][iw], back_rings[i + 1][iw], back_rings[i + 1][iw + 1]))
                fb.smooth = True
                fb.loops[0][uv_layer].uv = (u1, v0)
                fb.loops[1][uv_layer].uv = (u0, v0)
                fb.loops[2][uv_layer].uv = (u0, v1)
                fb.loops[3][uv_layer].uv = (u1, v1)
            except ValueError:
                pass
        # Side thickness walls
        for edge_iw, u_e in ((0, 0.0), (n_w - 1, 1.0)):
            try:
                fe = bm.faces.new((front_rings[i][edge_iw], back_rings[i][edge_iw], back_rings[i + 1][edge_iw], front_rings[i + 1][edge_iw]))
                fe.smooth = True
                for lp in fe.loops:
                    lp[uv_layer].uv = (u_e, 0.5 * (v0 + v1))
            except ValueError:
                pass

    # Clean sealed bottom tip & top root
    for iw in range(n_w - 1):
        u0 = iw / (n_w - 1)
        u1 = (iw + 1) / (n_w - 1)
        try:
            ft = bm.faces.new((front_rings[-1][iw], front_rings[-1][iw + 1], back_rings[-1][iw + 1], back_rings[-1][iw]))
            ft.smooth = True
            for k_l, u_v in enumerate((u0, u1, u1, u0)):
                ft.loops[k_l][uv_layer].uv = (u_v, 1.0)
        except ValueError:
            pass
        try:
            fr = bm.faces.new((back_rings[0][iw], back_rings[0][iw + 1], front_rings[0][iw + 1], front_rings[0][iw]))
            fr.smooth = True
            for k_l, u_v in enumerate((u0, u1, u1, u0)):
                fr.loops[k_l][uv_layer].uv = (u_v, 0.0)
        except ValueError:
            pass

    return create_mesh_object(name, bm, col, mat=mat, subsurf=0)
