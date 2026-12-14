#!/usr/bin/env python3
"""Generate museum-grade painterly 2K/1K anime textures for Starry Gothic Lavender.

All UV contracts synchronized with head-artist (#9), outfit-artist (#11), and studio-dev (#10/#12):
- eye_amber.png (2048x2048 RGBA): u=0 viewer-left -> u=1 viewer-right, v=0 bottom -> v=1 top.
- hair_strand_tex.png (1024x1024 RGB): u in [0,1] across strand (u=0.5 front ridge), v=0 root (PIL bottom) -> v=1 tip (PIL top).
- skin_shade_tex.png (1024x1024 RGB): seam at back (u=0/1), u=0.5 center face, v=(z-1.320)/0.260 (v=0 chin / PIL bottom -> v=1 crown / PIL top).
- skirt_galaxy.png (2048x1024 RGB): seam at back (u=0/1), u=0.5 front center, v=1 waist (PIL top) -> v=0 filigree hem (PIL bottom).
- corset_bodice.png (2048x1024 RGB): seam at back (u=0/1), u=0.5 front center, princess seams u=0.36/0.64, v=1 bust top (PIL top) -> v=0 waist hem (PIL bottom).
- tights_diamond.png (1024x1024 RGB): seam at back calf (u=0/1), u=0.5 front shin/thigh highlight, seamless periodic in u and v.
- lace_trim.png (1024x512 RGBA): pale pearl-lavender eyelet scallop lace; u seamless 4 repeats, v=1 attached top (PIL top) -> v=0 scalloped picot hem (PIL bottom).
- lace_dark_trim.png (1024x512 RGBA): dark gothic sheer indigo-plum + antique-gold eyelet scallop lace; same UV convention.
- ribbon_stripe.png (1024x512 RGB): lavender-and-gold striped satin ribbon; u in [0,1] across width (gold stripes near 0.12/0.88), v along length.
- ribbon_navy_stripe.png (1024x512 RGB): midnight-indigo satin ribbon with pale-lavender + antique-gold edge piping; same UV convention.
- tentacle_cosmic.png (1024x1024 RGB): cosmic orchid-to-indigo nebula gradient with glowing stardust freckles for tentacles.
"""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

TEX_DIR = Path("/Users/niuxinxin/code/live2d/blender_char/textures")
TEX_DIR.mkdir(parents=True, exist_ok=True)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _draw_four_point_star(draw, cx, cy, r_out, r_in, fill, rot=0.0):
    pts = []
    for i in range(8):
        ang = rot + i * math.pi / 4.0
        rad = r_out if i % 2 == 0 else r_in
        pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
    draw.polygon(pts, fill=fill)


def _draw_star_glow_numpy(arr, cx, cy, r_out, r_in, color_rgb, glow_radius=12.0, glow_strength=0.45):
    """Additive crisp 4-point star + soft radial glow halo onto float32 RGB image (H, W, 3)."""
    H, W, _ = arr.shape
    pad = int(max(r_out * 1.5, glow_radius * 3.5)) + 2
    x0 = max(0, int(cx) - pad)
    x1 = min(W, int(cx) + pad + 1)
    y0 = max(0, int(cy) - pad)
    y1 = min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-6

    # Soft radial bloom
    glow = np.exp(-0.5 * (dist / max(1.0, glow_radius)) ** 2) * glow_strength

    # Sharp 4-point star distance field (hyperbolic diamond spikes)
    adx = np.abs(dx)
    ady = np.abs(dy)
    # Two crossed tapered spikes (clamp base >= 0 to prevent NaN on fractional power!)
    tx = np.clip(1.0 - adx / max(1.0, r_out), 0.0, 1.0)
    ty = np.clip(1.0 - ady / max(1.0, r_out), 0.0, 1.0)
    spike_h = tx * np.clip(1.0 - ady / np.maximum(0.8, r_in * (tx ** 1.35) + 0.6), 0.0, 1.0)
    spike_v = ty * np.clip(1.0 - adx / np.maximum(0.8, r_in * (ty ** 1.35) + 0.6), 0.0, 1.0)
    core = np.clip(1.0 - dist / max(1.0, r_in * 1.15), 0.0, 1.0)
    star = np.clip(np.maximum(np.maximum(spike_h, spike_v), core) * 1.25, 0.0, 1.0)

    col = np.array(color_rgb, dtype=np.float32)
    white = np.array([1.0, 0.99, 0.95], dtype=np.float32)
    for k in range(3):
        patch = arr[y0:y1, x0:x1, k]
        patch = patch + glow * col[k]
        patch = patch * (1.0 - star * 0.85) + (col[k] * 0.55 + white[k] * 0.45) * (star * 0.95) + star * 0.15 * white[k]
        arr[y0:y1, x0:x1, k] = np.clip(patch, 0.0, 1.0)


def _periodic_fbm(u, v, seed=11, freqs_u=(2, 3, 5, 8, 13), freqs_v=(2, 3, 5, 7, 11)):
    """Smooth periodic 2D FBM in u in [0,1], v in [0,1] (100% seamless wrap in u!)."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(u, dtype=np.float32)
    amp = 0.52
    tot_amp = 0.0
    for fu, fv in zip(freqs_u, freqs_v):
        ph1 = float(rng.uniform(0, 2 * math.pi))
        ph2 = float(rng.uniform(0, 2 * math.pi))
        ph3 = float(rng.uniform(0, 2 * math.pi))
        wave = (
            0.55 * np.sin(2 * math.pi * (fu * u + fv * v * 0.65) + ph1)
            + 0.45 * np.cos(2 * math.pi * (fu * u - fv * v * 0.85) + ph2)
            + 0.25 * np.sin(2 * math.pi * (fu * 2 * u + fv * 0.5 * v) + ph3)
        )
        out += amp * wave
        tot_amp += amp * 1.25
        amp *= 0.56
    return np.clip(0.5 + 0.5 * (out / max(1e-5, tot_amp)), 0.0, 1.0)


# =============================================================================
# 1. EYE TEXTURE (2048x2048 RGBA)
# =============================================================================
def generate_eye_texture():
    """2048x2048 jewel-like anime golden-amber starry iris + luminous sclera texture."""
    S = 2048
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (xx / (S - 1)) * 2.0 - 1.0  # -1 left, +1 right
    v = 1.0 - (yy / (S - 1)) * 2.0  # +1 top, -1 bottom

    img = np.zeros((S, S, 4), dtype=np.float32)

    # --- Sclera: luminous pearl warm-white with soft lavender upper-lid cast shadow & subtle corner tint ---
    lid_arch = 0.14 * (u ** 2)
    sclera_top = _smoothstep(0.10 + lid_arch, 0.78 + lid_arch, v)
    corner_tint = _smoothstep(0.58, 1.02, np.abs(u)) * (1.0 - _smoothstep(0.25, 0.85, np.abs(v))) * 0.35
    img[:, :, 0] = 0.996 - 0.135 * sclera_top - 0.015 * corner_tint
    img[:, :, 1] = 0.988 - 0.165 * sclera_top - 0.055 * corner_tint
    img[:, :, 2] = 0.994 - 0.075 * sclera_top - 0.035 * corner_tint
    img[:, :, 3] = 1.0

    # --- Iris geometry: fuller generous anime proportions (~70% opening, no startled gap!) ---
    rx, ry = 0.67, 0.80
    cy = -0.045
    nu = u / rx
    nv = (v - cy) / ry
    r = np.sqrt(nu * nu + nv * nv)
    ang = np.arctan2(nv, nu)

    # Anti-aliased iris mask + subtle clean neutral-warm socket shadow at sclera edge
    iris_mask = _smoothstep(1.010, 0.982, r)
    rim_ao = _smoothstep(1.055, 0.992, r) * (1.0 - iris_mask) * 0.14
    img[:, :, 0] *= (1.0 - rim_ao * 0.85)
    img[:, :, 1] *= (1.0 - rim_ao * 0.92)
    img[:, :, 2] *= (1.0 - rim_ao * 0.78)

    # --- Base vertical amber-gold jewel gradient (rich saturated honey-amber at all zoom distances!) ---
    t_vert = np.clip((0.72 - nv) / 1.55, 0.0, 1.0)
    col_deep = np.array([0.24, 0.095, 0.055], dtype=np.float32) # rich warm espresso-chestnut
    col_mid1 = np.array([0.62, 0.27, 0.065], dtype=np.float32)  # deep caramel-amber
    col_mid2 = np.array([0.90, 0.54, 0.10], dtype=np.float32)   # rich vibrant honey gold
    col_glow = np.array([1.00, 0.85, 0.28], dtype=np.float32)   # luminous golden-amber bottom

    c = np.zeros((S, S, 3), dtype=np.float32)
    t1 = _smoothstep(0.00, 0.42, t_vert)
    t2 = _smoothstep(0.32, 0.74, t_vert)
    t3 = _smoothstep(0.62, 0.98, t_vert)
    for k in range(3):
        b0 = col_deep[k] * (1 - t1) + col_mid1[k] * t1
        b1 = b0 * (1 - t2) + col_mid2[k] * t2
        c[:, :, k] = b1 * (1 - t3) + col_glow[k] * t3

    # --- Multi-frequency crystalline iris radial fibers + parallax depth rings ---
    fib1 = 0.5 + 0.5 * np.sin(ang * 28.0 + 0.35 * np.sin(ang * 7.0) + 1.8 * r)
    fib2 = 0.5 + 0.5 * np.sin(ang * 58.0 - 0.5 * np.cos(ang * 11.0) - 2.4 * r)
    fib3 = 0.5 + 0.5 * np.sin(ang * 112.0 + 0.8 * np.sin(ang * 17.0))
    fibers = (0.48 * fib1 + 0.34 * fib2 + 0.18 * fib3) - 0.5
    fiber_band = _smoothstep(0.28, 0.46, r) * _smoothstep(0.92, 0.68, r)
    # Brighter golden fiber sparkle in lower half, rich burnt-amber in upper half
    c[:, :, 0] += fibers * fiber_band * (0.11 + 0.08 * t_vert)
    c[:, :, 1] += fibers * fiber_band * (0.09 + 0.09 * t_vert)
    c[:, :, 2] += fibers * fiber_band * (0.02 + 0.06 * t_vert)

    # Parallax ring 1: golden faceted collarette ring around pupil (r ~ 0.39..0.49)
    col_wiggle = 0.032 * np.sin(ang * 12.0 + 0.6) + 0.016 * np.cos(ang * 24.0)
    collarette = np.exp(-0.5 * ((r - (0.43 + col_wiggle)) / 0.048) ** 2) * (0.45 + 0.55 * t_vert)
    c[:, :, 0] += collarette * 0.24
    c[:, :, 1] += collarette * 0.20
    c[:, :, 2] += collarette * 0.06

    # Parallax ring 2: translucent outer jewel depth ring (r ~ 0.66..0.77)
    ring2 = np.exp(-0.5 * ((r - 0.72) / 0.052) ** 2)
    ring2_dark = np.exp(-0.5 * ((r - 0.61) / 0.042) ** 2) * 0.22
    c[:, :, 0] = c[:, :, 0] * (1.0 - ring2_dark) + ring2 * 0.10 * t_vert
    c[:, :, 1] = c[:, :, 1] * (1.0 - ring2_dark) + ring2 * 0.08 * t_vert
    c[:, :, 2] = c[:, :, 2] * (1.0 - ring2_dark * 0.8) + ring2 * 0.04 * t_vert

    # --- Hero luminous golden lower crescent (rich jewel-like honey-gold translucency!) ---
    cres_outer = np.sqrt((nu / 0.78) ** 2 + ((nv + 0.24) / 0.54) ** 2)
    cres_inner = np.sqrt((nu / 0.54) ** 2 + ((nv + 0.04) / 0.48) ** 2)
    cres_mask = _smoothstep(1.02, 0.56, cres_outer) * _smoothstep(0.55, 1.05, cres_inner) * _smoothstep(0.08, -0.35, nv)
    cres_core = (cres_mask ** 1.55) * (0.72 + 0.28 * fib1)
    c[:, :, 0] = np.clip(c[:, :, 0] + 0.28 * cres_mask + 0.12 * cres_core, 0, 1)
    c[:, :, 1] = np.clip(c[:, :, 1] + 0.29 * cres_mask + 0.15 * cres_core, 0, 1)
    c[:, :, 2] = np.clip(c[:, :, 2] + 0.12 * cres_mask + 0.14 * cres_core, 0, 1)

    # Whisper of lavender hair bounce-light along the very bottom inner rim
    lav_bounce = np.exp(-0.5 * ((r - 0.80) / 0.045) ** 2) * _smoothstep(-0.35, -0.82, nv) * 0.22
    c[:, :, 0] = np.clip(c[:, :, 0] + lav_bounce * 0.45, 0, 1)
    c[:, :, 1] = np.clip(c[:, :, 1] + lav_bounce * 0.30, 0, 1)
    c[:, :, 2] = np.clip(c[:, :, 2] + lav_bounce * 0.78, 0, 1)

    # --- Crisp scalloped dark-espresso outer limbal ring (softer warm brown at very bottom) ---
    limbal_notch = 0.022 * np.sin(ang * 36.0) + 0.012 * np.cos(ang * 64.0)
    limbal = _smoothstep(0.81 + limbal_notch, 0.965, r)
    limbal_bot_soft = 1.0 - 0.28 * _smoothstep(-0.20, -0.85, nv)
    limbal_col = np.array([0.21, 0.095, 0.065], dtype=np.float32)
    for k in range(3):
        w_l = 0.88 * limbal * limbal_bot_soft
        c[:, :, k] = c[:, :, k] * (1.0 - w_l) + limbal_col[k] * w_l

    # --- Upper eyelid cast shadow arc across upper 38% of iris (warm mahogany-plum, relaxed sweet gaze!) ---
    lid_curve = 0.10 + 0.15 * (nu ** 2)
    upper_sh = _smoothstep(lid_curve - 0.06, lid_curve + 0.32, nv)
    upper_sh_hard = _smoothstep(lid_curve + 0.08, lid_curve + 0.20, nv) * 0.35
    sh_fac = np.clip(0.56 * upper_sh + upper_sh_hard, 0.0, 0.78)
    upper_col = np.array([0.20, 0.095, 0.095], dtype=np.float32)
    for k in range(3):
        c[:, :, k] = c[:, :, k] * (1.0 - sh_fac) + upper_col[k] * sh_fac

    # --- Deep soulful oval pupil with warm glowing rim ---
    p_nu = nu / 0.30
    p_nv = (nv - 0.04) / 0.33
    p_r = np.sqrt(p_nu * p_nu + p_nv * p_nv)
    pupil = _smoothstep(1.06, 0.88, p_r)
    pupil_edge_glow = np.exp(-0.5 * ((p_r - 1.08) / 0.14) ** 2) * _smoothstep(0.15, -0.45, nv) * 0.24
    c[:, :, 0] = np.clip(c[:, :, 0] + pupil_edge_glow * 0.95, 0, 1)
    c[:, :, 1] = np.clip(c[:, :, 1] + pupil_edge_glow * 0.65, 0, 1)
    c[:, :, 2] = np.clip(c[:, :, 2] + pupil_edge_glow * 0.18, 0, 1)

    # Subtle internal velvet gradient inside pupil (slightly warmer dark plum at top, deep espresso bottom)
    pupil_col = np.zeros_like(c)
    pupil_col[:, :, 0] = 0.18 - 0.04 * np.clip(p_nv, -1, 1)
    pupil_col[:, :, 1] = 0.08 - 0.02 * np.clip(p_nv, -1, 1)
    pupil_col[:, :, 2] = 0.085 + 0.02 * np.clip(p_nv, -1, 1)
    for k in range(3):
        c[:, :, k] = c[:, :, k] * (1.0 - pupil) + pupil_col[:, :, k] * pupil

    # Composite iris onto sclera
    c = np.clip(c, 0.0, 1.0)
    for k in range(3):
        img[:, :, k] = img[:, :, k] * (1.0 - iris_mask) + c[:, :, k] * iris_mask

    # --- Delicate golden constellation sparkles nestled inside the glowing amber iris ---
    rgb_work = img[:, :, :3].copy()
    sparkles = [
        # (u_pos, v_pos, r_out_px, r_in_px, col, glow_r, glow_s)
        (-0.24, -0.34, 42, 8.5, (1.00, 0.97, 0.82), 26.0, 0.32),
        (0.14, -0.42, 30, 6.0, (1.00, 0.95, 0.72), 20.0, 0.25),
        (-0.08, -0.49, 22, 4.5, (1.00, 0.98, 0.88), 14.0, 0.22),
        (0.34, -0.02, 24, 5.0, (1.00, 0.93, 0.74), 16.0, 0.20),
        (-0.38, -0.08, 20, 4.5, (1.00, 0.95, 0.80), 14.0, 0.18),
        (0.08, 0.06, 18, 3.8, (1.00, 0.92, 0.65), 12.0, 0.22),  # tiny pupil-edge glint!
    ]
    for su, sv, ro, ri, scol, gr, gs in sparkles:
        px = (su + 1.0) * 0.5 * (S - 1)
        py = (1.0 - sv) * 0.5 * (S - 1)
        _draw_star_glow_numpy(rgb_work, px, py, ro, ri, scol, glow_radius=gr, glow_strength=gs)
    img[:, :, :3] = rgb_work

    # --- Crisp multi-point anime catchlights (angled teardrop hero + jewel counter-dot + micro sparkle) ---
    # Tilted primary hero highlight at upper-left
    ang_h = math.radians(22.0)
    du1 = u + 0.27
    dv1 = v - 0.23
    hu1 = du1 * math.cos(ang_h) - dv1 * math.sin(ang_h)
    hv1 = du1 * math.sin(ang_h) + dv1 * math.cos(ang_h)
    r_hl1 = np.sqrt((hu1 / 0.155) ** 2 + (hv1 / 0.195) ** 2)
    hl1 = _smoothstep(1.04, 0.89, r_hl1)
    hl1_bloom = np.exp(-0.5 * (r_hl1 / 1.38) ** 2) * 0.28

    # Secondary crisp counter catchlight at lower-right
    r_hl2 = np.sqrt(((u - 0.26) / 0.088) ** 2 + ((v + 0.19) / 0.095) ** 2)
    hl2 = _smoothstep(1.06, 0.86, r_hl2) * 0.96
    hl2_bloom = np.exp(-0.5 * (r_hl2 / 1.50) ** 2) * 0.22

    # Tertiary micro jewel catchlight at upper-right
    r_hl3 = np.sqrt(((u - 0.29) / 0.044) ** 2 + ((v - 0.28) / 0.048) ** 2)
    hl3 = _smoothstep(1.08, 0.82, r_hl3) * 0.90

    # Tiny luminous curved sheen dot at lower-left
    r_hl4 = np.sqrt(((u + 0.12) / 0.048) ** 2 + ((v + 0.35) / 0.036) ** 2)
    hl4 = _smoothstep(1.08, 0.80, r_hl4) * 0.78

    bloom = np.clip(hl1_bloom + hl2_bloom, 0.0, 0.45)
    hl = np.clip(hl1 + hl2 + hl3 + hl4, 0.0, 1.0)
    for k, warm_b in enumerate((1.0, 0.985, 0.94)):
        img[:, :, k] = np.clip(img[:, :, k] + bloom * warm_b, 0.0, 1.0)
        img[:, :, k] = img[:, :, k] * (1.0 - hl) + 1.0 * hl

    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA")
    p = TEX_DIR / "eye_amber.png"
    out.save(p)
    return p


# =============================================================================
# 2. HAIR STRAND TEXTURE (1024x1024 RGB)
# =============================================================================
def generate_hair_strand_texture():
    """1024x1024 painterly anime lavender hair strand texture.
    UV contract: u in [0,1] across strand (u=0.5 front ridge), v=0 root (PIL bottom) -> v=1 tip (PIL top).
    """
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / (S - 1)             # 0..1 across width (0.5 = front ridge)
    v = 1.0 - yy / (S - 1)       # 0 = root (PIL bottom) -> 1 = tip (PIL top)!

    # --- Root-to-tip dreamy airy pastel lilac (matching ref_head_front.png — let hair_inner carry deeper violet!) ---
    c_root = np.array([0.820, 0.778, 0.948], dtype=np.float32)  # softly shaded pastel lilac crown root
    c_pearl = np.array([0.892, 0.858, 0.982], dtype=np.float32) # luminous airy pearl-lilac upper sheen
    c_mid = np.array([0.865, 0.825, 0.968], dtype=np.float32)   # airy dreamy pastel lilac body
    c_tip = np.array([0.805, 0.758, 0.946], dtype=np.float32)   # soft translucent pastel lavender-lilac tip
    c_tip_warm = np.array([0.845, 0.785, 0.958], dtype=np.float32)  # whisper of orchid-pearl warmth at tip edge

    t_up = _smoothstep(0.00, 0.24, v)
    t_mid = _smoothstep(0.32, 0.68, v)
    t_tip = _smoothstep(0.66, 0.96, v)
    t_edge = _smoothstep(0.88, 1.00, v)

    rgb = np.zeros((S, S, 3), dtype=np.float32)
    for k in range(3):
        col = c_root[k] * (1 - t_up) + c_pearl[k] * t_up
        col = col * (1 - t_mid) + c_mid[k] * t_mid
        col = col * (1 - t_tip) + c_tip[k] * t_tip
        col = col * (1 - 0.35 * t_edge) + c_tip_warm[k] * (0.35 * t_edge)
        rgb[:, :, k] = col

    # --- Cross-strand cylindrical anime depth (bright silky center ridge u=0.5, soft violet occlusion on sides/back) ---
    ridge_dist = np.abs(u - 0.5) * 2.0  # 0 at front center ridge, 1 at back seam
    edge_ao = _smoothstep(0.32, 0.96, ridge_dist)
    ao_tint = np.array([0.86, 0.82, 0.94], dtype=np.float32)
    for k in range(3):
        rgb[:, :, k] *= (1.0 - edge_ao * (1.0 - ao_tint[k]))
    # Subtle luminous ridge highlight along u=0.5
    ridge_lift = np.exp(-0.5 * ((u - 0.5) / 0.16) ** 2) * 0.045
    rgb[:, :, 0] += ridge_lift * 0.95
    rgb[:, :, 1] += ridge_lift * 0.92
    rgb[:, :, 2] += ridge_lift * 1.00

    # --- Fine hand-painted silky vertical hair fiber streaks (slightly drifting organically along v) ---
    drift = 0.014 * np.sin(v * math.pi * 2.2) + 0.007 * np.cos(v * math.pi * 4.5 + u * 6.0)
    u_w = u + drift
    # Multi-scale periodic vertical silk strands
    rng = np.random.default_rng(77)
    fibers = np.zeros((S, S), dtype=np.float32)
    for freq, amp in ((9, 0.24), (19, 0.22), (37, 0.20), (71, 0.18), (128, 0.14)):
        ph = float(rng.uniform(0, 2 * math.pi))
        # Modulate fiber intensity slightly along v so individual streaks fade smoothly like brushstrokes!
        v_mod = 0.65 + 0.35 * np.sin(v * math.pi * (1.5 + freq * 0.04) + ph)
        fibers += amp * np.sin(u_w * 2.0 * math.pi * freq + ph) * v_mod
    # High-frequency fine painted micro-strands (filtered 1D noise stretched vertically!)
    fine_1d = rng.normal(0.0, 1.0, size=(1, S)).astype(np.float32)
    fine_2d = np.repeat(fine_1d, S, axis=0)
    fine_2d = gaussian_filter(fine_2d, sigma=(18.0, 1.4))
    fine_2d = fine_2d / (np.std(fine_2d) + 1e-6)

    streak_total = (0.68 * fibers + 0.32 * np.clip(fine_2d, -2.0, 2.0) * 0.45) * (0.75 + 0.25 * (1.0 - ridge_dist))
    # Bright strands lean warm pearl-white, dark grooves lean cool amethyst-lilac
    pos_s = np.clip(streak_total, 0.0, 1.5)
    neg_s = np.clip(-streak_total, 0.0, 1.5)
    rgb[:, :, 0] += pos_s * 0.055 - neg_s * 0.068
    rgb[:, :, 1] += pos_s * 0.050 - neg_s * 0.078
    rgb[:, :, 2] += pos_s * 0.045 - neg_s * 0.032

    # --- Soft hand-painted anime specular sheen band (crisp organic jagged M-wave luster at v ~ 0.24..0.36) ---
    zig = (
        0.040 * np.sin(u * 2.0 * math.pi * 4.0 + 0.5)
        + 0.025 * np.cos(u * 2.0 * math.pi * 9.0 - 0.8)
        + 0.015 * np.sin(u * 2.0 * math.pi * 17.0)
    )
    band_center = 0.29 + zig
    # Crisp vertical jagged anime highlight shards inside sheen band
    shard_wave = np.sin(u * 2.0 * math.pi * 12.0 + 0.4) * 0.55 + np.cos(u * 2.0 * math.pi * 21.0) * 0.45
    shard_mask = _smoothstep(-0.08, 0.42, shard_wave)
    sheen_core = np.exp(-0.5 * ((v - band_center) / 0.032) ** 2) * (0.35 + 0.65 * shard_mask)
    sheen_halo = np.exp(-0.5 * ((v - band_center) / 0.078) ** 2) * 0.32
    front_only = _smoothstep(0.86, 0.28, ridge_dist)

    # Secondary softer lower sheen kiss near v ~ 0.60
    sheen_low = np.exp(-0.5 * ((v - (0.60 + zig * 0.55)) / 0.048) ** 2) * (0.30 + 0.50 * shard_mask) * 0.32

    sheen = (sheen_core * 0.34 + sheen_halo * 0.10 + sheen_low * 0.14) * front_only
    # Warm pearl-lavender luster highlight (crisp anime hair angel-ring sheen!)
    rgb[:, :, 0] = rgb[:, :, 0] * (1.0 - sheen) + 1.00 * sheen
    rgb[:, :, 1] = rgb[:, :, 1] * (1.0 - sheen) + 0.975 * sheen
    rgb[:, :, 2] = rgb[:, :, 2] * (1.0 - sheen) + 1.00 * sheen

    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    p = TEX_DIR / "hair_strand_tex.png"
    out.save(p)
    return p


# =============================================================================
# 3. SKIN SHADE TEXTURE (1024x1024 RGB)
# =============================================================================
def generate_skin_shade_texture():
    """1024x1024 subtle painterly anime facial skin blush/warmth map.
    UV contract (#9): seam at back (u=0/1), u=0.5 center face, v=(z-1.320)/0.260
    (v=0 chin bottom / PIL y=H-1 -> v=1 crown top / PIL y=0).
    Landmarks: lips u=0.50±0.04 v≈0.14, cheeks u=0.40/0.60 v≈0.25, nose tip u=0.50 v≈0.27, eyes u=0.42/0.58 v≈0.38.
    """
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / (S - 1)             # 0..1 (0.5 = center face)
    v = 1.0 - yy / (S - 1)       # 0 = chin (bottom) -> 1 = crown (top)

    # Porcelain warm-ivory anime skin base matching ref_head_front.png
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.996
    rgb[:, :, 1] = 0.934
    rgb[:, :, 2] = 0.900

    def blend_tint(mask, target_col, strength):
        w = np.clip(mask * strength, 0.0, 1.0)
        for k in range(3):
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - w) + target_col[k] * w

    # 1. Soft rosy-peach anime cheek blush (centered at u=0.398/0.602, v=0.278 — kissing right below outer lower eyes!)
    for cu in (0.398, 0.602):
        # Slightly tilted oval blush following cheekbone contour
        du = (u - cu) / 0.060
        dv = (v - 0.278) / 0.038
        blush = np.exp(-0.5 * (du * du + dv * dv)) ** 1.15
        blend_tint(blush, (0.992, 0.720, 0.700), 0.36)
        # Warm rosy inner blush core
        core = np.exp(-0.5 * (((u - cu) / 0.032) ** 2 + ((v - 0.282) / 0.022) ** 2))
        blend_tint(core, (0.985, 0.642, 0.642), 0.16)

    # 2. Delicate anime nose-tip subsurface peach glow + subtle bridge luminance (u=0.50, v=0.272)
    nose_tip = np.exp(-0.5 * (((u - 0.50) / 0.017) ** 2 + ((v - 0.270) / 0.016) ** 2))
    blend_tint(nose_tip, (0.982, 0.765, 0.730), 0.28)
    # Subtle soft underside shadow just beneath nose tip (gives delicate 2D anime nose read without a black dot!)
    nose_under = np.exp(-0.5 * (((u - 0.50) / 0.010) ** 2 + ((v - 0.256) / 0.007) ** 2))
    blend_tint(nose_under, (0.920, 0.740, 0.715), 0.26)
    # Tiny pearl highlight right on upper nose tip
    nose_hl = np.exp(-0.5 * (((u - 0.50) / 0.009) ** 2 + ((v - 0.284) / 0.012) ** 2))
    blend_tint(nose_hl, (1.000, 0.978, 0.962), 0.42)

    # 3. Delicate lip warmth & subtle sakura-peach sheen (u=0.50±0.036, v≈0.140)
    lip_upper = np.exp(-0.5 * (((u - 0.50) / 0.030) ** 2 + ((v - 0.148) / 0.010) ** 2))
    lip_lower = np.exp(-0.5 * (((u - 0.50) / 0.026) ** 2 + ((v - 0.130) / 0.012) ** 2))
    blend_tint(lip_upper, (0.972, 0.720, 0.715), 0.28)
    blend_tint(lip_lower, (0.978, 0.680, 0.688), 0.36)
    # Soft lip-gloss dot at center of lower lip
    lip_hl = np.exp(-0.5 * (((u - 0.50) / 0.012) ** 2 + ((v - 0.130) / 0.006) ** 2))
    blend_tint(lip_hl, (1.000, 0.945, 0.942), 0.40)

    # 4. Subtle peach-rose eyelid warmth & outer eye corner blush (u=0.42/0.58, v=0.38)
    for eu, sgn in ((0.42, -1.0), (0.58, 1.0)):
        lid_warm = np.exp(-0.5 * (((u - eu) / 0.044) ** 2 + ((v - 0.425) / 0.026) ** 2))
        blend_tint(lid_warm, (0.975, 0.815, 0.790), 0.22)
        outer_eye = np.exp(-0.5 * (((u - (eu + sgn * 0.038)) / 0.024) ** 2 + ((v - 0.370) / 0.022) ** 2))
        blend_tint(outer_eye, (0.980, 0.750, 0.745), 0.20)
        # Subtle lower aegyo-sal cream highlight
        tear_hl = np.exp(-0.5 * (((u - eu) / 0.030) ** 2 + ((v - 0.322) / 0.012) ** 2))
        blend_tint(tear_hl, (1.000, 0.968, 0.945), 0.28)

    # 5. Subtle warm-peach subsurface softness at chin underside, jawline/temple edge separation, and upper forehead
    chin_sub = _smoothstep(0.095, 0.012, v)
    blend_tint(chin_sub, (0.948, 0.798, 0.774), 0.26)
    # Soft warm temple/jaw cheek-turning shadow so porcelain face silhouette reads crisply against white studio backdrop!
    jaw_edge = (
        np.exp(-0.5 * (((u - 0.285) / 0.055) ** 2 + ((v - 0.19) / 0.13) ** 2))
        + np.exp(-0.5 * (((u - 0.715) / 0.055) ** 2 + ((v - 0.19) / 0.13) ** 2))
    )
    blend_tint(jaw_edge, (0.952, 0.812, 0.788), 0.20)
    temple_sub = (
        np.exp(-0.5 * (((u - 0.25) / 0.065) ** 2 + ((v - 0.34) / 0.12) ** 2))
        + np.exp(-0.5 * (((u - 0.75) / 0.065) ** 2 + ((v - 0.34) / 0.12) ** 2))
    )
    blend_tint(temple_sub, (0.968, 0.795, 0.772), 0.24)
    hairline_soft = _smoothstep(0.62, 0.88, v)
    blend_tint(hairline_soft, (0.960, 0.855, 0.840), 0.16)

    # 6. Ultra-subtle painterly porcelain skin micro-variation (prevents sterile digital flat fill)
    rng = np.random.default_rng(19)
    grain = gaussian_filter(rng.normal(0.0, 1.0, (S // 4, S // 4)).astype(np.float32), sigma=2.5)
    grain_im = np.array(Image.fromarray(((grain - grain.min()) / (grain.max() - grain.min() + 1e-6) * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR), dtype=np.float32) / 255.0 - 0.5
    rgb[:, :, 0] = np.clip(rgb[:, :, 0] + grain_im * 0.008, 0, 1)
    rgb[:, :, 1] = np.clip(rgb[:, :, 1] + grain_im * 0.009, 0, 1)
    rgb[:, :, 2] = np.clip(rgb[:, :, 2] + grain_im * 0.008, 0, 1)

    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    p = TEX_DIR / "skin_shade_tex.png"
    out.save(p)
    return p


# =============================================================================
# 4. SKIRT GALAXY TEXTURE (2048x1024 RGB, 2x supersampled gold filigree!)
# =============================================================================
def generate_galaxy_skirt_texture():
    """2048x1024 museum-grade royal-violet starry nebula + constellations + gothic gold filigree hem.
    UV contract (#11): seam at back (u=0/1), u=0.5 front center, v=1 waist (PIL y=0) -> v=0 hem (PIL y=H-1).
    """
    W, H = 2048, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / W
    v_img = yy / H  # 0 top (waist) -> 1 bottom (hem)

    # --- 1. Multi-layered cosmic twilight-indigo -> luminous amethyst-violet nebula ---
    n1 = _periodic_fbm(u, v_img, seed=101, freqs_u=(2, 3, 5, 9, 15), freqs_v=(2, 4, 6, 9, 13))
    n2 = _periodic_fbm(u + 0.18, v_img * 1.15, seed=207, freqs_u=(1, 4, 7, 11, 18), freqs_v=(3, 5, 8, 12, 16))
    swirl = _periodic_fbm(u + 0.08 * np.sin(v_img * 6.0), v_img, seed=313, freqs_u=(3, 6, 10, 16), freqs_v=(2, 5, 9, 14))

    # Dreamy diagonal Milky-Way nebula cloud band peaking in lower-middle skirt (y in [0.35, 0.84])
    band_env = np.exp(-0.5 * ((v_img - (0.62 - 0.12 * np.sin(u * 2 * math.pi * 2.0 - 0.6))) / 0.24) ** 2)
    # Hero bright amethyst-orchid nebula glow on front center apron (u ~ 0.5) & sweeping side flares!
    front_glow = np.exp(-0.5 * ((u - 0.50) / 0.16) ** 2) * _smoothstep(0.22, 0.72, v_img) * _smoothstep(0.95, 0.78, v_img)
    neb_purple = np.clip(band_env * (0.45 + 0.95 * n1) + 0.42 * front_glow * (0.6 + 0.5 * n2), 0.0, 1.25)
    neb_orchid = np.clip(band_env * _smoothstep(0.46, 0.88, n2) * 0.95 + 0.35 * front_glow * swirl, 0.0, 1.0)
    neb_cyan = np.clip(np.exp(-0.5 * ((v_img - 0.46) / 0.20) ** 2) * _smoothstep(0.55, 0.90, swirl) * 0.55, 0.0, 0.65)

    # Base deep gothic twilight sapphire -> rich royal violet gradient
    top_dark = _smoothstep(0.28, 0.0, v_img)
    r = 0.175 + 0.115 * v_img - 0.045 * top_dark
    g = 0.155 + 0.075 * v_img - 0.040 * top_dark
    b = 0.375 + 0.160 * v_img - 0.065 * top_dark

    # Blend deep velvety amethyst & dreamy orchid nebula clouds (rich brocade depth, never washed-out glare!)
    r += 0.20 * neb_purple + 0.16 * neb_orchid + 0.03 * neb_cyan
    g += 0.09 * neb_purple + 0.095 * neb_orchid + 0.13 * neb_cyan
    b += 0.26 * neb_purple + 0.21 * neb_orchid + 0.22 * neb_cyan

    # Subtle gothic brocade micro-weave + gathered vertical drapery fold shading (12 organic folds!)
    weave = (
        0.5 * np.sin(xx * 1.6 + yy * 1.6)
        + 0.5 * np.sin(xx * 1.6 - yy * 1.6)
    ) * 0.012
    fold_wave = (
        0.65 * np.sin(u * 2 * math.pi * 12.0 + 0.55)
        + 0.25 * np.sin(u * 2 * math.pi * 24.0 - 0.3)
        + 0.10 * np.cos(u * 2 * math.pi * 6.0)
    )
    pleat_shade = 0.93 + 0.075 * fold_wave * (0.35 + 0.65 * v_img)
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb * pleat_shade[:, :, None] + weave[:, :, None], 0.0, 1.0)

    # Darken slightly behind bottom hem filigree band so gold embroidery pops like a scale figure!
    hem_bg = _smoothstep(0.76, 0.84, v_img) * 0.22
    rgb *= (1.0 - hem_bg[:, :, None])

    # --- 2. Multi-scale sparkling stardust, dreamy bokeh & hero glowing 4-point stars ---
    rng = np.random.default_rng(42)
    # Tier A: 1800 crisp twinkling micro-stars
    for _ in range(1800):
        sx = int(rng.integers(0, W))
        sy = int(rng.integers(int(H * 0.04), int(H * 0.83)))
        br = float(rng.uniform(0.55, 1.0))
        if rng.random() > 0.38:
            sc = np.array([br * 0.92, br * 0.90, br * 1.00], dtype=np.float32)  # cool lavender-white
        else:
            sc = np.array([br * 1.00, br * 0.91, br * 0.68], dtype=np.float32)  # warm pale gold
        rad = int(rng.choice([0, 0, 1, 1]))
        y0, y1 = max(0, sy - rad), min(H, sy + rad + 1)
        x0, x1 = max(0, sx - rad), min(W, sx + rad + 1)
        rgb[y0:y1, x0:x1] = np.clip(rgb[y0:y1, x0:x1] * 0.25 + sc * 0.95, 0, 1)

    # Tier B: 180 dreamy soft nebula bokeh stars
    for _ in range(180):
        sx = float(rng.uniform(16, W - 16))
        sy = float(rng.uniform(H * 0.14, H * 0.79))
        gr = float(rng.uniform(3.5, 9.0))
        col = (1.0, 0.92, 0.74) if rng.random() > 0.5 else (0.85, 0.82, 1.0)
        _draw_star_glow_numpy(rgb, sx, sy, r_out=gr * 1.3, r_in=gr * 0.28, color_rgb=col, glow_radius=gr * 1.1, glow_strength=0.35)

    # --- 3. Varied graceful astronomical constellation patterns + Milky Way dotted arcs (2x supersampled!) ---
    SS = 2
    SW, SH = W * SS, H * SS
    overlay = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    gold_bright = (252, 224, 148, 255)
    gold_hi = (255, 242, 198, 255)
    gold_mid = (224, 192, 122, 240)
    gold_shadow = (76, 56, 48, 175)
    gold_line = (232, 206, 152, 175)
    star_white = (255, 250, 234, 255)

    # 5 distinct graceful astronomical constellation motifs (nodes + clean non-overlapping edge pairs!)
    constellation_templates = [
        # 0: Cassiopeia sweeping W-crown
        ([(0.12, 0.35), (0.31, 0.25), (0.50, 0.39), (0.71, 0.29), (0.87, 0.43), (0.63, 0.58), (0.35, 0.53)],
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (2, 5)]),
        # 1: Lyra celestial harp & tail
        ([(0.20, 0.28), (0.44, 0.22), (0.58, 0.38), (0.35, 0.45), (0.78, 0.52), (0.60, 0.64)],
         [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5)]),
        # 2: Front-left graceful zodiac sweep rising toward front center (panel 3)
        ([(0.10, 0.60), (0.32, 0.50), (0.54, 0.37), (0.76, 0.26), (0.88, 0.46), (0.66, 0.62), (0.40, 0.66)],
         [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6)]),
        # 3: Front-right mirrored celestial comet arc descending gracefully (panel 4)
        ([(0.12, 0.28), (0.34, 0.38), (0.56, 0.50), (0.80, 0.60), (0.26, 0.58), (0.48, 0.67), (0.74, 0.34)],
         [(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (2, 6)]),
        # 4: Corona Borealis delicate celestial arc
        ([(0.14, 0.44), (0.30, 0.31), (0.50, 0.26), (0.70, 0.32), (0.85, 0.45), (0.68, 0.60), (0.38, 0.59)],
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
    ]
    panel_order = [0, 1, 4, 2, 3, 1, 0, 4]

    n_rep = 8
    seg_w = SW / n_rep
    hero_stars_xy = []
    for i in range(n_rep):
        x0 = i * seg_w
        nodes, edges = constellation_templates[panel_order[i]]
        pts = [(x0 + px * seg_w, py * SH) for px, py in nodes]
        # Crisp fine glowing constellation connectors (zero double-back overlaps!)
        for a, b in edges:
            draw.line([pts[a], pts[b]], fill=(240, 218, 165, 85), width=6)
            draw.line([pts[a], pts[b]], fill=gold_line, width=2)
        # Fine dotted Milky Way sub-arc connecting sectors
        for k in range(18):
            t = k / 17.0
            dx = x0 + t * seg_w
            dy = SH * (0.60 - 0.13 * math.sin((i + t) * math.pi * 0.75))
            draw.ellipse([dx - 2.5, dy - 2.5, dx + 2.5, dy + 2.5], fill=(246, 232, 198, 160))
        for px, py in pts:
            hero_stars_xy.append((px / SS, py / SS, 11.0, 2.8))
        # Hero big sparkling star in lower-middle of each panel
        hero_stars_xy.append(((x0 + seg_w * 0.50) / SS, H * 0.70, 24.0, 5.2))
        hero_stars_xy.append(((x0 + seg_w * 0.16) / SS, H * 0.67, 14.0, 3.2))

    # --- 4. Museum-grade Ornate Gothic Pointed-Ogee Gold Filigree Arch Hem (y = 0.785H..0.985H) ---
    arch_n = 16
    aw = SW / arch_n

    # Subtle dark drop-shadow behind top trim & bottom hem
    draw.line([(0, int(SH * 0.802)), (SW, int(SH * 0.802))], fill=gold_shadow, width=10)
    draw.line([(0, int(SH * 0.796)), (SW, int(SH * 0.796))], fill=gold_mid, width=5)
    draw.line([(0, int(SH * 0.812)), (SW, int(SH * 0.812))], fill=gold_bright, width=3)

    # Tiny gold pearl beading along top filigree border
    for bx in range(0, SW, 26):
        draw.ellipse([bx - 3.5, SH * 0.804 - 3.5, bx + 3.5, SH * 0.804 + 3.5], fill=gold_hi)

    # Bottom double metallic gold hem band
    draw.line([(0, int(SH * 0.946)), (SW, int(SH * 0.946))], fill=gold_shadow, width=14)
    draw.line([(0, int(SH * 0.942)), (SW, int(SH * 0.942))], fill=gold_mid, width=6)
    draw.line([(0, int(SH * 0.960)), (SW, int(SH * 0.960))], fill=gold_bright, width=14)
    draw.line([(0, int(SH * 0.957)), (SW, int(SH * 0.957))], fill=gold_hi, width=5)
    draw.line([(0, int(SH * 0.974)), (SW, int(SH * 0.974))], fill=(142, 108, 62, 255), width=7)

    # 16 ornate gothic pointed-ogee arches with inner filigree, baroque curls & star finials!
    for i in range(arch_n):
        ax0 = i * aw
        axm = ax0 + aw * 0.5

        outer_pts = []
        inner_pts = []
        shadow_pts = []
        for k in range(41):
            t = k / 40.0
            px = ax0 + t * aw
            # Pointed gothic ogee curve: pinched graceful peak at t=0.5, soft flared shoulders!
            s = math.sin(t * math.pi)
            ogee = (s ** 1.15) * (0.82 + 0.18 * (s ** 3.0))
            py_out = SH * (0.942 - 0.120 * ogee)
            py_in = SH * (0.940 - 0.095 * (s ** 1.30))
            outer_pts.append((px, py_out))
            inner_pts.append((px, py_in))
            shadow_pts.append((px, py_out + 5.0))

        # Draw shadow, outer gold rib, bright highlight rib, and fine inner arch rib
        draw.line(shadow_pts, fill=gold_shadow, width=14)
        draw.line(outer_pts, fill=gold_mid, width=11)
        draw.line(outer_pts, fill=gold_bright, width=7)
        draw.line([(px, py - 1.5) for px, py in outer_pts], fill=gold_hi, width=2)
        draw.line(inner_pts, fill=gold_mid, width=4)

        # Symmetrical baroque filigree scroll curls nestled inside each arch shoulder
        for sgn in (-1.0, 1.0):
            curl_pts = []
            for k in range(22):
                tt = k / 21.0
                ang = tt * math.pi * 1.85
                rad = (28.0 - 17.0 * tt) * (aw / 256.0)
                cx_c = axm + sgn * aw * 0.19 - sgn * math.cos(ang) * rad
                cy_c = SH * 0.892 - math.sin(ang) * rad * 0.95
                curl_pts.append((cx_c, cy_c))
            draw.line(curl_pts, fill=gold_bright, width=4)
            # Tiny golden pearl at curl tip
            ex, ey = curl_pts[-1]
            draw.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=gold_hi)

        # Crown star finial at arch peak + jewel pendant inside arch + valley diamond star
        _draw_four_point_star(draw, axm, SH * 0.820, 26, 7.5, gold_shadow)
        _draw_four_point_star(draw, axm, SH * 0.818, 24, 6.5, gold_bright)
        _draw_four_point_star(draw, axm, SH * 0.818, 15, 4.0, gold_hi)

        # Teardrop jewel pendant suspended inside arch center
        draw.line([(axm, SH * 0.848), (axm, SH * 0.888)], fill=gold_mid, width=3)
        _draw_four_point_star(draw, axm, SH * 0.902, 16, 6.0, gold_bright)
        draw.ellipse([axm - 6, SH * 0.902 - 6, axm + 6, SH * 0.902 + 6], fill=star_white)

        # Valley diamond finial at seam between arches
        _draw_four_point_star(draw, ax0, SH * 0.922, 15, 4.5, gold_bright)
        draw.ellipse([ax0 - 4, SH * 0.922 - 4, ax0 + 4, SH * 0.922 + 4], fill=gold_hi)

    # Downsample 2x crisp supersampled filigree overlay onto galaxy canvas
    ov_ds = np.array(overlay.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
    ov_a = ov_ds[:, :, 3:4]
    rgb = rgb * (1.0 - ov_a) + ov_ds[:, :, :3] * ov_a

    # Add luminous additive constellation & hero star glows on top
    for sx, sy, ro, ri in hero_stars_xy:
        _draw_star_glow_numpy(rgb, sx, sy, ro, ri, (1.00, 0.90, 0.62), glow_radius=ro * 0.72, glow_strength=0.45)

    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    p = TEX_DIR / "skirt_galaxy.png"
    out.save(p)
    return p


# =============================================================================
# 5. CORSET BODICE TEXTURE (2048x1024 RGB, 2x supersampled gold scrollwork!)
# =============================================================================
def generate_corset_texture():
    """2048x1024 rich royal-indigo velvet/satin corset bodice with baroque gold bust scrollwork & starry waist.
    UV contract (#11): seam strictly at back center (u=0/1), u=0.5 front center,
    princess seams u=0.36/0.64, v=1 bust top (PIL y=0) -> v=0 waist hem (PIL y=H-1).
    """
    W, H = 2048, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / W
    v_img = yy / H  # 0 top (bust neckline) -> 1 bottom (waist hem)

    # --- 1. Rich royal-indigo velvet/satin paneled base with tailored seam shading ---
    # Tailored vertical panel seams: back-center 0.0, back-princess 0.14/0.86, side 0.25/0.75, front-princess 0.36/0.64, front-center 0.50
    seam_us = [0.0, 0.14, 0.25, 0.36, 0.50, 0.64, 0.75, 0.86, 1.0]
    seam_dist = np.full_like(u, 1.0)
    for su in seam_us:
        d = np.minimum(np.abs(u - su), 1.0 - np.abs(u - su))
        seam_dist = np.minimum(seam_dist, d)

    # Soft tailored panel pillowing: brighter luminous satin sheen at panel centers, plush darker velvet in seams!
    panel_sheen = _smoothstep(0.004, 0.045, seam_dist)
    # Subtle sweetheart bust luminous highlight at u ~ 0.41 / 0.59, v_img ~ 0.25
    bust_hl = (
        np.exp(-0.5 * (((u - 0.415) / 0.065) ** 2 + ((v_img - 0.26) / 0.16) ** 2))
        + np.exp(-0.5 * (((u - 0.585) / 0.065) ** 2 + ((v_img - 0.26) / 0.16) ** 2))
    )
    # Soft cosmic amethyst-indigo shimmer across lower waist
    waist_neb = _periodic_fbm(u, v_img, seed=88, freqs_u=(2, 4, 8), freqs_v=(2, 4, 7)) * _smoothstep(0.55, 0.92, v_img)

    # Base twilight royal-indigo palette matching ref_front.png
    r = 0.205 + 0.068 * panel_sheen + 0.055 * bust_hl + 0.055 * waist_neb
    g = 0.180 + 0.060 * panel_sheen + 0.048 * bust_hl + 0.032 * waist_neb
    b = 0.365 + 0.105 * panel_sheen + 0.088 * bust_hl + 0.090 * waist_neb

    # Subtle vertical darkening toward waist cinch + top bust curve
    cinch = np.exp(-0.5 * ((v_img - 0.72) / 0.18) ** 2) * 0.09
    r -= cinch * 0.6
    g -= cinch * 0.6
    b -= cinch * 0.3

    # Fine diagonal woven satin twill micro-grain (subtle tactile fabric sheen!)
    twill = (np.sin(xx * 1.4 + yy * 2.1) * 0.5 + np.sin(xx * 2.8 - yy * 0.7) * 0.5) * 0.011
    rgb = np.stack([r, g, b], axis=-1) + twill[:, :, None]
    rgb = np.clip(rgb, 0.0, 1.0)

    # --- 2. 2x Supersampled Ornate Gold Piping, Baroque Bust Scrollwork & Starry Waist Embroidery ---
    SS = 2
    SW, SH = W * SS, H * SS
    ov = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    gold_bright = (250, 220, 140, 255)
    gold_hi = (255, 242, 198, 255)
    gold_mid = (212, 178, 108, 245)
    gold_dark = (52, 42, 78, 210)
    seam_velvet = (42, 34, 74, 210)
    seam_hi = (108, 98, 158, 175)

    # Subtle satin boning seam channels at side & back panels
    for su in (0.14, 0.25, 0.75, 0.86):
        sx = int(su * SW)
        draw.line([(sx - 6, 0), (sx - 6, SH)], fill=seam_velvet, width=6)
        draw.line([(sx + 6, 0), (sx + 6, SH)], fill=seam_velvet, width=6)
        draw.line([(sx, int(SH * 0.04)), (sx, int(SH * 0.94))], fill=seam_hi, width=5)

    # Hero Gold Princess Seams on front (u = 0.36 & u = 0.64) + matching fine back gold seams (u = 0.14 & 0.86)!
    for su, w_main in ((0.36, 13), (0.64, 13), (0.14, 8), (0.86, 8)):
        sx = int(su * SW)
        draw.line([(sx - w_main, int(SH * 0.05)), (sx - w_main, int(SH * 0.95))], fill=gold_dark, width=7)
        draw.line([(sx + w_main, int(SH * 0.05)), (sx + w_main, int(SH * 0.95))], fill=gold_dark, width=7)
        draw.line([(sx, int(SH * 0.05)), (sx, int(SH * 0.95))], fill=gold_mid, width=w_main)
        draw.line([(sx, int(SH * 0.05)), (sx, int(SH * 0.95))], fill=gold_bright, width=max(4, w_main - 5))
        draw.line([(sx - 2, int(SH * 0.05)), (sx - 2, int(SH * 0.95))], fill=gold_hi, width=2)

    # Top Sweetheart Neckline Gold Trim Piping (dips cleanly at front center u=0.50!)
    neck_pts = []
    for k in range(161):
        uu = k / 160.0
        # Gentle sweetheart dip at u=0.50, arching over bust peaks at u=0.41 / 0.59!
        dip = 0.055 * math.exp(-0.5 * ((uu - 0.50) / 0.048) ** 2)
        arch = -0.015 * (
            math.exp(-0.5 * ((uu - 0.41) / 0.055) ** 2) + math.exp(-0.5 * ((uu - 0.59) / 0.055) ** 2)
        )
        ny = SH * (0.048 + dip + arch)
        neck_pts.append((uu * SW, ny))
    draw.line([(x, y + 6) for x, y in neck_pts], fill=gold_dark, width=16)
    draw.line(neck_pts, fill=gold_mid, width=13)
    draw.line(neck_pts, fill=gold_bright, width=8)
    draw.line([(x, y - 2) for x, y in neck_pts], fill=gold_hi, width=3)

    # Lush Connected Baroque Gothic Gold Bust Filigree Garland (nestled cleanly below 3D sweetheart piping!)
    for sgn in (-1.0, 1.0):
        # Main sweeping baroque filigree arch emerging smoothly from center brooch -> arching over bust -> curling outward!
        arch_pts = []
        for k in range(45):
            t = k / 44.0
            uu = 0.50 + sgn * (0.045 + 0.165 * t)
            # Nestled cleanly below top 3D gold piping so painted scrollwork frames the bust without overlap!
            yy_s = 0.122 - 0.022 * math.sin(t * math.pi) + 0.062 * (t ** 2.2) + 0.014 * math.exp(-0.5 * ((t - 0.0) / 0.18) ** 2)
            arch_pts.append((uu * SW, yy_s * SH))
        draw.line([(x, y + 5) for x, y in arch_pts], fill=gold_dark, width=13)
        draw.line(arch_pts, fill=gold_mid, width=10)
        draw.line(arch_pts, fill=gold_bright, width=6)
        draw.line([(x, y - 1.5) for x, y in arch_pts], fill=gold_hi, width=2)

        # Connected inner filigree spiral curling downward from arch peak toward sweetheart center!
        sp_in = []
        for k in range(30):
            t = k / 29.0
            ang = math.pi * 0.15 + t * math.pi * 1.95
            rad = (54.0 - 36.0 * t)
            cx = (0.50 + sgn * 0.090) * SW - sgn * math.cos(ang) * rad * 0.95
            cy = 0.162 * SH + math.sin(ang) * rad * 0.78
            sp_in.append((cx, cy))
        draw.line([(x, y + 4) for x, y in sp_in], fill=gold_dark, width=10)
        draw.line(sp_in, fill=gold_bright, width=6)
        draw.line([(x, y - 1.5) for x, y in sp_in], fill=gold_hi, width=2)
        draw.ellipse([sp_in[-1][0] - 5, sp_in[-1][1] - 5, sp_in[-1][0] + 5, sp_in[-1][1] + 5], fill=gold_hi)

        # Connected outer filigree volute spiraling gracefully down along outer bust cup!
        sp_out = []
        for k in range(32):
            t = k / 31.0
            ang = -math.pi * 0.35 + t * math.pi * 2.15
            rad = (64.0 - 44.0 * t)
            cx = (0.50 + sgn * 0.168) * SW + sgn * math.cos(ang) * rad * 1.05
            cy = 0.184 * SH + math.sin(ang) * rad * 0.88
            sp_out.append((cx, cy))
        draw.line([(x, y + 4) for x, y in sp_out], fill=gold_dark, width=10)
        draw.line(sp_out, fill=gold_bright, width=6)
        draw.line([(x, y - 1.5) for x, y in sp_out], fill=gold_hi, width=2)
        draw.ellipse([sp_out[-1][0] - 5, sp_out[-1][1] - 5, sp_out[-1][0] + 5, sp_out[-1][1] + 5], fill=gold_hi)

        # Descending gothic fleur-de-lis filigree tendril cascading down along princess seam (u ~ 0.36 / 0.64!)
        tendril = []
        for k in range(28):
            t = k / 27.0
            uu = (0.50 + sgn * 0.140) + sgn * 0.018 * math.sin(t * math.pi * 2.0) * (1.0 - 0.4 * t)
            yy_t = (0.145 + 0.24 * t)
            tendril.append((uu * SW, yy_t * SH))
        draw.line([(x, y + 3) for x, y in tendril], fill=gold_dark, width=9)
        draw.line(tendril, fill=gold_bright, width=5)

        # Delicate gothic diamond & pearl filigree accent along front princess seam mid-waist (y ~ 0.48..0.68)
        for dy_d in (0.48, 0.64):
            dx_c = (0.50 + sgn * 0.140) * SW
            dy_c = dy_d * SH
            _draw_four_point_star(draw, dx_c, dy_c, 22, 6, gold_bright)
            draw.ellipse([dx_c - 4, dy_c - 4, dx_c + 4, dy_c + 4], fill=gold_hi)

        # Hero baroque crest 4-point star crowning bust filigree garland + twin tiny pearls!
        _draw_four_point_star(draw, (0.50 + sgn * 0.125) * SW, 0.122 * SH, 32, 9.0, gold_dark)
        _draw_four_point_star(draw, (0.50 + sgn * 0.125) * SW, 0.120 * SH, 29, 7.8, gold_bright)
        _draw_four_point_star(draw, (0.50 + sgn * 0.125) * SW, 0.120 * SH, 17, 4.2, gold_hi)
        draw.ellipse([(0.50 + sgn * 0.125) * SW - 5, 0.188 * SH - 5, (0.50 + sgn * 0.125) * SW + 5, 0.188 * SH + 5], fill=gold_hi)

        # Lower waist starry embroidery cluster + sweeping constellation lines (matching ref_front!)
        c_pts = [
            ((0.50 + sgn * 0.075) * SW, 0.825 * SH),
            ((0.50 + sgn * 0.140) * SW, 0.865 * SH),
            ((0.50 + sgn * 0.210) * SW, 0.815 * SH),
            ((0.50 + sgn * 0.285) * SW, 0.860 * SH),
        ]
        draw.line(c_pts, fill=(228, 200, 140, 175), width=4)
        for idx_p, (px, py) in enumerate(c_pts):
            ro = 36 if idx_p == 1 else (26 if idx_p == 2 else 20)
            ri = ro * 0.27
            _draw_four_point_star(draw, px, py + 3, ro + 2, ri + 1, gold_dark)
            _draw_four_point_star(draw, px, py, ro, ri, gold_bright)
            _draw_four_point_star(draw, px, py, ro * 0.55, ri * 0.5, gold_hi)

        # Matching elegant back waist & shoulder-blade stars (u ~ 0.08 / 0.92)
        bx = (0.08 if sgn < 0 else 0.92) * SW
        _draw_four_point_star(draw, bx, 0.845 * SH, 26, 7.0, gold_bright)
        _draw_four_point_star(draw, (0.14 if sgn < 0 else 0.86) * SW, 0.18 * SH, 22, 6.0, gold_bright)

    # Bottom Gold Waist Hem Double-Piping + Beading (v_img ~ 0.93..0.96)
    draw.line([(0, int(SH * 0.946)), (SW, int(SH * 0.946))], fill=gold_dark, width=16)
    draw.line([(0, int(SH * 0.940)), (SW, int(SH * 0.940))], fill=gold_mid, width=12)
    draw.line([(0, int(SH * 0.938)), (SW, int(SH * 0.938))], fill=gold_bright, width=7)
    draw.line([(0, int(SH * 0.936)), (SW, int(SH * 0.936))], fill=gold_hi, width=2)
    for bx in range(16, SW, 44):
        draw.ellipse([bx - 4, SH * 0.916 - 4, bx + 4, SH * 0.916 + 4], fill=gold_bright)

    # Downsample supersampled embroidery onto corset velvet base
    ov_ds = np.array(ov.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
    ov_a = ov_ds[:, :, 3:4]
    rgb = rgb * (1.0 - ov_a) + ov_ds[:, :, :3] * ov_a

    # Subtle twinkling stardust freckles across lower corset
    rng = np.random.default_rng(55)
    for _ in range(260):
        sx = int(rng.integers(0, W))
        sy = int(rng.integers(int(H * 0.45), int(H * 0.90)))
        if rng.random() > 0.4:
            rgb[sy, sx] = np.clip(rgb[sy, sx] * 0.2 + np.array([0.98, 0.90, 0.68]), 0, 1)

    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    p = TEX_DIR / "corset_bodice.png"
    out.save(p)
    return p


# =============================================================================
# 6. TIGHTS DIAMOND FISHNET TEXTURE (1024x1024 RGB)
# =============================================================================
def generate_fishnet_tights_texture():
    """1024x1024 refined sheer dark-lavender diamond fishnet tights with warm front shin/thigh highlight.
    UV contract (#11): seam strictly at back of calf (u=0/1), u=0.5 front shin/thigh center,
    uv_u_scale=1.0, uv_v_scale=2.2 (100% seamless periodic in both u and v!).
    """
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / S
    v = yy / S

    # --- 1. Cylindrical sheer-nylon over luminous peach skin gradient (peaking at u=0.5 front shin/thigh!) ---
    # 100% periodic in u (cos(2*pi*(u-0.5)) = +1 at front u=0.5, -1 at back seam u=0/1)
    front_sheer = (0.5 + 0.5 * np.cos(2.0 * math.pi * (u - 0.5))) ** 1.35

    col_edge = np.array([0.435, 0.362, 0.482], dtype=np.float32)   # denser sheer gothic plum-lavender sides/back
    col_front = np.array([0.768, 0.652, 0.692], dtype=np.float32)  # warm luminous peach-skin showing through front!
    col_core = np.array([0.845, 0.728, 0.742], dtype=np.float32)   # soft specular shin/thigh skin highlight center

    core_hl = np.exp(-0.5 * ((u - 0.50) / 0.115) ** 2) * 0.45
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    for k in range(3):
        base = col_edge[k] * (1.0 - front_sheer) + col_front[k] * front_sheer
        rgb[:, :, k] = base * (1.0 - core_hl) + col_core[k] * core_hl

    # Ultra-fine translucent nylon sheer micro-knit texture (periodic!)
    knit = (
        0.5 * np.sin(u * 2 * math.pi * 128.0) * np.sin(v * 2 * math.pi * 128.0)
        + 0.5 * np.sin(u * 2 * math.pi * 64.0 + v * 2 * math.pi * 64.0)
    ) * 0.012
    rgb = np.clip(rgb + knit[:, :, None], 0.0, 1.0)

    # --- 2. 2x Supersampled Crisp Diamond Fishnet Lattice with Braided Thread Micro-Detail ---
    # Periodic integer grid: n_u = 12 around leg, n_v = 12 per tile -> exact seamless wrap at u=0/1 AND v=0/1!
    SS = 2
    W2 = S * SS
    yy2, xx2 = np.mgrid[0:W2, 0:W2].astype(np.float32)
    u2 = xx2 / W2
    v2 = yy2 / W2

    n_u = 12.0
    n_v = 12.0
    # Diagonal coordinates p = n_u*u + n_v*v and q = n_u*u - n_v*v
    p = u2 * n_u + v2 * n_v
    q = u2 * n_u - v2 * n_v
    dp = np.abs(p - np.round(p))  # 0 at line center, 0.5 at diamond center
    dq = np.abs(q - np.round(q))

    # Crisp braided thread thickness + delicate double-ply micro-highlight + soft shadow!
    # Thread half-width ~ 0.032 in diamond cell units (~2.7px at 1K -> razor crisp!)
    line_p = _smoothstep(0.044, 0.018, dp)
    line_q = _smoothstep(0.044, 0.018, dq)
    # Subtle micro-twist sheen running along each diagonal thread
    twist_p = 0.5 + 0.5 * np.sin(q * 2.0 * math.pi * 6.0)
    twist_q = 0.5 + 0.5 * np.sin(p * 2.0 * math.pi * 6.0)

    # Subtle soft drop shadow right next to thread (gives real raised yarn look on sheer hosiery!)
    sh_p = _smoothstep(0.088, 0.032, dp) * (1.0 - line_p) * 0.28
    sh_q = _smoothstep(0.088, 0.032, dq) * (1.0 - line_q) * 0.28
    # Delicate inner diamond sheer edge vignette
    cell_shadow = np.clip(sh_p + sh_q, 0.0, 0.36)

    # Crisp tiny knotted crossing dot at every lattice intersection (dp -> 0 AND dq -> 0)
    node_d = np.sqrt(dp * dp + dq * dq)
    knot = _smoothstep(0.074, 0.034, node_d)
    knot_hl = _smoothstep(0.042, 0.010, np.sqrt((dp - 0.012) ** 2 + (dq - 0.012) ** 2)) * 0.35

    thread_mask = np.clip(np.maximum(line_p, line_q), 0.0, 1.0)
    thread_tw = np.where(line_p >= line_q, twist_p, twist_q)

    # Upsample sheer leg base to 2x, composite threads, then LANCZOS downsample to 1024x1024!
    base_2x = np.array(
        Image.fromarray((rgb * 255).astype(np.uint8), "RGB").resize((W2, W2), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Apply subtle shadow around threads
    base_2x *= (1.0 - cell_shadow[:, :, None] * 0.45)

    # Thread color: dark gothic plum-lavender yarn with subtle silky twist sheen (slightly warmer on front!)
    front_2x = (0.5 + 0.5 * np.cos(2.0 * math.pi * (u2 - 0.5))) ** 1.35
    th_r = 0.275 + 0.055 * front_2x + 0.045 * thread_tw
    th_g = 0.220 + 0.042 * front_2x + 0.038 * thread_tw
    th_b = 0.330 + 0.048 * front_2x + 0.055 * thread_tw
    th_col = np.stack([th_r, th_g, th_b], axis=-1)

    comp = base_2x * (1.0 - thread_mask[:, :, None] * 0.88) + th_col * (thread_mask[:, :, None] * 0.88)

    # Dark crisp knot dots at intersections
    knot_col = np.array([0.215, 0.168, 0.268], dtype=np.float32)
    comp = comp * (1.0 - knot[:, :, None] * 0.90) + knot_col[None, None, :] * (knot[:, :, None] * 0.90)
    comp = np.clip(comp + knot_hl[:, :, None] * 0.14, 0.0, 1.0)

    out = Image.fromarray((comp * 255).astype(np.uint8), "RGB").resize((S, S), Image.LANCZOS)
    p_out = TEX_DIR / "tights_diamond.png"
    out.save(p_out)
    return p_out


# =============================================================================
# 7. LACE TRIM TEXTURES (1024x512 RGBA — Pale Lavender + Dark Gothic Sheer)
# =============================================================================
def _build_lace_texture(filename, dark_mode=False):
    """1024x512 RGBA ornate gothic scalloped eyelet embroidery lace (2x supersampled!).
    UV contract (#11): u in [0,1] tiles seamlessly (4 scalloped arches per tile),
    v=1 attached top heading (PIL y=0) -> v=0 scalloped picot outer hem (PIL y=H-1).
    Designed with crisp alpha cutouts (0 below scallops & inside eyelet holes, 1 on embroidery/tulle)
    so BOTH alphaTest/MASK (0.45) and BLEND look razor-crisp in Blender EEVEE and Three.js!
    """
    W, H = 1024, 512
    SS = 2
    SW, SH = W * SS, H * SS

    # Compute exact scalloped lower boundary curve y_scallop(u) in [0.76*SH, 0.91*SH]
    n_sc = 4
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    u = xx / SW
    v_img = yy / SH

    # Graceful 4-repeat gothic scallop wave (deep curved lobe + subtle double-bump gothic arch!)
    phase = (u * n_sc) % 1.0
    s_lobe = np.sin(phase * math.pi)
    scallop_y = 0.72 + 0.185 * (s_lobe ** 0.78) + 0.025 * np.sin(phase * math.pi * 3.0) * (s_lobe ** 1.5)

    if dark_mode:
        # Dark gothic sheer indigo-plum lace with raised satin-stitch highlights & muted antique-gold accents
        col_base = np.array([0.245, 0.205, 0.365], dtype=np.float32)
        col_emb = (68, 56, 102, 255)
        col_hi = (118, 102, 162, 255)
        col_sh = (34, 26, 56, 255)
        col_accent = (224, 194, 130, 255)  # delicate antique-gold gothic thread accents!
        tulle_alpha = 0.64
        tulle_thread_col = np.array([0.32, 0.27, 0.46], dtype=np.float32)
    else:
        # Pale pearl-lavender / ivory-lilac Victorian eyelet lace (sweetheart neckline, cuffs, petticoat!)
        col_base = np.array([0.895, 0.855, 0.970], dtype=np.float32)
        col_emb = (232, 222, 250, 255)
        col_hi = (252, 248, 255, 255)
        col_sh = (168, 152, 208, 255)
        col_accent = (244, 236, 255, 255)
        tulle_alpha = 0.78
        tulle_thread_col = np.array([0.96, 0.93, 1.00], dtype=np.float32)

    # Start with fine diamond tulle mesh inside y <= scallop_y
    inside = _smoothstep(scallop_y + 0.006, scallop_y - 0.006, v_img)
    p_net = u * 48.0 + v_img * 24.0
    q_net = u * 48.0 - v_img * 24.0
    net_d = np.minimum(np.abs(p_net - np.round(p_net)), np.abs(q_net - np.round(q_net)))
    net_thread = _smoothstep(0.16, 0.06, net_d)

    rgba = np.zeros((SH, SW, 4), dtype=np.float32)
    for k in range(3):
        rgba[:, :, k] = col_base[k] * (1.0 - net_thread * 0.65) + tulle_thread_col[k] * (net_thread * 0.65)
    # Tulle alpha: solid on mesh threads (0.95), sheer open cells (tulle_alpha) so MASK keeps fine lace solid
    rgba[:, :, 3] = inside * (tulle_alpha + (0.98 - tulle_alpha) * net_thread)

    # Punch crisp decorative eyelet cutout holes inside each scallop motif (true alpha=0 lace eyelets!)
    eyelet_cut = np.zeros((SH, SW), dtype=np.float32)
    for i in range(n_sc):
        uc = (i + 0.5) / n_sc
        # Center large floral eyelet diamond + 2 flanking teardrop eyelets + upper row eyelets!
        holes = [
            (uc, 0.56, 0.024, 0.064),
            (uc - 0.052, 0.62, 0.015, 0.042),
            (uc + 0.052, 0.62, 0.015, 0.042),
            (uc - 0.088, 0.52, 0.011, 0.032),
            (uc + 0.088, 0.52, 0.011, 0.032),
            (uc, 0.30, 0.014, 0.034),
            (uc - 0.062, 0.30, 0.011, 0.028),
            (uc + 0.062, 0.30, 0.011, 0.028),
            ((i + 0.0) / n_sc, 0.44, 0.012, 0.036),
            ((i + 1.0) / n_sc, 0.44, 0.012, 0.036),
        ]
        for hu, hv, ru, rv in holes:
            du = np.minimum(np.abs(u - hu), 1.0 - np.abs(u - hu)) / ru
            dv = (v_img - hv) / rv
            d2 = du * du + dv * dv
            eyelet_cut = np.maximum(eyelet_cut, _smoothstep(1.06, 0.78, np.sqrt(d2)))

    rgba[:, :, 3] *= (1.0 - eyelet_cut)

    # Draw crisp raised embroidery on PIL overlay (heading band, eyelet satin-stitch rims, floral vines, scalloped picot border!)
    ov = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # 1. Solid top attached heading band (y = 0..0.16*SH) with delicate double piping
    draw.rectangle([0, 0, SW, int(SH * 0.155)], fill=col_emb)
    draw.line([(0, int(SH * 0.145)), (SW, int(SH * 0.145))], fill=col_sh, width=10)
    draw.line([(0, int(SH * 0.125)), (SW, int(SH * 0.125))], fill=col_hi, width=6)
    if dark_mode:
        draw.line([(0, int(SH * 0.162)), (SW, int(SH * 0.162))], fill=col_accent, width=4)

    # 2. Raised satin-stitch embroidery borders around every eyelet hole + delicate gothic floral vines
    seg = SW / n_sc
    for i in range(n_sc):
        cx = (i + 0.5) * seg
        # Satin-stitch rings framing each eyelet hole
        ring_specs = [
            (cx, 0.56 * SH, 0.024 * SW, 0.064 * SH, 10),
            (cx - 0.052 * SW, 0.62 * SH, 0.015 * SW, 0.042 * SH, 8),
            (cx + 0.052 * SW, 0.62 * SH, 0.015 * SW, 0.042 * SH, 8),
            (cx - 0.088 * SW, 0.52 * SH, 0.011 * SW, 0.032 * SH, 7),
            (cx + 0.088 * SW, 0.52 * SH, 0.011 * SW, 0.032 * SH, 7),
            (cx, 0.30 * SH, 0.014 * SW, 0.034 * SH, 7),
            (cx - 0.062 * SW, 0.30 * SH, 0.011 * SW, 0.028 * SH, 6),
            (cx + 0.062 * SW, 0.30 * SH, 0.011 * SW, 0.028 * SH, 6),
            # Bordered seam eyelets between scallops (wrapping cleanly at 0 and SW!)
            (i * seg, 0.44 * SH, 0.012 * SW, 0.036 * SH, 7),
            ((i + 1) * seg, 0.44 * SH, 0.012 * SW, 0.036 * SH, 7),
        ]
        for rx_c, ry_c, rrx, rry, w_r in ring_specs:
            draw.ellipse([rx_c - rrx - 4, ry_c - rry - 4, rx_c + rrx + 4, ry_c + rry + 4], outline=col_sh, width=w_r + 4)
            draw.ellipse([rx_c - rrx - 2, ry_c - rry - 2, rx_c + rrx + 2, ry_c + rry + 2], outline=col_emb, width=w_r)
            draw.ellipse([rx_c - rrx, ry_c - rry, rx_c + rrx, ry_c + rry], outline=col_hi, width=max(3, w_r // 2))

        # Delicate gothic trefoil / fleur-de-lis embroidered crest inside lobe bottom
        _draw_four_point_star(draw, cx, 0.785 * SH, 30, 10, col_sh)
        _draw_four_point_star(draw, cx, 0.782 * SH, 26, 8, col_accent if dark_mode else col_hi)

        # Continuous gothic floral embroidery vines sweeping from upper band -> looping into scallop crest!
        for sgn in (-1.0, 1.0):
            vine = []
            for k in range(28):
                t = k / 27.0
                # Smooth closed teardrop-arch embroidery connecting heading band right down into bottom scallop crest!
                vx = cx + sgn * (0.010 + 0.098 * math.sin(t * math.pi * 0.96)) * SW
                vy = (0.155 + 0.625 * t) * SH
                vine.append((vx, vy))
            draw.line(vine, fill=col_sh, width=10)
            draw.line(vine, fill=col_emb, width=7)
            draw.line(vine, fill=col_hi, width=4)

    # 3. Bold raised scalloped satin-stitch outer hem + delicate picot pearl loops along bottom edge!
    sc_pts = []
    for k in range(321):
        uu = k / 320.0
        ph = (uu * n_sc) % 1.0
        sl = math.sin(ph * math.pi)
        sy = (0.72 + 0.185 * (sl ** 0.78) + 0.025 * math.sin(ph * math.pi * 3.0) * (sl ** 1.5)) * SH
        sc_pts.append((uu * SW, sy))
    draw.line([(x, y + 4) for x, y in sc_pts], fill=col_sh, width=24)
    draw.line(sc_pts, fill=col_emb, width=18)
    draw.line([(x, y - 3) for x, y in sc_pts], fill=col_hi, width=8)
    if dark_mode:
        draw.line([(x, y - 10) for x, y in sc_pts], fill=col_accent, width=4)

    # Tiny crisp picot lace pearl dots fringing the entire outer scallop edge!
    for k in range(0, 320, 4):
        px, py = sc_pts[k]
        draw.ellipse([px - 7, py + 7, px + 7, py + 21], fill=col_emb, outline=col_hi, width=2)

    # Composite raised PIL embroidery over tulle+cutout RGBA canvas
    ov_np = np.array(ov, dtype=np.float32) / 255.0
    oa = ov_np[:, :, 3:4]
    # Standard Porter-Duff "over" compositing for straight alpha
    out_a = oa + rgba[:, :, 3:4] * (1.0 - oa)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (ov_np[:, :, :3] * oa + rgba[:, :, :3] * rgba[:, :, 3:4] * (1.0 - oa)) / safe_a
    comp = np.concatenate([np.clip(out_rgb, 0, 1), np.clip(out_a, 0, 1)], axis=-1)

    # Downsample cleanly to 1024x512 RGBA
    out = Image.fromarray((comp * 255).astype(np.uint8), "RGBA").resize((W, H), Image.LANCZOS)
    p_out = TEX_DIR / filename
    out.save(p_out)
    return p_out


def generate_lace_trim_textures():
    p_light = _build_lace_texture("lace_trim.png", dark_mode=False)
    p_dark = _build_lace_texture("lace_dark_trim.png", dark_mode=True)
    return p_light, p_dark


# =============================================================================
# 8. SATIN RIBBON STRIPE TEXTURES (1024x512 RGB — Lavender-Gold & Navy-Lavender-Gold)
# =============================================================================
def _build_ribbon_texture(filename, navy_mode=False):
    """1024x512 crisp woven satin striped ribbon texture.
    UV contract (#9 & #11): u in [0,1] across ribbon width (stripes/piping near u=0.10..0.15 & 0.85..0.90),
    v in [0,1] along length (100% seamless periodic in v!).
    """
    W, H = 1024, 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / (W - 1)   # across width
    v = yy / H         # along length (seamless)

    # Silky lengthwise satin fold luster + fine diagonal satin twill weave
    sheen_v = 0.94 + 0.06 * np.sin(v * 2 * math.pi * 2.0) + 0.03 * np.cos(v * 2 * math.pi * 4.0 + 0.7)
    center_puff = np.exp(-0.5 * ((u - 0.5) / 0.28) ** 2)
    twill = (0.5 * np.sin(xx * 2.0 + yy * 1.4) + 0.5 * np.sin(xx * 0.9 - yy * 3.0)) * 0.015

    if not navy_mode:
        # Gothic Lavender Satin + Crisp Metallic Double Gold Stripes (waist sash, big waist bow, ribbon tails!)
        col_edge = np.array([0.445, 0.365, 0.675], dtype=np.float32)
        col_mid = np.array([0.615, 0.528, 0.845], dtype=np.float32)
        col_hi = np.array([0.745, 0.665, 0.945], dtype=np.float32)
    else:
        # Deep Midnight-Indigo Satin + Pale-Lavender Edge Piping + Fine Antique Gold Pinstripe (hair bows & streamers!)
        col_edge = np.array([0.195, 0.172, 0.345], dtype=np.float32)
        col_mid = np.array([0.295, 0.258, 0.478], dtype=np.float32)
        col_hi = np.array([0.390, 0.345, 0.605], dtype=np.float32)

    rgb = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(3):
        base = col_edge[k] * (1.0 - center_puff * 0.7) + col_mid[k] * (center_puff * 0.7)
        base = base + (col_hi[k] - col_mid[k]) * (center_puff ** 2.5) * 0.75
        rgb[:, :, k] = base * sheen_v + twill

    # Crisp edge piping / gold satin stripes symmetric around u=0.5!
    du_edge = np.minimum(u, 1.0 - u)  # 0 at outer edge -> 0.5 at ribbon center

    if not navy_mode:
        # Main broad metallic gold stripe at du_edge in [0.085, 0.145] + fine inner pinstripe at [0.175, 0.198]
        s_main = _smoothstep(0.080, 0.090, du_edge) * _smoothstep(0.150, 0.140, du_edge)
        s_main_hi = np.exp(-0.5 * ((du_edge - 0.115) / 0.014) ** 2)
        s_thin = _smoothstep(0.172, 0.179, du_edge) * _smoothstep(0.200, 0.193, du_edge)
        # Subtle pale-lavender woven selvedge right at extreme edge (0.00..0.04)
        selv = _smoothstep(0.048, 0.032, du_edge)

        gold_base = np.array([0.92, 0.76, 0.42], dtype=np.float32)
        gold_shine = np.array([1.00, 0.93, 0.68], dtype=np.float32)
        selv_col = np.array([0.84, 0.78, 0.96], dtype=np.float32)

        for k in range(3):
            g_col = (gold_base[k] * (1.0 - s_main_hi * 0.6) + gold_shine[k] * (s_main_hi * 0.6)) * (0.94 + 0.06 * sheen_v)
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - s_main) + g_col * s_main
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - s_thin) + (gold_shine[k] * 0.95) * s_thin
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - selv * 0.55) + selv_col[k] * (selv * 0.55)

        # Tiny embossed dark edge groove framing the gold stripe
        groove = (
            np.exp(-0.5 * ((du_edge - 0.078) / 0.005) ** 2)
            + np.exp(-0.5 * ((du_edge - 0.153) / 0.005) ** 2)
        ) * 0.25
        rgb *= (1.0 - groove[:, :, None])
    else:
        # Pale-lavender piping near edge [0.035, 0.105] + fine crisp antique-gold pinstripe at [0.125, 0.155]!
        p_lav = _smoothstep(0.028, 0.042, du_edge) * _smoothstep(0.112, 0.098, du_edge)
        p_gold = _smoothstep(0.122, 0.130, du_edge) * _smoothstep(0.158, 0.150, du_edge)
        lav_col = np.array([0.74, 0.67, 0.92], dtype=np.float32)
        gold_col = np.array([0.96, 0.84, 0.52], dtype=np.float32)
        for k in range(3):
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - p_lav) + (lav_col[k] * sheen_v) * p_lav
            rgb[:, :, k] = rgb[:, :, k] * (1.0 - p_gold) + (gold_col[k] * sheen_v) * p_gold

    # Subtle stitched edge texture along outer hem
    stitch = _smoothstep(0.018, 0.006, du_edge) * (0.5 + 0.5 * np.sin(v * 2 * math.pi * 32.0)) * 0.12
    rgb = np.clip(rgb + stitch[:, :, None], 0.0, 1.0)

    out = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    p_out = TEX_DIR / filename
    out.save(p_out)
    return p_out


def generate_ribbon_textures():
    p_lav = _build_ribbon_texture("ribbon_stripe.png", navy_mode=False)
    p_navy = _build_ribbon_texture("ribbon_navy_stripe.png", navy_mode=True)
    return p_lav, p_navy


# =============================================================================
# 9. COSMIC TENTACLE TEXTURE (1024x1024 RGB)
# =============================================================================
def generate_tentacle_cosmic_texture():
    """1024x1024 luminous cosmic orchid-to-indigo nebula gradient with glowing starry freckles."""
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / S
    v = 1.0 - yy / (S - 1)  # v=0 base -> v=1 curling tip

    neb = _periodic_fbm(u, v, seed=303, freqs_u=(2, 4, 7, 12), freqs_v=(3, 5, 9, 14))
    # Rich cosmic gradient: deep starry sapphire-violet base -> luminous orchid-lavender mid -> dreamy glowing lilac tip!
    c_base = np.array([0.34, 0.25, 0.66], dtype=np.float32)
    c_mid = np.array([0.66, 0.48, 0.90], dtype=np.float32)
    c_tip = np.array([0.85, 0.74, 0.99], dtype=np.float32)

    t1 = _smoothstep(0.0, 0.55, v)
    t2 = _smoothstep(0.55, 1.0, v)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    for k in range(3):
        col = c_base[k] * (1 - t1) + c_mid[k] * t1
        col = col * (1 - t2) + c_tip[k] * t2
        rgb[:, :, k] = col

    # Luminous translucent dorsal nebula ribbon + cyan-violet bioluminescent shimmer
    dorsal = np.exp(-0.5 * ((u - 0.5) / 0.25) ** 2)
    rgb[:, :, 0] += dorsal * (neb - 0.35) * 0.16
    rgb[:, :, 1] += dorsal * (neb - 0.35) * 0.12
    rgb[:, :, 2] += dorsal * (neb - 0.30) * 0.22
    rgb = np.clip(rgb, 0.0, 1.0)

    # Fine cosmic stardust freckles + delicate tiny glowing 4-point sparkles along tentacle body
    rng = np.random.default_rng(91)
    for _ in range(420):
        sx = int(rng.integers(0, S))
        sy = int(rng.integers(int(S * 0.06), int(S * 0.96)))
        br = float(rng.uniform(0.65, 1.0))
        rgb[sy, sx] = np.clip(rgb[sy, sx] * 0.3 + np.array([br, br * 0.95, 1.0]) * 0.85, 0, 1)
    for _ in range(55):
        sx = float(rng.uniform(24, S - 24))
        sy = float(rng.uniform(S * 0.14, S * 0.92))
        ro = float(rng.uniform(5.0, 11.5))
        col = (1.0, 0.95, 0.76) if rng.random() > 0.45 else (0.86, 0.94, 1.0)
        _draw_star_glow_numpy(rgb, sx, sy, ro, ro * 0.22, col, glow_radius=ro * 0.55, glow_strength=0.28)

    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    p_out = TEX_DIR / "tentacle_cosmic.png"
    out.save(p_out)
    return p_out


def generate_all_textures():
    p_lace, p_lace_dark = generate_lace_trim_textures()
    p_rib, p_rib_navy = generate_ribbon_textures()
    return {
        "eye": str(generate_eye_texture()),
        "hair_strand": str(generate_hair_strand_texture()),
        "skin_shade": str(generate_skin_shade_texture()),
        "skirt_galaxy": str(generate_galaxy_skirt_texture()),
        "corset": str(generate_corset_texture()),
        "tights": str(generate_fishnet_tights_texture()),
        "lace_trim": str(p_lace),
        "lace_dark_trim": str(p_lace_dark),
        "ribbon_stripe": str(p_rib),
        "ribbon_navy_stripe": str(p_rib_navy),
        "tentacle_cosmic": str(generate_tentacle_cosmic_texture()),
    }


if __name__ == "__main__":
    res = generate_all_textures()
    for k, v in res.items():
        sz = Path(v).stat().st_size / 1024.0
        print(f"  {k:20s} -> {v} ({sz:.1f} KB)")
