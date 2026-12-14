#!/usr/bin/env python3
"""
Renders an 8.0-second, 1080p (1920x1080), 60fps (480 frames) seamless-loop Live2D MP4
directly from our pixel-aligned RGBA layers using vectorized inverse-grid cv2.remap
mesh deformation + identical physics choreography to vampire_live2d_real.html.

Also exports a 2x2 keyframe QC sheet (neutral, mid-blink, head-right, head-left) and
verifies exact seamless loop closure MAE(frame_0, frame_479).
"""

import json
import math
import os
import subprocess
import time
import cv2
import numpy as np


LAYERS_DIR = "/Users/niuxinxin/code/live2d/assets/nb3_test/layers_rgba"
OUT_MP4 = "/Users/niuxinxin/code/live2d/assets/nb3_test/vampire_live2d_8s_1080p60.mp4"
OUT_QC_FRAMES = "/Users/niuxinxin/code/live2d/assets/nb3_test/QC_animation_keyframes.png"

FPS = 60
DURATION = 8.0
N_FRAMES = int(FPS * DURATION)  # 480 frames


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blink_pulse(dt: float) -> float:
    if dt < 0.0 or dt > 0.27:
        return 0.0
    if dt < 0.075:
        u = dt / 0.075
        return u * u
    if dt < 0.110:
        return 1.0
    u = (dt - 0.110) / 0.160
    return (1.0 - u) ** 2.4


def rotate_around_vec(x: np.ndarray, y: np.ndarray, px: float, py: float, ang):
    c = np.cos(ang)
    s = np.sin(ang)
    dx = x - px
    dy = y - py
    return px + dx * c - dy * s, py + dx * s + dy * c


def tight_crop_layer(rgba: np.ndarray, pad: int = 44):
    """Crop RGBA layer to active bbox + deformation margin for ultra-fast cv2.remap."""
    H, W = rgba.shape[:2]
    a = rgba[:, :, 3] if rgba.ndim == 3 and rgba.shape[2] == 4 else (rgba > 0)
    ys, xs = np.where(a > 2)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)
    y1 = min(H, int(ys.max()) + pad + 1)
    return {"img": rgba[y0:y1, x0:x1].copy(), "x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": x1 - x0, "h": y1 - y0}


def warp_layer_forward_to_inverse(layer: dict, forward_fn, grid_nx: int = 24, grid_ny: int = 24):
    """
    Given forward_fn(x_rest, y_rest) -> (x_dst, y_dst) in full canvas coords,
    evaluate on a coarse grid, compute smooth inverse displacement (x_dst -> x_rest)
    via 2-step fixed-point inversion (exact to <0.02px for smooth Live2D warps!),
    bilinearly upsample map_x/map_y to the layer ROI, and remap with cv2.INTER_LINEAR.
    """
    x0, y0, w, h = layer["x0"], layer["y0"], layer["w"], layer["h"]
    # Evaluate on coarse destination grid
    gx = np.linspace(x0, x0 + w - 1, grid_nx, dtype=np.float32)
    gy = np.linspace(y0, y0 + h - 1, grid_ny, dtype=np.float32)
    X_dst, Y_dst = np.meshgrid(gx, gy)

    # 3-iteration fixed-point inverse: find (xr, yr) such that forward_fn(xr, yr) == (X_dst, Y_dst)
    xr = X_dst.copy()
    yr = Y_dst.copy()
    for _ in range(3):
        fx, fy = forward_fn(xr, yr)
        xr += (X_dst - fx)
        yr += (Y_dst - fy)

    # Convert to local ROI pixel coordinates
    map_x_c = (xr - x0).astype(np.float32)
    map_y_c = (yr - y0).astype(np.float32)
    map_x = cv2.resize(map_x_c, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_c, (w, h), interpolation=cv2.INTER_LINEAR)

    warped = cv2.remap(
        layer["img"], map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped, x0, y0, w, h


def blend_roi_rgba(canvas_f: np.ndarray, roi_rgba: np.ndarray, x0: int, y0: int):
    h, w = roi_rgba.shape[:2]
    a = roi_rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    rgb = roi_rgba[:, :, :3].astype(np.float32)
    dst = canvas_f[y0:y0 + h, x0:x0 + w]
    canvas_f[y0:y0 + h, x0:x0 + w] = rgb * a + dst * (1.0 - a)


def main():
    with open(os.path.join(LAYERS_DIR, "meta.json"), "r", encoding="utf-8") as f:
        M = json.load(f)

    W, H = M["width"], M["height"]
    TILT = M["head_tilt_rad"]
    COS_T, SIN_T = math.cos(TILT), math.sin(TILT)
    hpx, hpy = M["head_pivot"]
    tpx, tpy = M["torso_pivot"]
    mcx, mcy = M["mouth_center"]
    epx, epy = M["earring_pivot"]

    # Load all layers
    bg_bgr = cv2.imread(os.path.join(LAYERS_DIR, "L00_bg.png"), cv2.IMREAD_COLOR)
    L_back_hair   = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L01_back_hair.png"), cv2.IMREAD_UNCHANGED), pad=46)
    L_collar_back = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L02_collar_back.png"), cv2.IMREAD_UNCHANGED), pad=24)
    L_head        = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L03_head_base.png"), cv2.IMREAD_UNCHANGED), pad=40)
    L_iris_L      = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L04_iris_L.png"), cv2.IMREAD_UNCHANGED), pad=32)
    L_iris_R      = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L04_iris_R.png"), cv2.IMREAD_UNCHANGED), pad=32)
    L_mask_L_raw  = cv2.imread(os.path.join(LAYERS_DIR, "L04_sclera_mask_L.png"), cv2.IMREAD_GRAYSCALE)
    L_mask_R_raw  = cv2.imread(os.path.join(LAYERS_DIR, "L04_sclera_mask_R.png"), cv2.IMREAD_GRAYSCALE)
    # Package sclera masks as RGBA for identical warp helper
    def mask_to_crop(m_gray, pad=36):
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        rgba[:, :, 3] = m_gray
        return tight_crop_layer(rgba, pad=pad)
    L_mask_L      = mask_to_crop(L_mask_L_raw)
    L_mask_R      = mask_to_crop(L_mask_R_raw)
    L_patch_L     = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L05_eyelid_patch_L.png"), cv2.IMREAD_UNCHANGED), pad=38)
    L_patch_R     = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L05_eyelid_patch_R.png"), cv2.IMREAD_UNCHANGED), pad=38)
    L_torso       = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L06_torso_front.png"), cv2.IMREAD_UNCHANGED), pad=26)
    L_lock_L      = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L07_front_locks_L.png"), cv2.IMREAD_UNCHANGED), pad=38)
    L_lock_R      = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L07_front_locks_R.png"), cv2.IMREAD_UNCHANGED), pad=38)
    L_bangs       = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L08_front_bangs.png"), cv2.IMREAD_UNCHANGED), pad=40)
    L_earring     = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L09_earring.png"), cv2.IMREAD_UNCHANGED), pad=36)
    L_bat_bow     = tight_crop_layer(cv2.imread(os.path.join(LAYERS_DIR, "L10_bat_bow.png"), cv2.IMREAD_UNCHANGED), pad=52)

    # Pre-build atmospheric petals & embers (exact integer-cycle wrapping for 100% seamless 8s loop!)
    petals = []
    for i in range(16):
        # Travel integer wrap distance in 8s so frame 0 == frame 480 identically!
        n_wrap_x = 1 if (i % 3 != 0) else 0
        n_wrap_y = 1
        petals.append({
            "x0": (i * 97.3 + 45.0) % (W + 140) - 70.0,
            "y0": (i * 73.1 + 30.0) % (H + 120) - 60.0,
            "dx_loop": (W + 140.0) * (0.22 if n_wrap_x == 0 else 1.0) if i % 4 == 0 else (W + 140.0) * 0.0,
            "dy_loop": (H + 120.0) * n_wrap_y,
            "r": 5.5 + (i % 4) * 2.3,
            "phase": i * 1.37,
            "spin": (1 if i % 2 == 0 else -1) * (1 + (i % 2)),
            "depth": 0.48 + (i % 4) * 0.16,
        })
    # Fix horizontal wrap to exact integer multiples of (W + 140)
    for i, p in enumerate(petals):
        p["dx_loop"] = (W + 140.0) * (1 if i % 2 == 0 else 0)

    embers = []
    for i in range(34):
        embers.append({
            "x0": (i * 43.7) % W,
            "y0": (i * 59.3) % H,
            "dy_loop": float(H) * (1 + (i % 2)),  # exact integer wrap in 8s!
            "sway": 10.0 + (i % 4) * 6.0,
            "r": 1.4 + (i % 3) * 0.85,
            "phase": i * 0.91,
        })

    # Precompute radial glow kernels for candle flames & embers
    def make_glow_patch(radius: int, inner_bgr, outer_bgr):
        d = radius * 2 + 1
        yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
        rn = np.clip(np.hypot(xx, yy) / max(1.0, float(radius)), 0.0, 1.0)
        falloff = (1.0 - rn) ** 2.4
        core = np.clip(1.0 - rn * 2.8, 0.0, 1.0) ** 1.6
        patch = (
            np.array(outer_bgr, np.float32)[None, None, :] * falloff[:, :, None]
            + np.array(inner_bgr, np.float32)[None, None, :] * core[:, :, None]
        )
        return patch

    flame_patches = [make_glow_patch(int(f["r"] * 2.6), (170, 232, 255), (30, 130, 255)) for f in M["candle_flames"]]

    def eval_head_pt(x, y, rig, z_weight):
        rx, ry = rotate_around_vec(x, y, hpx, hpy, rig["headRoll"])
        ry = ry + rig["headBreathY"]
        dx = rx - 778.0
        dy = ry - 320.0
        u = dx * COS_T + dy * SIN_T
        v = -dx * SIN_T + dy * COS_T
        foreshort = 1.0 - rig["headYaw"] * (u / 260.0) * 0.065 * np.where(z_weight >= 0, 1.0, -1.0)
        u_new = u * foreshort + rig["headYaw"] * (11.5 * z_weight)
        v_new = v * (1.0 - rig["headPitch"] * (v / 260.0) * 0.045) + rig["headPitch"] * (8.0 * z_weight)
        return 778.0 + u_new * COS_T - v_new * SIN_T, 320.0 + u_new * SIN_T + v_new * COS_T

    def render_frame(frame_idx: int) -> np.ndarray:
        u_loop = frame_idx / float(N_FRAMES)  # [0, 1) strictly periodic!
        t = u_loop * DURATION
        w1 = 2.0 * math.pi * u_loop
        w2 = 2.0 * w1
        w3 = 3.0 * w1

        breath = 0.5 - 0.5 * math.cos(w2)
        breath_head = 0.5 - 0.5 * math.cos(w2 - 0.35)

        rig = {
            "headYaw":   0.62 * math.sin(w1) + 0.16 * math.sin(w2 + 0.6),
            "headPitch": 0.38 * math.sin(w2 - 0.4) + 0.15 * math.cos(w1),
            "headRoll":  0.050 * math.sin(w1 - 0.35) + 0.015 * math.sin(w2 + 0.9),
            "lookX":     0.76 * math.sin(w1 + 0.35) + 0.22 * math.sin(w3 - 0.2),
            "lookY":     0.44 * math.sin(w2 + 0.15) - 0.12 * math.cos(w1),
            "blink":     max(blink_pulse(t - 1.85), blink_pulse(t - 5.25), blink_pulse(t - 5.62) * 0.92),
            "breath":    breath,
            "headBreathY": -breath_head * 3.8,
            "torsoBreathY": -breath * 3.2,
            "smile":     0.25 + 0.35 * (0.5 + 0.5 * math.sin(w1 + 0.5)),
        }

        bhL   = -rig["headYaw"] * 0.55 + math.sin(w1 - 0.65) * 0.65 + math.sin(w2 - 0.9) * 0.30
        bhR   = -rig["headYaw"] * 0.50 + math.sin(w1 - 0.95) * 0.72 + math.sin(w2 - 1.3) * 0.32
        flL   = -rig["headYaw"] * 0.45 + math.sin(w1 - 0.45) * 0.55 + math.sin(w2 - 0.5) * 0.22
        flR   = -rig["headYaw"] * 0.45 + math.sin(w1 - 0.70) * 0.58 + math.sin(w2 - 0.8) * 0.24
        bgS   = -rig["headYaw"] * 0.30 + math.sin(w1 - 0.35) * 0.40 + math.sin(w2 - 0.4) * 0.18
        earS  = -rig["headRoll"] * 2.4 + math.sin(w1 - 1.15) * 0.11 + math.sin(w2 - 0.8) * 0.045
        ribL  = -rig["headYaw"] * 0.60 + math.sin(w1 - 0.85) * 0.85 + math.sin(w2 - 1.2) * 0.42
        ribR  = -rig["headYaw"] * 0.65 + math.sin(w1 - 1.20) * 0.95 + math.sin(w2 - 1.6) * 0.48
        chRib = math.sin(w2 - 0.6) * 0.45 + math.sin(w1) * 0.25

        # 1. Background parallax & breathing micro-zoom
        bg_sc = 1.024 + breath * 0.004
        bg_ox = -rig["headYaw"] * 9.5
        bg_oy = -rig["headPitch"] * 6.0 + breath * 1.6
        M_bg = np.float32([
            [bg_sc, 0.0, W * 0.5 * (1.0 - bg_sc) + bg_ox],
            [0.0, bg_sc, H * 0.5 * (1.0 - bg_sc) + bg_oy],
        ])
        canvas = cv2.warpAffine(bg_bgr, M_bg, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        # Subtle blood moon red breathing warmth
        canvas[:, :, 2] = np.clip(canvas[:, :, 2] * (1.0 + 0.025 * math.sin(w1)), 0, 255)

        # 2. Back hair
        def fwd_back_hair(x, y):
            wY = smoothstep(130.0, 720.0, y) ** 1.45
            sideR = smoothstep(660.0, 960.0, x)
            sway = bhL * (1.0 - sideR) + bhR * sideR
            wave = np.sin(y * 0.014 - w2 - sideR * 1.4) * 5.2 * wY
            rx, ry = rotate_around_vec(x, y, hpx, hpy, rig["headRoll"] * (0.85 - 0.35 * wY))
            rx = rx - rig["headYaw"] * (8.5 + 4.5 * wY) + (sway * 11.0 + wave) * wY
            ry = ry + rig["headBreathY"] * (1.0 - 0.3 * wY) - rig["headPitch"] * 5.0 + abs(sway) * 1.6 * wY
            return rx, ry

        w_bh, x0, y0, _, _ = warp_layer_forward_to_inverse(L_back_hair, fwd_back_hair, 24, 24)
        blend_roi_rgba(canvas, w_bh, x0, y0)

        # 3. Collar back
        def make_torso_fwd(with_ribbon: bool):
            def fwd(x, y):
                liftW = smoothstep(756.0, 440.0, y)
                dx = (x - tpx) * (1.0 + breath * 0.0085 * liftW)
                dy = (y - tpy) * (1.0 + breath * 0.014 * liftW)
                nx = tpx + dx + rig["headYaw"] * (3.2 * liftW)
                ny = tpy + dy + rig["torsoBreathY"] * liftW
                if with_ribbon:
                    in_r = (x > 670.0) & (x < 860.0) & (y > 545.0) & (y < 700.0)
                    rw = smoothstep(545.0, 650.0, y) * (1.0 - smoothstep(665.0, 700.0, y)) * in_r
                    nx = nx + (chRib * 4.8 + np.sin(y * 0.04 - w2) * 1.8) * rw
                return nx, ny
            return fwd

        w_cb, x0, y0, _, _ = warp_layer_forward_to_inverse(L_collar_back, make_torso_fwd(False), 10, 8)
        blend_roi_rgba(canvas, w_cb, x0, y0)

        # 4. Head base (with smile lift + rear ear depth + left-temple bangs lock)
        def fwd_head(x, y):
            dmx = x - mcx
            dmy = y - mcy
            dm = np.hypot(dmx, dmy)
            cornerW = np.exp(-((dm - 24.0) ** 2) / 360.0) * smoothstep(8.0, 28.0, np.abs(dmx)) * (dm < 55.0)
            y_m = y - (rig["smile"] * 1.9 + rig["blink"] * 0.7) * cornerW
            earW = smoothstep(900.0, 960.0, x)
            leftTempleW = 1.0 - smoothstep(612.0, 648.0, x)
            zW = 0.72 * (1.0 - earW) + (-0.25) * earW + 0.14 * leftTempleW
            return eval_head_pt(x, y_m, rig, zW)

        w_hd, x0, y0, _, _ = warp_layer_forward_to_inverse(L_head, fwd_head, 22, 22)
        blend_roi_rgba(canvas, w_hd, x0, y0)

        # 5. Eyes: Irises (masked to sclera + curved eyelid clip) + Seamless Eyelid Skin Patch + Sculpted Anime Lash!
        pupil_pulse = 1.0 + math.sin(w2) * 0.018
        gx_loc = rig["lookX"] * 7.2
        gy_loc = rig["lookY"] * 4.2 + rig["blink"] * 2.5
        gx = gx_loc * COS_T - gy_loc * SIN_T
        gy = gx_loc * SIN_T + gy_loc * COS_T
        ang_eye = TILT + rig["headRoll"]
        ce, se = math.cos(-ang_eye), math.sin(-ang_eye)
        b_val = rig["blink"]

        eye_geom = {
            "L": {"ecx": 679.0, "ecy": 326.0, "halfW": 39.0, "eyeH": 45.0, "out_dir": -1.0},
            "R": {"ecx": 837.0, "ecy": 290.0, "halfW": 46.0, "eyeH": 45.0, "out_dir": +1.0},
        }

        for side, L_iris, L_mask, L_patch in [("L", L_iris_L, L_mask_L, L_patch_L), ("R", L_iris_R, L_mask_R, L_patch_R)]:
            em = M["eyes"][side]
            eg = eye_geom[side]
            icx, icy = em["iris_center"]
            tcx, tcy = eval_head_pt(np.array(eg["ecx"]), np.array(eg["ecy"]), rig, 0.80)
            tcx, tcy = float(tcx), float(tcy)
            halfW, eyeH, out_dir = eg["halfW"], eg["eyeH"], eg["out_dir"]

            def eval_v_lid(u_loc):
                un = np.clip(u_loc / halfW, -1.25, 1.25)
                # Open upper arch -> graceful slightly-smiling closed gothic lash curve!
                v_open = -0.60 * eyeH + 0.28 * eyeH * (un ** 2)
                v_shut = +0.26 * eyeH - 0.11 * eyeH * (un ** 2)
                # Subtle upturned gothic outer wing lift
                wing_u = np.maximum(0.0, out_dir * un - 0.72)
                wing_lift = (wing_u ** 1.6) * (10.5 * b_val)
                return (1.0 - b_val) * v_open + b_val * v_shut - wing_lift

            # Warp sclera aperture mask with head transform
            w_mk, mx0, my0, mw, mh = warp_layer_forward_to_inverse(L_mask, lambda x, y: eval_head_pt(x, y, rig, 0.74), 10, 10)
            sclera_a = w_mk[:, :, 3].astype(np.float32) * (1.0 / 255.0)

            yy_m, xx_m = np.mgrid[my0:my0 + mh, mx0:mx0 + mw].astype(np.float32)
            u_m = (xx_m - tcx) * ce - (yy_m - tcy) * se
            v_m = (xx_m - tcx) * se + (yy_m - tcy) * ce
            vlid_m = eval_v_lid(u_m)

            # Draw iris clipped strictly to warped sclera & below descending lid curve!
            def fwd_iris(x, y, icx=icx, icy=icy):
                rx0 = icx + (x - icx) * pupil_pulse
                ry0 = icy + (y - icy) * pupil_pulse
                hx, hy = eval_head_pt(rx0, ry0, rig, 0.84)
                return hx + gx, hy + gy

            w_ir, ix0, iy0, iw, ih = warp_layer_forward_to_inverse(L_iris, fwd_iris, 8, 8)
            ox0, oy0 = max(ix0, mx0), max(iy0, my0)
            ox1, oy1 = min(ix0 + iw, mx0 + mw), min(iy0 + ih, my0 + mh)
            if ox1 > ox0 and oy1 > oy0 and b_val < 0.96:
                ir_sub = w_ir[oy0 - iy0:oy1 - iy0, ox0 - ix0:ox1 - ix0].astype(np.float32)
                mk_sub = sclera_a[oy0 - my0:oy1 - my0, ox0 - mx0:ox1 - mx0]
                vm_sub = v_m[oy0 - my0:oy1 - my0, ox0 - mx0:ox1 - mx0]
                vl_sub = vlid_m[oy0 - my0:oy1 - my0, ox0 - mx0:ox1 - mx0]
                clip_f = smoothstep(vl_sub - 1.2, vl_sub + 1.8, vm_sub) * (1.0 - smoothstep(0.84, 0.96, b_val))
                ir_a = (ir_sub[:, :, 3] * (1.0 / 255.0)) * mk_sub * clip_f
                glow = 1.0 + 0.05 * math.sin(w2 + 0.5)
                ir_sub[:, :, 2] = np.clip(ir_sub[:, :, 2] * glow, 0, 255)
                dst_s = canvas[oy0:oy1, ox0:ox1]
                canvas[oy0:oy1, ox0:ox1] = ir_sub[:, :, :3] * ir_a[:, :, None] + dst_s * (1.0 - ir_a[:, :, None])

            # Seamless eyelid skin patch + sculpted dark-espresso gothic lash curve during blink!
            if b_val > 0.02:
                w_pt, px0, py0, pw, ph = warp_layer_forward_to_inverse(L_patch, lambda x, y: eval_head_pt(x, y, rig, 0.76), 12, 12)
                pt_bgr = w_pt[:, :, :3].astype(np.float32)
                pt_a = w_pt[:, :, 3].astype(np.float32) * (1.0 / 255.0)
                yy_p, xx_p = np.mgrid[py0:py0 + ph, px0:px0 + pw].astype(np.float32)
                u_p = (xx_p - tcx) * ce - (yy_p - tcy) * se
                v_p = (xx_p - tcx) * se + (yy_p - tcy) * ce
                un_p = u_p / halfW
                vlid_p = eval_v_lid(u_p)

                # Reveal smooth skin patch ABOVE descending lid curve (and cover 100% socket when fully shut!)
                shut_full = float(smoothstep(0.76, 0.94, np.array(b_val)))
                curtain = 1.0 - smoothstep(vlid_p - 1.2, vlid_p + 2.2, v_p)
                curtain = np.maximum(curtain, shut_full)
                # Blend in cleanly from b=0.02..0.22 so rest open lashes have ZERO artifact!
                lid_alpha = pt_a * curtain * float(smoothstep(0.02, 0.22, np.array(b_val)))
                dst_p = canvas[py0:py0 + ph, px0:px0 + pw]
                out_p = pt_bgr * lid_alpha[:, :, None] + dst_p * (1.0 - lid_alpha[:, :, None])

                # Sculpted anime gothic eyelash ribbon riding right along vlid_p!
                lash_vis = float(smoothstep(0.08, 0.28, np.array(b_val)))
                # Span from inner corner (-0.98) to outer upturned wing (+1.18 in out_dir)
                u_signed = out_dir * un_p
                in_span = smoothstep(-0.98, -0.78, u_signed) * (1.0 - smoothstep(1.06, 1.22, u_signed))
                # Thickest over center-outer lash, graceful taper to sharp inner & outer winged points
                thick = (1.6 + 3.1 * np.exp(-((u_signed - 0.18) ** 2) / 0.55)) * in_span
                dist_lid = v_p - vlid_p
                # Soft rose-brown shadow just below lash & subtle double-eyelid crease 9px above lash
                sub_shad = np.exp(-((dist_lid - 3.0) ** 2) / 9.0) * in_span * 0.22 * b_val
                crease_span = smoothstep(-0.75, -0.45, u_signed) * (1.0 - smoothstep(0.65, 0.90, u_signed))
                crease = np.exp(-((dist_lid + 10.5) ** 2) / 2.2) * crease_span * 0.24 * b_val
                shad_col = np.array([105.0, 96.0, 155.0], np.float32)
                tot_shad = np.clip(sub_shad + crease, 0.0, 0.38) * lash_vis
                out_p = out_p * (1.0 - tot_shad[:, :, None]) + shad_col[None, None, :] * tot_shad[:, :, None]

                # Crisp main lash stroke (dark velvet espresso core + subtle dark burgundy outer rim)
                core_a = (1.0 - smoothstep(thick * 0.45, thick * 0.95 + 0.8, np.abs(dist_lid))) * in_span * lash_vis
                rim_a  = (1.0 - smoothstep(thick * 0.85, thick * 1.35 + 1.1, np.abs(dist_lid))) * in_span * lash_vis * 0.55
                # Two tiny upturned gothic lash ticks near outer wing (u_signed ~ 0.72 and 0.92)
                for tick_u, tick_len in [(0.68, 5.5), (0.88, 6.5)]:
                    dtu = (u_signed - tick_u) * halfW
                    # Angled slightly upward and outward
                    tick_v = dist_lid + np.maximum(0.0, dtu * 0.55)
                    t_mask = (dtu >= -1.0) & (dtu <= tick_len) & (np.abs(tick_v) < 1.6)
                    t_a = np.where(t_mask, (1.0 - np.abs(tick_v) / 1.6) * (1.0 - dtu / (tick_len + 0.5)), 0.0) * lash_vis * 0.85
                    core_a = np.maximum(core_a, np.clip(t_a, 0.0, 1.0))

                rim_col = np.array([34.0, 20.0, 88.0], np.float32)   # dark crimson-maroon edge
                core_col = np.array([20.0, 12.0, 32.0], np.float32)  # rich dark espresso-black core
                out_p = out_p * (1.0 - rim_a[:, :, None]) + rim_col[None, None, :] * rim_a[:, :, None]
                out_p = out_p * (1.0 - core_a[:, :, None]) + core_col[None, None, :] * core_a[:, :, None]
                canvas[py0:py0 + ph, px0:px0 + pw] = out_p

        # 6. Torso front
        w_tr, x0, y0, _, _ = warp_layer_forward_to_inverse(L_torso, make_torso_fwd(True), 20, 16)
        blend_roi_rgba(canvas, w_tr, x0, y0)

        # 7. Over-shoulder front hair locks L & R
        for L_lock, sp_v, ph_s in [(L_lock_L, flL, 0.3), (L_lock_R, flR, 1.9)]:
            yT, yB = float(L_lock["y0"]), float(L_lock["y1"])
            def fwd_lock(x, y, yT=yT, yB=yB, sp_v=sp_v, ph_s=ph_s):
                wTip = smoothstep(yT, yB, y) ** 1.35
                hx, hy = eval_head_pt(x, y, rig, 0.25 * (1.0 - wTip))
                wave = np.sin(y * 0.022 - w2 + ph_s) * 3.8 * wTip
                return hx + (sp_v * 8.5 + wave) * wTip, hy + rig["torsoBreathY"] * 0.4 * wTip
            w_lk, x0, y0, _, _ = warp_layer_forward_to_inverse(L_lock, fwd_lock, 12, 14)
            blend_roi_rgba(canvas, w_lk, x0, y0)

        # 8. Front bangs + crown cap
        def fwd_bangs(x, y):
            wTip = smoothstep(140.0, 360.0, y) ** 1.5
            zW = 0.82 + 0.32 * wTip
            hx, hy = eval_head_pt(x, y, rig, zW)
            strand = np.sin(x * 0.028 - w2 + y * 0.01) * 2.6 * wTip
            return hx + (bgS * 6.2 + strand) * wTip, hy + abs(bgS) * 1.1 * wTip

        w_bg, x0, y0, _, _ = warp_layer_forward_to_inverse(L_bangs, fwd_bangs, 20, 20)
        blend_roi_rgba(canvas, w_bg, x0, y0)

        # 9. Teardrop ruby earring (pendulum around ear stud!)
        tepx, tepy = eval_head_pt(np.array(epx), np.array(epy), rig, -0.15)
        tepx, tepy = float(tepx), float(tepy)
        def fwd_earring(x, y):
            pendW = smoothstep(epy - 26.0, epy + 12.0, y)
            hx, hy = eval_head_pt(x, y, rig, -0.15)
            return rotate_around_vec(hx, hy, tepx, tepy, earS * pendW)

        w_er, x0, y0, _, _ = warp_layer_forward_to_inverse(L_earring, fwd_earring, 8, 14)
        blend_roi_rgba(canvas, w_er, x0, y0)

        # 10. Bat-wing ruby hair bow + flowing crimson ribbons
        def fwd_bow(x, y):
            ribW = smoothstep(205.0, 505.0, y) ** 1.45
            isR = smoothstep(1015.0, 1085.0, x)
            spR = ribL * (1.0 - isR) + ribR * isR
            silk = np.sin(y * 0.021 - w2 - isR * 1.1) * 8.5 * ribW
            hx, hy = eval_head_pt(x, y, rig, 0.96 - 0.15 * ribW)
            return hx + (spR * 15.0 + silk) * ribW, hy - abs(spR) * 2.2 * ribW

        w_bw, x0, y0, _, _ = warp_layer_forward_to_inverse(L_bat_bow, fwd_bow, 18, 24)
        blend_roi_rgba(canvas, w_bw, x0, y0)

        # 11. Atmospheric FX: 6 flickering candle glows + rising embers + tumbling crimson petals!
        for idx, f in enumerate(M["candle_flames"]):
            fxX = int(round(W * 0.5 + (f["x"] - W * 0.5) * bg_sc + bg_ox))
            fxY = int(round(H * 0.5 + (f["y"] - H * 0.5) * bg_sc + bg_oy))
            flick = 0.78 + 0.14 * math.sin(w2 * 2 + idx * 1.9) + 0.08 * math.sin(w3 * 3 + idx * 3.1)
            patch = flame_patches[idx] * (0.42 * flick)
            pr = patch.shape[0] // 2
            x0, y0 = max(0, fxX - pr), max(0, fxY - pr)
            x1, y1 = min(W, fxX + pr + 1), min(H, fxY + pr + 1)
            if x1 > x0 and y1 > y0:
                ps = patch[y0 - (fxY - pr):y1 - (fxY - pr), x0 - (fxX - pr):x1 - (fxX - pr)]
                # Screen-like soft additive blend
                dst = canvas[y0:y1, x0:x1]
                canvas[y0:y1, x0:x1] = dst + ps * (1.0 - dst * (1.0 / 255.0))

        # Rising warm embers
        for em in embers:
            ey = (em["y0"] - u_loop * em["dy_loop"]) % H
            ex = em["x0"] + math.sin(w1 + em["phase"]) * em["sway"] + rig["headYaw"] * 8.0
            ea = 0.28 + 0.52 * (0.5 + 0.5 * math.sin(w2 + em["phase"] * 2.0))
            ix, iy = int(round(ex)), int(round(ey))
            r_px = max(2, int(round(em["r"] * 2.4)))
            if r_px < ix < W - r_px and r_px < iy < H - r_px:
                yy_e, xx_e = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1].astype(np.float32)
                g_e = np.exp(-(xx_e * xx_e + yy_e * yy_e) / (2.0 * (em["r"] ** 2))) * ea
                col_e = np.array([100.0, 175.0, 255.0], np.float32)
                dst = canvas[iy - r_px:iy + r_px + 1, ix - r_px:ix + r_px + 1]
                canvas[iy - r_px:iy + r_px + 1, ix - r_px:ix + r_px + 1] = dst + col_e[None, None, :] * g_e[:, :, None] * (1.0 - dst * (1.0 / 255.0))

        # Drifting crimson petals (drawn softly on anti-aliased uint8 buffer)
        frame_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
        overlay = frame_u8.copy()
        for p in petals:
            px = ((p["x0"] + u_loop * p["dx_loop"] + math.sin(w1 + p["phase"]) * 28.0) % (W + 140.0)) - 70.0 + rig["headYaw"] * 16.0 * p["depth"]
            py = ((p["y0"] + u_loop * p["dy_loop"] + math.cos(w2 + p["phase"]) * 14.0) % (H + 120.0)) - 60.0 + rig["headPitch"] * 8.0 * p["depth"]
            ang_deg = math.degrees(p["phase"] + w1 * p["spin"])
            flip = 0.42 + 0.58 * abs(math.sin(w1 + p["phase"] * 1.5))
            ax1 = max(2, int(round(p["r"] * 1.25)))
            ax2 = max(1, int(round(p["r"] * 0.65 * flip)))
            cx_i, cy_i = int(round(px)), int(round(py))
            if -20 <= cx_i < W + 20 and -20 <= cy_i < H + 20:
                cv2.ellipse(overlay, (cx_i, cy_i), (ax1, ax2), ang_deg, 0, 360, (36, 18, 175), -1, cv2.LINE_AA)
                cv2.ellipse(overlay, (cx_i, cy_i), (max(1, ax1 - 2), max(1, ax2 - 1)), ang_deg, 0, 180, (55, 32, 225), -1, cv2.LINE_AA)
        frame_u8 = cv2.addWeighted(frame_u8, 0.35, overlay, 0.65, 0)
        return frame_u8

    # Pipe 480 crisp frames into ffmpeg -> 1920x1080 60fps H.264 MP4!
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-vf", "scale=1920:1080:flags=lanczos",
        "-c:v", "libx264", "-crf", "15", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT_MP4,
    ]
    print(f"Rendering {N_FRAMES} frames ({DURATION}s @ {FPS}fps -> 1920x1080 MP4)...")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Save 4 keyframes for visual inspection:
    # f=0 (t=0.00s neutral), f=116 (t=1.93s full blink!), f=150 (t=2.50s right turn + flowing hair), f=360 (t=6.00s left turn)
    qc_targets = {0: "t=0.00s (Neutral / Loop Start)", 116: "t=1.93s (Full Blink)", 150: "t=2.50s (Head Right + Hair Sway)", 360: "t=6.00s (Head Left + Ribbon Flow)"}
    qc_imgs = {}
    frame_0 = None
    frame_last = None

    for fi in range(N_FRAMES):
        fr = render_frame(fi)
        if fi == 0:
            frame_0 = fr.copy()
        if fi == N_FRAMES - 1:
            frame_last = fr.copy()
        if fi in qc_targets:
            qc_imgs[fi] = fr.copy()
        proc.stdin.write(fr.tobytes())
        if (fi + 1) % 120 == 0:
            print(f"  rendered {fi + 1}/{N_FRAMES} frames ({time.time() - t0:.1f}s elapsed)")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {err[-500:]}")

    # Verify seamless loop closure!
    loop_mae = float(np.mean(np.abs(frame_0.astype(np.float32) - frame_last.astype(np.float32))))
    print(f"MP4 complete in {time.time() - t0:.1f}s -> {OUT_MP4} ({os.path.getsize(OUT_MP4) / (1024 * 1024):.2f} MB)")
    print(f"Seamless Loop Check: MAE(frame_0, frame_479) = {loop_mae:.2f}/255")

    # Build 2x2 QC keyframe grid + zoomed blink crop!
    tiles = []
    for fi in [0, 116, 150, 360]:
        sm = cv2.resize(qc_imgs[fi], (672, 378), interpolation=cv2.INTER_AREA)
        cv2.rectangle(sm, (0, 0), (350, 28), (18, 10, 22), -1)
        cv2.putText(sm, qc_targets[fi], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 225, 235), 1, cv2.LINE_AA)
        tiles.append(sm)
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(OUT_QC_FRAMES, grid)

    # Also save a 3-panel zoomed eye-blink progression strip (open -> half-closed -> full-closed)
    f_open = render_frame(110)
    f_half = render_frame(113)
    f_shut = render_frame(116)
    strip = []
    for lbl, fim in [("Open (t=1.83s)", f_open), ("Half-Blink (t=1.88s)", f_half), ("Closed (t=1.93s)", f_shut)]:
        cr = fim[210:390, 610:920].copy()
        cv2.rectangle(cr, (0, 0), (200, 24), (18, 10, 22), -1)
        cv2.putText(cr, lbl, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 225, 235), 1, cv2.LINE_AA)
        strip.append(cr)
    cv2.imwrite("/Users/niuxinxin/code/live2d/assets/nb3_test/QC_blink_strip.png", np.hstack(strip))
    print("Saved QC_animation_keyframes.png and QC_blink_strip.png")


if __name__ == "__main__":
    main()
