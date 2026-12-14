#!/usr/bin/env python3
"""
Same-canvas (1344x756) pixel-aligned Live2D layer extractor for the Gothic Vampire artwork (v2).
Fixes all visual QC findings:
  1. Collar back vs torso front split strictly respects neck skin vs crimson ribbon/brooch (zero neck-over-brooch).
  2. Surgical iris & sclera extraction strictly excludes pale pink cheek blush & lower lashes, preserving exact
     eyelash outlines, mole, and tilted oval crimson irises with specular highlights.
  3. Clean front-bangs extraction removes any chin-edge alignment ghosting while preserving wispy bangs + crown.
  4. Full continuous over-shoulder front hair locks (left & right) cleanly separated above torso_front.
  5. Exact 6 candle flame tip detection (3 left candelabra + 3 inner candelabra).
"""

import json
import math
import os
import cv2
import numpy as np


BASE_DIR = "/Users/niuxinxin/code/live2d/assets/nb3_test"
RAW_DIR = os.path.join(BASE_DIR, "raw_layers")
OUT_DIR = os.path.join(BASE_DIR, "layers_rgba")
os.makedirs(OUT_DIR, exist_ok=True)


def shift_image(img: np.ndarray, dx: float, dy: float, border_val=(0, 255, 0)) -> np.ndarray:
    if abs(dx) < 0.02 and abs(dy) < 0.02:
        return img.copy()
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        img, M, (img.shape[1], img.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def chroma_unmix_rgba(bgr: np.ndarray, e_low: float = 10.0, e_high: float = 232.0, despill_strength: float = 1.0) -> np.ndarray:
    """Closed-form #00FF00 unmixing for artwork with zero natural green excess."""
    f = bgr.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    max_rb = np.maximum(r, b)
    g_exc = g - max_rb

    alpha = 1.0 - np.clip((g_exc - e_low) / (e_high - e_low), 0.0, 1.0)
    bg_sure = (g > 210.0) & (r < 55.0) & (b < 55.0) & (g_exc > 165.0)
    alpha[bg_sure] = 0.0
    alpha[g_exc <= 4.0] = 1.0

    a_safe = np.maximum(alpha, 0.08)
    semi = (alpha > 0.01) & (alpha < 0.995)
    fr, fg, fb = r.copy(), g.copy(), b.copy()

    g_clean = (g - (1.0 - alpha) * 255.0) / a_safe
    r_clean = r / a_safe
    b_clean = b / a_safe
    max_rb_clean = np.maximum(r_clean, b_clean)
    g_clean = np.minimum(g_clean, max_rb_clean)

    unmix_w = np.clip((alpha - 0.04) / 0.25, 0.0, 1.0)
    fr = np.where(semi, np.clip(r_clean * unmix_w + r * (1.0 - unmix_w), 0, 255), fr)
    fb = np.where(semi, np.clip(b_clean * unmix_w + b * (1.0 - unmix_w), 0, 255), fb)
    fg = np.where(semi, np.clip(g_clean, 0, 255), fg)

    near_edge = cv2.dilate((alpha < 0.85).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if despill_strength > 0:
        cap = np.maximum(fr, fb)
        fg = np.where(near_edge & (fg > cap), fg * (1.0 - despill_strength) + cap * despill_strength, fg)

    low_a = (alpha > 0.0) & (alpha < 0.35)
    solid = alpha >= 0.70
    if np.any(low_a) and np.any(solid):
        src_rgb = np.stack([fb, fg, fr], axis=2)
        mask_u8 = solid.astype(np.uint8)
        prop_rgb = src_rgb * mask_u8[:, :, None]
        prop_w = mask_u8.astype(np.float32)
        for _ in range(5):
            k_rgb = cv2.GaussianBlur(prop_rgb, (5, 5), 1.2)
            k_w = cv2.GaussianBlur(prop_w, (5, 5), 1.2)
            valid = k_w > 1e-4
            fill = np.zeros_like(prop_rgb)
            fill[valid] = k_rgb[valid] / k_w[valid, None]
            take = (prop_w < 0.5) & valid
            prop_rgb[take] = fill[take]
            prop_w[take] = 1.0
        blend = np.clip((0.35 - alpha) / 0.35, 0.0, 1.0) * low_a
        fb = fb * (1.0 - blend) + prop_rgb[:, :, 0] * blend
        fg = fg * (1.0 - blend) + prop_rgb[:, :, 1] * blend
        fr = fr * (1.0 - blend) + prop_rgb[:, :, 2] * blend

    alpha[alpha < 0.03] = 0.0
    zero = alpha == 0.0
    fb[zero] = fg[zero] = fr[zero] = 0.0

    return np.dstack([
        np.clip(fb, 0, 255).astype(np.uint8),
        np.clip(fg, 0, 255).astype(np.uint8),
        np.clip(fr, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8),
    ])


def align_layer_to_fg(layer_bgr: np.ndarray, fg_bgr: np.ndarray, max_shift: float = 3.0) -> tuple[np.ndarray, tuple[float, float]]:
    b, g, r = layer_bgr[:, :, 0].astype(np.float32), layer_bgr[:, :, 1].astype(np.float32), layer_bgr[:, :, 2].astype(np.float32)
    mask = (g - np.maximum(r, b)) < 75.0
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - 12), min(layer_bgr.shape[0], int(ys.max()) + 12)
    x0, x1 = max(0, int(xs.min()) - 12), min(layer_bgr.shape[1], int(xs.max()) + 12)

    g1 = cv2.cvtColor(layer_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(fg_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    e1 = np.hypot(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)) * mask[y0:y1, x0:x1]
    e2 = np.hypot(cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3))
    (dx, dy), _ = cv2.phaseCorrelate(e1, e2)
    if abs(dx) > max_shift or abs(dy) > max_shift:
        dx, dy = 0.0, 0.0
    return shift_image(layer_bgr, dx, dy, border_val=(0, 255, 0)), (float(dx), float(dy))


def alpha_over(dst_bgr: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    a = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    return (src_rgba[:, :, :3].astype(np.float32) * a + dst_bgr.astype(np.float32) * (1.0 - a)).clip(0, 255).astype(np.uint8)


def extract_eye_components(head_rgba: np.ndarray):
    """
    Surgical eye extraction on the clean hairless head:
      - Strictly separates glowing crimson iris (high red saturation or dark pupil/maroon interior)
        from pale pink cheek skin (which has G>155 & B>150 & low saturation).
      - Strictly bounds eye aperture between upper lash and lower lash using connected-component
        sclera + fitted tilted iris oval, never bleeding into cheek blush or mole.
    """
    H, W = head_rgba.shape[:2]
    head_bgr = head_rgba[:, :, :3].copy()
    hsv = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2HSV)

    # Exact calibrated eye geometry from debug_face_grid.png (face tilt ~ -13.1 deg)
    eye_specs = {
        "L": {
            "roi": (620, 282, 728, 368),
            "iris_hint": (689, 326),
            "iris_rmax": 27.5,
            "tilt_deg": -13.0,
            # Clean tilted ellipse bounding the eye opening (prevents bleed into cheek/brow!)
            "open_center": (678, 328),
            "open_axes": (41, 23),
        },
        "R": {
            "roi": (778, 244, 905, 342),
            "iris_hint": (834, 293),
            "iris_rmax": 30.0,
            "tilt_deg": -13.0,
            "open_center": (838, 291),
            "open_axes": (47, 25),
        },
    }

    head_no_iris = head_rgba.copy()
    results = {}

    for side, spec in eye_specs.items():
        x0, y0, x1, y1 = spec["roi"]
        ix_h, iy_h = spec["iris_hint"]
        rmax = spec["iris_rmax"]
        ang = math.radians(spec["tilt_deg"])
        ca, sa = math.cos(-ang), math.sin(-ang)

        roi_bgr = head_bgr[y0:y1, x0:x1]
        roi_hsv = hsv[y0:y1, x0:x1]
        rb = roi_bgr[:, :, 0].astype(np.float32)
        rg = roi_bgr[:, :, 1].astype(np.float32)
        rr = roi_bgr[:, :, 2].astype(np.float32)
        rh, rs, rv = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist_hint = np.hypot(xx - ix_h, yy - iy_h)

        # Tilted eye opening prior ellipse
        ocx, ocy = spec["open_center"]
        oax, oay = spec["open_axes"]
        dx_o = xx - ocx
        dy_o = yy - ocy
        u_o = dx_o * ca - dy_o * sa
        v_o = dx_o * sa + dy_o * ca
        in_eye_prior = ((u_o / oax) ** 2 + (v_o / oay) ** 2) <= 1.15

        # 1. IRIS detection:
        # Pale pink cheek skin ALWAYS has rg > 155 AND rb > 150 AND rs < 95.
        # Real crimson iris has strong crimson saturation (rs > 105) OR dark maroon/pupil (rv < 145 & rr > rg + 6)
        # OR bright inner red glow (rr > 180 & rg < 145 & rb < 145).
        red_hue = (rh <= 15) | (rh >= 164)
        not_cheek_skin = ~((rg > 148) & (rb > 142) & (rs < 115))
        is_vivid_crimson = red_hue & (rs > 105) & ((rr - rg) > 40) & not_cheek_skin & (dist_hint < rmax)
        is_dark_iris = (rv < 145) & (rr > rg + 5) & (dist_hint < rmax * 0.92) & in_eye_prior
        # Also dark neutral pupil slit right near iris center
        is_pupil_core = (rv < 90) & (dist_hint < rmax * 0.55)
        iris_seed = (is_vivid_crimson | is_dark_iris | is_pupil_core).astype(np.uint8)

        # Close internal white specular catchlights strictly inside the iris oval
        iris_closed = cv2.morphologyEx(iris_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        # Keep only the main iris component near iris_hint
        n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(iris_closed)
        best_cc, best_d = -1, 1e9
        for ci in range(1, n_cc):
            if stats[ci, cv2.CC_STAT_AREA] < 180:
                continue
            cx, cy = centroids[ci][0] + x0, centroids[ci][1] + y0
            d = math.hypot(cx - ix_h, cy - iy_h)
            if d < best_d:
                best_d, best_cc = d, ci
        iris_raw = (labels == best_cc).astype(np.uint8)

        # Fit an exact clean tilted ellipse to the iris contour (also keeps edge specular catchlights!)
        cnts_i, _ = cv2.findContours(iris_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt_i = max(cnts_i, key=cv2.contourArea)
        iris_filled = np.zeros_like(iris_raw)
        cv2.drawContours(iris_filled, [cnt_i], -1, 1, thickness=cv2.FILLED)

        if len(cnt_i) >= 10:
            ell = cv2.fitEllipse(cnt_i)
            (ecx, ecy), (ew, eh), eang = ell
            ell_mask = np.zeros_like(iris_raw)
            cv2.ellipse(ell_mask, ((ecx, ecy), (ew * 1.04, eh * 1.04), eang), 1, thickness=-1)
            # Include bright white specular catchlights sitting on the iris rim inside ell_mask!
            catchlight = (rv > 220) & (rs < 45) & (ell_mask > 0)
            iris_clean = cv2.bitwise_and(cv2.bitwise_or(iris_filled, catchlight.astype(np.uint8)), ell_mask)
            iris_clean = cv2.morphologyEx(iris_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            cnts_ic, _ = cv2.findContours(iris_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt_ic = max(cnts_ic, key=cv2.contourArea)
            iris_clean = np.zeros_like(iris_raw)
            cv2.drawContours(iris_clean, [cnt_ic], -1, 1, thickness=cv2.FILLED)
        else:
            iris_clean = iris_filled

        # 2. SCLERA detection (strictly inside eye_prior and NEVER warm peach/pink skin!):
        # Sclera is cool white/lavender-gray: (rr - rb) < 20 and rs < 45 and rv > 145
        # Cheek skin is warm pink/peach: (rr - rb) >= 18..45
        is_sclera = in_eye_prior & (rv > 148) & (rs < 44) & ((rr - rb) < 20) & ((rr - rg) < 16)
        # Also darker shadowed top-sclera just under upper lash (neutral-cool gray-purple, rv > 125, rr-rb < 18, rs < 50)
        is_sclera |= in_eye_prior & (rv > 125) & (rs < 48) & ((rr - rb) < 18) & ((rr - rg) < 15) & (v_o < 5)

        eye_union = cv2.bitwise_or(iris_clean, is_sclera.astype(np.uint8))
        # Keep only components touching dilated iris_clean
        iris_dil = cv2.dilate(iris_clean, np.ones((7, 7), np.uint8))
        n_e, lab_e, _, _ = cv2.connectedComponentsWithStats(eye_union)
        eye_open = np.zeros_like(eye_union)
        for ci in range(1, n_e):
            comp = (lab_e == ci)
            if np.any(comp & (iris_dil > 0)):
                eye_open[comp] = 1

        # Smooth eye opening contour cleanly (without expanding past the lower eyelash!)
        eye_open = cv2.morphologyEx(eye_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        eye_open = cv2.morphologyEx(eye_open, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cnts_e, _ = cv2.findContours(eye_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt_e = max(cnts_e, key=cv2.contourArea)
        eye_open_clean = np.zeros_like(eye_open)
        cv2.drawContours(eye_open_clean, [cnt_e], -1, 1, thickness=cv2.FILLED)

        # Clip iris_clean strictly to eye_open_clean
        iris_clean = cv2.bitwise_and(iris_clean, eye_open_clean)

        # 3. Synthesize smooth realistic shaded white sclera ONLY inside iris_clean!
        pure_sclera = (eye_open_clean > 0) & (cv2.dilate(iris_clean, np.ones((5, 5), np.uint8)) == 0)
        ey_pts, ex_pts = np.where(eye_open_clean > 0)
        ey_min_r, ey_max_r = int(ey_pts.min()), int(ey_pts.max())
        ex_min_r, ex_max_r = int(ex_pts.min()), int(ex_pts.max())

        top_y_per_x = np.full(x1 - x0, ey_min_r, dtype=np.float32)
        bot_y_per_x = np.full(x1 - x0, ey_max_r, dtype=np.float32)
        for lx in range(ex_min_r, ex_max_r + 1):
            col_ys = np.where(eye_open_clean[:, lx] > 0)[0]
            if len(col_ys) > 0:
                top_y_per_x[lx] = col_ys.min()
                bot_y_per_x[lx] = col_ys.max()

        if np.sum(pure_sclera) > 20:
            py_s, px_s = np.where(pure_sclera)
            s_cols = roi_bgr[pure_sclera].astype(np.float32)
            t_s = (py_s - top_y_per_x[px_s]) / np.maximum(1.0, bot_y_per_x[px_s] - top_y_per_x[px_s])
            top_col = np.median(s_cols[t_s < 0.35], axis=0) if np.any(t_s < 0.35) else np.array([216, 206, 222], np.float32)
            bot_col = np.median(s_cols[t_s > 0.50], axis=0) if np.any(t_s > 0.50) else np.array([248, 246, 250], np.float32)
        else:
            top_col = np.array([216, 206, 222], np.float32)
            bot_col = np.array([248, 246, 250], np.float32)

        yy_l, xx_l = np.mgrid[0:(y1 - y0), 0:(x1 - x0)]
        frac_y = np.clip((yy_l - top_y_per_x[None, :]) / np.maximum(1.0, bot_y_per_x[None, :] - top_y_per_x[None, :]), 0.0, 1.0)
        shad_w = np.clip((frac_y - 0.04) / 0.36, 0.0, 1.0)
        sclera_synth = top_col[None, None, :] * (1.0 - shad_w[:, :, None]) + bot_col[None, None, :] * shad_w[:, :, None]

        # Replace ONLY inside iris_clean (slightly dilated by 2px, strictly clamped to eye_open_clean!)
        rep_mask = cv2.dilate(iris_clean, np.ones((5, 5), np.uint8)) & eye_open_clean
        # Erode bottom border of eye_open_clean by 1px so lower eyelash line stays 100% untouched!
        eye_inner = eye_open_clean.copy()
        for lx in range(ex_min_r, ex_max_r + 1):
            by = int(bot_y_per_x[lx])
            eye_inner[max(0, by - 1):min(y1 - y0, by + 2), lx] = 0
        rep_mask = rep_mask & eye_inner
        w_rep = cv2.GaussianBlur(rep_mask.astype(np.float32), (3, 3), 0.9) * eye_open_clean.astype(np.float32)
        w_rep = np.clip(w_rep * 1.15, 0.0, 1.0)

        roi_clean = roi_bgr.astype(np.float32) * (1.0 - w_rep[:, :, None]) + sclera_synth * w_rep[:, :, None]
        head_no_iris[y0:y1, x0:x1, :3] = np.clip(roi_clean, 0, 255).astype(np.uint8)

        # Clean soft alpha for the iris (zero skin pixels!)
        iris_alpha = cv2.GaussianBlur(iris_clean.astype(np.float32), (3, 3), 0.7) * eye_open_clean.astype(np.float32)
        iris_full = np.zeros((H, W, 4), dtype=np.uint8)
        iris_full[y0:y1, x0:x1, :3] = roi_bgr
        iris_full[y0:y1, x0:x1, 3] = np.clip(iris_alpha * 255.0, 0, 255).astype(np.uint8)

        # Full-canvas sclera aperture mask PNG
        sclera_mask_full = np.zeros((H, W), dtype=np.uint8)
        sclera_mask_full[y0:y1, x0:x1] = np.clip(cv2.GaussianBlur(eye_open_clean.astype(np.float32), (3, 3), 0.7) * 255.0, 0, 255).astype(np.uint8)

        # Upper eyelash + crease curve right above eye_open_clean (for blinking lid overlay)
        skin_samples = []
        for lx in range(ex_min_r + 5, ex_max_r - 5):
            ty = int(top_y_per_x[lx])
            for dy_s in range(14, 24):
                sy = ty - dy_s
                if 0 <= sy < (y1 - y0):
                    px_val = roi_bgr[sy, lx]
                    if px_val[2] > 180 and px_val[1] > 150:
                        skin_samples.append(px_val)
        lid_skin_bgr = np.median(skin_samples, axis=0).tolist() if skin_samples else [228.0, 224.0, 248.0]

        # Keep head_no_iris open lashes 100% UNTOUCHED for pixel-perfect rest fidelity!
        # Build a 100% SEAMLESS FULL-EYE SOCKET SKIN PATCH covering eye opening + entire winged upper lash
        # propagated strictly from surrounding real skin ring (forehead peach on top -> rosy blush on bottom).
        head_valid = head_rgba[y0:y1, x0:x1, 3] > 200
        # Capture entire open-eye + winged upper-lash footprint strictly inside head_valid (excluding eyebrows above!)
        ey_mid_r = 0.5 * (ey_min_r + ey_max_r)
        lash_zone = np.zeros_like(eye_open_clean)
        wing_l = 36 if side == "L" else 16
        wing_r = 12 if side == "L" else 40
        for lx in range(max(0, ex_min_r - wing_l), min(x1 - x0, ex_max_r + wing_r)):
            cx_clamp = int(np.clip(lx, ex_min_r, ex_max_r))
            ty = int(top_y_per_x[cx_clamp])
            tilt_dy = (lx - cx_clamp) * math.tan(math.radians(spec["tilt_deg"]))
            ty_w = int(round(ty + tilt_dy))
            y_lo = max(0, ty_w - 24)
            y_hi = min(y1 - y0, int(bot_y_per_x[cx_clamp] + 8 + tilt_dy))
            if y_hi > y_lo:
                lash_zone[y_lo:y_hi, lx] = 1

        lash_dark = (rv < 195) & (lash_zone > 0) & (eye_open_clean == 0) & head_valid
        eye_dil = cv2.dilate(eye_open_clean, np.ones((23, 23), np.uint8))
        n_la, lab_la, _, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(lash_dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        lash_connected = np.zeros_like(lash_dark, dtype=np.uint8)
        for ci in range(1, n_la):
            comp = (lab_la == ci)
            if np.any(comp & (eye_dil > 0)):
                lash_connected[comp] = 1

        # Socket mask covers BOTH the full eye opening AND the entire winged upper/lower lashes (so blink erases 100% cleanly!)
        core_eye = cv2.bitwise_or(eye_open_clean, lash_connected)
        socket_mask = cv2.dilate(core_eye, np.ones((15, 15), np.uint8)) & head_valid.astype(np.uint8)
        roi_orig_f = roi_bgr.astype(np.float32)
        clean_ring = (socket_mask == 0) & (rv > 218) & head_valid
        prop_c = roi_orig_f * clean_ring[:, :, None]
        prop_w = clean_ring.astype(np.float32)
        for _ in range(42):
            kc = cv2.GaussianBlur(prop_c, (11, 11), 3.0)
            kw = cv2.GaussianBlur(prop_w, (11, 11), 3.0)
            val = kw > 1e-4
            fill = np.zeros_like(prop_c)
            fill[val] = kc[val] / kw[val, None]
            take = (prop_w < 0.5) & val
            prop_c[take] = fill[take]
            prop_w[take] = 1.0
        skin_fb = np.array(lid_skin_bgr, dtype=np.float32)[None, None, :]
        skin_smooth = cv2.GaussianBlur(np.where((prop_w > 0.5)[:, :, None], prop_c, skin_fb), (11, 11), 3.0)

        # Smooth feathered eyelid skin patch RGBA: 100% opaque over core_eye (dilated 5px), soft 7px feather around rim
        core_cover = cv2.dilate(core_eye, np.ones((7, 7), np.uint8)) & head_valid.astype(np.uint8)
        patch_alpha = cv2.GaussianBlur(socket_mask.astype(np.float32), (11, 11), 2.8)
        patch_alpha = np.clip(np.maximum(patch_alpha, cv2.GaussianBlur(core_cover.astype(np.float32), (5, 5), 1.0)), 0.0, 1.0) * head_valid.astype(np.float32)
        eyelid_patch_full = np.zeros((H, W, 4), dtype=np.uint8)
        eyelid_patch_full[y0:y1, x0:x1, :3] = np.clip(skin_smooth, 0, 255).astype(np.uint8)
        eyelid_patch_full[y0:y1, x0:x1, 3] = np.clip(patch_alpha * 255.0, 0, 255).astype(np.uint8)

        # Keep empty upper_lash_full placeholder (not needed on head_base since open lashes stay pristine!)
        upper_lash_full = np.zeros((H, W, 4), dtype=np.uint8)

        iy_pts, ix_pts = np.where(iris_clean > 0)
        iris_cx = float(np.mean(ix_pts)) + x0
        iris_cy = float(np.mean(iy_pts)) + y0
        iris_rx = float((ix_pts.max() - ix_pts.min()) * 0.5)
        iris_ry = float((iy_pts.max() - iy_pts.min()) * 0.5)
        mid_x_l = (ex_min_r + ex_max_r) // 2

        results[side] = {
            "iris_rgba": iris_full,
            "sclera_mask": sclera_mask_full,
            "upper_lash_rgba": upper_lash_full,
            "eyelid_patch_rgba": eyelid_patch_full,
            "meta": {
                "bbox": [int(ex_min_r + x0), int(ey_min_r + y0), int(ex_max_r + x0), int(ey_max_r + y0)],
                "iris_center": [round(iris_cx, 1), round(iris_cy, 1)],
                "iris_radius": [round(iris_rx, 1), round(iris_ry, 1)],
                "top_y_center": float(top_y_per_x[mid_x_l] + y0),
                "bot_y_center": float(bot_y_per_x[mid_x_l] + y0),
                "lid_skin_rgb": [round(lid_skin_bgr[2], 1), round(lid_skin_bgr[1], 1), round(lid_skin_bgr[0], 1)],
            },
        }

    return head_no_iris, results


def extract_front_hair_and_collar_split(
    fg_rgba: np.ndarray,
    head_rgba: np.ndarray,
    torso_rgba: np.ndarray,
    back_hair_rgba: np.ndarray,
    bat_bow_rgba: np.ndarray,
    earring_rgba: np.ndarray,
):
    H, W = fg_rgba.shape[:2]
    fg_f = fg_rgba[:, :, :3].astype(np.float32)
    fg_a = fg_rgba[:, :, 3].astype(np.float32) / 255.0
    hd_f = head_rgba[:, :, :3].astype(np.float32)
    hd_a = head_rgba[:, :, 3].astype(np.float32) / 255.0
    tr_f = torso_rgba[:, :, :3].astype(np.float32)
    tr_a = torso_rgba[:, :, 3].astype(np.float32) / 255.0
    bh_f = back_hair_rgba[:, :, :3].astype(np.float32)
    bh_a = back_hair_rgba[:, :, 3].astype(np.float32) / 255.0
    bow_a = bat_bow_rgba[:, :, 3].astype(np.float32) / 255.0
    ear_a = earring_rgba[:, :, 3].astype(np.float32) / 255.0
    acc_mask = (bow_a > 0.15) | (ear_a > 0.15)

    yy, xx = np.mgrid[0:H, 0:W]
    diff_fg_hd = np.linalg.norm(fg_f - hd_f, axis=2)
    diff_fg_tr = np.linalg.norm(fg_f - tr_f, axis=2)

    # 1. COLLAR BACK vs TORSO FRONT split (EXACT!)
    # Inspect torso pixels where the upper inner back of the white collar sits behind the neck:
    # In orig/fg, the neck skin is ONLY in front of the very top back-edge of the white ruffled collar,
    # strictly ABOVE the front white lace ruffle & crimson ribbon (which starts around y ~ 478..505)!
    # Detect crimson ribbon band in torso_rgba so collar_back NEVER touches the crimson ribbon or brooch!
    tb, tg, tr = tr_f[:, :, 0], tr_f[:, :, 1], tr_f[:, :, 2]
    is_crimson_or_brooch = (tr_a > 0.2) & (((tr - tg) > 25.0) | (yy > 498))
    # Inside head & torso overlap AND strictly above crimson ribbon/brooch (yy < 495):
    # neck is in front where fg closely matches pale neck skin of head_neck!
    lum_fg = 0.114 * fg_f[:, :, 0] + 0.587 * fg_f[:, :, 1] + 0.299 * fg_f[:, :, 2]
    neck_visible = (
        (hd_a > 0.3)
        & (tr_a > 0.2)
        & (yy < 495)
        & (~is_crimson_or_brooch)
        & (diff_fg_hd < 42.0)
        & (diff_fg_hd < diff_fg_tr * 0.85)
    )
    # Dilate neck_visible upward only to cover the inner back rim of the stand-up collar behind neck
    collar_back_bin = np.zeros((H, W), dtype=np.uint8)
    ys_nv, xs_nv = np.where(neck_visible)
    if len(xs_nv) > 20:
        for x in range(int(xs_nv.min()), int(xs_nv.max()) + 1):
            col_y = np.where(neck_visible[:, x])[0]
            if len(col_y) > 0:
                y_cut = int(col_y.max())
                collar_back_bin[:y_cut, x] = 1
    collar_back_mask = cv2.GaussianBlur(collar_back_bin.astype(np.float32), (5, 5), 1.2)
    collar_back_mask *= (tr_a > 0.05) & (yy < 500) & (~is_crimson_or_brooch)

    collar_back_rgba = torso_rgba.copy()
    collar_back_rgba[:, :, 3] = np.clip(torso_rgba[:, :, 3].astype(np.float32) * collar_back_mask, 0, 255).astype(np.uint8)
    torso_front_rgba = torso_rgba.copy()
    torso_front_rgba[:, :, 3] = np.clip(torso_rgba[:, :, 3].astype(np.float32) * (1.0 - collar_back_mask), 0, 255).astype(np.uint8)

    # 2. FRONT BANGS + CROWN CAP (zero chin ghosting!)
    hair_over_head_diff = diff_fg_hd * (hd_a > 0.15) * (~acc_mask) * (tr_a < 0.25)
    is_hair_color = (lum_fg < 158.0) | ((fg_f[:, :, 2] - fg_f[:, :, 0] > 32.0) & (lum_fg < 205.0))
    bang_over_head = np.clip((hair_over_head_diff - 24.0) / 40.0, 0.0, 1.0)

    # Protect eyes, mouth, ear, and bare lower chin/neck from sub-pixel outline ghosting!
    eye_L_box = (xx >= 630) & (xx <= 724) & (yy >= 292) & (yy <= 362)
    eye_R_box = (xx >= 784) & (xx <= 894) & (yy >= 252) & (yy <= 334)
    mouth_box = (xx >= 735) & (xx <= 828) & (yy >= 390) & (yy <= 438)
    ear_box = (xx >= 925) & (xx <= 1015) & (yy >= 220) & (yy <= 355)
    # Bare lower jaw & neck region where NO bangs ever reach (except right-side cheek hair at x > 895 and left-side hair at x < 670)
    bare_jaw_neck = (yy > 358) & (xx > 678) & (xx < 888)
    protect = eye_L_box | eye_R_box | mouth_box | ear_box
    bang_over_head = np.where(protect & (hair_over_head_diff < 80.0), 0.0, bang_over_head)
    bang_over_head = np.where(bare_jaw_neck, 0.0, bang_over_head)
    bang_over_head = np.where(~is_hair_color & (hair_over_head_diff < 70.0), 0.0, bang_over_head)

    # Keep only meaningful hair components (>= 45px) so thin isolated 1-2px jaw slivers are eliminated!
    bh_bin = (bang_over_head > 0.25).astype(np.uint8)
    n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(bh_bin)
    keep_bh = np.zeros_like(bh_bin)
    for ci in range(1, n_c):
        if st_c[ci, cv2.CC_STAT_AREA] >= 55:
            keep_bh[lab_c == ci] = 1
    keep_bh_soft = cv2.GaussianBlur(keep_bh.astype(np.float32), (5, 5), 1.1)
    bang_over_head = bang_over_head * np.clip(keep_bh_soft * 1.45, 0.0, 1.0)

    # Smooth crown hair cap above forehead seamlessly connecting bangs + temples
    crown_ell = (((xx - 775.0) / 230.0) ** 2 + ((yy - 145.0) / 170.0) ** 2) <= 1.0
    crown_dist = cv2.distanceTransform(crown_ell.astype(np.uint8), cv2.DIST_L2, 5)
    crown_feather = np.clip(crown_dist / 36.0, 0.0, 1.0)
    outside_head = np.clip(1.0 - hd_a, 0.0, 1.0)
    crown_alpha = crown_feather * outside_head * bh_a

    bang_alpha = np.clip(np.maximum(bang_over_head, crown_alpha), 0.0, 1.0)
    bow_over_crown = (bow_a > 0.1) & (yy < 265) & (xx > 840) & (xx < 1030) & (bh_a > 0.2)
    bang_alpha = np.maximum(bang_alpha, bow_over_crown.astype(np.float32) * crown_feather * bh_a)

    use_bh = (bow_a > 0.08) | (fg_a < 0.5)
    bang_rgb = np.where(use_bh[:, :, None], bh_f, fg_f)

    # Anti-halo color decontamination on wispy bang tips over bright pale forehead
    semi_bang = (bang_over_head > 0.05) & (bang_over_head < 0.85) & (hd_a > 0.7) & (~use_bh)
    if np.any(semi_bang):
        a_b = np.maximum(bang_over_head, 0.15)
        unmix_b = np.clip((fg_f - (1.0 - bang_over_head[:, :, None]) * hd_f) / a_b[:, :, None], 0.0, 185.0)
        w_u = np.clip((bang_over_head - 0.05) / 0.35, 0.0, 1.0)
        bang_rgb = np.where(semi_bang[:, :, None], unmix_b * w_u[:, :, None] + fg_f * (1.0 - w_u[:, :, None]), bang_rgb)

    front_bangs_rgba = np.dstack([
        np.clip(bang_rgb, 0, 255).astype(np.uint8),
        np.clip(bang_alpha * 255.0, 0, 255).astype(np.uint8),
    ])

    # 3. OVER-SHOULDER FRONT HAIR LOCKS (L & R draping over torso_front)
    tr_front_a = torso_front_rgba[:, :, 3].astype(np.float32) / 255.0
    hair_over_torso_diff = diff_fg_tr * (tr_front_a > 0.12) * (hd_a < 0.25) * (~acc_mask)
    locks_raw = np.clip((hair_over_torso_diff - 22.0) / 38.0, 0.0, 1.0)
    locks_raw = np.where(is_hair_color, locks_raw, 0.0)
    # Protect central white collar & crimson chest bow (x in [705..840], y >= 485)
    center_chest = (xx >= 705) & (xx <= 840) & (yy >= 485)
    locks_raw = np.where(center_chest, 0.0, locks_raw)

    # Also include the connected hair pixels immediately adjacent (within 18px) along the left/right shoulder drape
    # so the over-shoulder locks don't terminate abruptly at the jacket edge!
    lk_bin = (locks_raw > 0.20).astype(np.uint8)
    n_l, lab_l, st_l, _ = cv2.connectedComponentsWithStats(lk_bin)
    keep_lk = np.zeros_like(lk_bin)
    for ci in range(1, n_l):
        if st_l[ci, cv2.CC_STAT_AREA] >= 65:
            keep_lk[lab_l == ci] = 1
    keep_lk_soft = cv2.GaussianBlur(keep_lk.astype(np.float32), (5, 5), 1.3)
    locks_alpha = locks_raw * np.clip(keep_lk_soft * 1.45, 0.0, 1.0)

    front_locks_L_rgba = np.dstack([
        np.clip(fg_f, 0, 255).astype(np.uint8),
        np.clip(locks_alpha * (xx < 760) * 255.0, 0, 255).astype(np.uint8),
    ])
    front_locks_R_rgba = np.dstack([
        np.clip(fg_f, 0, 255).astype(np.uint8),
        np.clip(locks_alpha * (xx >= 760) * 255.0, 0, 255).astype(np.uint8),
    ])

    return (
        collar_back_rgba,
        torso_front_rgba,
        front_bangs_rgba,
        front_locks_L_rgba,
        front_locks_R_rgba,
    )


def detect_candle_flames(bg_bgr: np.ndarray) -> list[dict]:
    """Detect the exact 6 candle flame tips (3 left candelabra + 3 inner candelabra)."""
    # Search in lower-left candelabra region (y > 370, x < 460)
    roi = bg_bgr[370:660, 0:460]
    b, g, r = roi[:, :, 0].astype(np.float32), roi[:, :, 1].astype(np.float32), roi[:, :, 2].astype(np.float32)
    bright = ((r > 240) & (g > 210) & (r - b > 35)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(bright)
    raw = []
    for ci in range(1, n):
        area = int(st[ci, cv2.CC_STAT_AREA])
        if 30 <= area <= 1200:
            cx = float(cent[ci][0])
            top_y = float(st[ci, cv2.CC_STAT_TOP]) + 370.0
            h_c = float(st[ci, cv2.CC_STAT_HEIGHT])
            raw.append({"x": cx, "y": top_y + h_c * 0.42, "top_y": top_y, "area": area})
    # Group blobs with similar x (within 22px — merges flame + bright wax top into one candle, taking the HIGHER flame!)
    raw.sort(key=lambda d: d["x"])
    merged = []
    for item in raw:
        if merged and abs(item["x"] - merged[-1]["x"]) < 24:
            if item["top_y"] < merged[-1]["top_y"]:
                merged[-1] = item
        else:
            merged.append(item)
    return [
        {"x": round(m["x"], 1), "y": round(m["y"], 1), "r": round(max(24.0, math.sqrt(m["area"]) * 2.3), 1)}
        for m in merged
    ]


def make_checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    pat = (((yy // tile) + (xx // tile)) % 2).astype(np.uint8)
    cb = np.where(pat[:, :, None] == 0, 38, 56).astype(np.uint8)
    return np.repeat(cb, 3, axis=2)


def main():
    orig = cv2.imread(os.path.join(RAW_DIR, "orig.jpg"))
    bg = cv2.imread(os.path.join(RAW_DIR, "bg.jpg"))
    fg = cv2.imread(os.path.join(RAW_DIR, "fg.jpg"))
    torso = cv2.imread(os.path.join(RAW_DIR, "torso.jpg"))
    back_hair = cv2.imread(os.path.join(RAW_DIR, "back_hair.jpg"))
    head_neck = cv2.imread(os.path.join(RAW_DIR, "head_neck.jpg"))
    bat_bow = cv2.imread(os.path.join(RAW_DIR, "bat_bow.jpg"))
    earring = cv2.imread(os.path.join(RAW_DIR, "earring.jpg"))
    H, W = orig.shape[:2]

    shifts = {}
    torso, shifts["torso"] = align_layer_to_fg(torso, fg)
    back_hair, shifts["back_hair"] = align_layer_to_fg(back_hair, fg)
    head_neck, shifts["head_neck"] = align_layer_to_fg(head_neck, fg)
    bat_bow, shifts["bat_bow"] = align_layer_to_fg(bat_bow, fg)
    earring, shifts["earring"] = align_layer_to_fg(earring, fg)

    fg_rgba = chroma_unmix_rgba(fg)
    torso_rgba = chroma_unmix_rgba(torso)
    back_hair_rgba = chroma_unmix_rgba(back_hair)
    head_rgba = chroma_unmix_rgba(head_neck)
    bat_bow_rgba = chroma_unmix_rgba(bat_bow)
    earring_rgba = chroma_unmix_rgba(earring, e_low=12.0, e_high=225.0)

    head_no_iris_rgba, eyes = extract_eye_components(head_rgba)
    (
        collar_back_rgba,
        torso_front_rgba,
        front_bangs_rgba,
        front_locks_L_rgba,
        front_locks_R_rgba,
    ) = extract_front_hair_and_collar_split(
        fg_rgba, head_rgba, torso_rgba, back_hair_rgba, bat_bow_rgba, earring_rgba
    )

    # Darken interior of back_hair strictly behind the inner face so head turns never expose stray bang highlights
    hd_inner = cv2.erode((head_rgba[:, :, 3] > 180).astype(np.uint8), np.ones((21, 21), np.uint8))
    if np.any(hd_inner):
        bh_bgr = back_hair_rgba[:, :, :3].astype(np.float32)
        dark_fill = np.array([22.0, 16.0, 26.0], np.float32)
        w_in = cv2.GaussianBlur(hd_inner.astype(np.float32), (31, 31), 9.0)
        back_hair_rgba[:, :, :3] = np.clip(
            bh_bgr * (1.0 - w_in[:, :, None] * 0.85) + dark_fill[None, None, :] * (w_in[:, :, None] * 0.85),
            0, 255
        ).astype(np.uint8)

    ear_ys, ear_xs = np.where(earring_rgba[:, :, 3] > 60)
    # Lower piercing stud where the teardrop hangs
    earring_pivot = [float(np.percentile(ear_xs, 26)), float(np.percentile(ear_ys, 42))]
    bow_ys, bow_xs = np.where(bat_bow_rgba[:, :, 3] > 60)
    bow_pivot = [float(bow_xs.min() + (bow_xs.max() - bow_xs.min()) * 0.36), float(bow_ys.min() + (bow_ys.max() - bow_ys.min()) * 0.24)]

    flames = detect_candle_flames(bg)
    print(f"Detected {len(flames)} candle flames:", flames)

    layers_to_save = {
        "L00_bg.png": bg,
        "L01_back_hair.png": back_hair_rgba,
        "L02_collar_back.png": collar_back_rgba,
        "L03_head_base.png": head_no_iris_rgba,
        "L04_iris_L.png": eyes["L"]["iris_rgba"],
        "L04_iris_R.png": eyes["R"]["iris_rgba"],
        "L04_sclera_mask_L.png": eyes["L"]["sclera_mask"],
        "L04_sclera_mask_R.png": eyes["R"]["sclera_mask"],
        "L05_upper_lash_L.png": eyes["L"]["upper_lash_rgba"],
        "L05_upper_lash_R.png": eyes["R"]["upper_lash_rgba"],
        "L05_eyelid_patch_L.png": eyes["L"]["eyelid_patch_rgba"],
        "L05_eyelid_patch_R.png": eyes["R"]["eyelid_patch_rgba"],
        "L06_torso_front.png": torso_front_rgba,
        "L07_front_locks_L.png": front_locks_L_rgba,
        "L07_front_locks_R.png": front_locks_R_rgba,
        "L08_front_bangs.png": front_bangs_rgba,
        "L09_earring.png": earring_rgba,
        "L10_bat_bow.png": bat_bow_rgba,
    }
    for fname, arr in layers_to_save.items():
        cv2.imwrite(os.path.join(OUT_DIR, fname), arr)

    comp = bg.copy()
    for lname in [
        "L01_back_hair.png",
        "L02_collar_back.png",
        "L03_head_base.png",
        "L04_iris_L.png",
        "L04_iris_R.png",
        "L05_upper_lash_L.png",
        "L05_upper_lash_R.png",
        "L06_torso_front.png",
        "L07_front_locks_L.png",
        "L07_front_locks_R.png",
        "L08_front_bangs.png",
        "L09_earring.png",
        "L10_bat_bow.png",
    ]:
        comp = alpha_over(comp, layers_to_save[lname])

    cv2.imwrite(os.path.join(OUT_DIR, "QC_recomposite.png"), comp)
    diff_vis = np.clip(np.abs(comp.astype(np.float32) - orig.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, "QC_diff_x3.png"), diff_vis)
    mae_all = float(np.mean(np.abs(comp.astype(np.float32) - orig.astype(np.float32))))
    char_mask = fg_rgba[:, :, 3] > 200
    mae_char = float(np.mean(np.abs(comp[char_mask].astype(np.float32) - orig[char_mask].astype(np.float32))))
    print(f"RECOMPOSITE QC v2: full_MAE={mae_all:.2f}/255, character_MAE={mae_char:.2f}/255")

    grid_items = [
        ("L01 back_hair", back_hair_rgba),
        ("L02 collar_back", collar_back_rgba),
        ("L03 head_no_iris", head_no_iris_rgba),
        ("L04 irises L+R", np.maximum(eyes["L"]["iris_rgba"], eyes["R"]["iris_rgba"])),
        ("L05 upper_lash L+R", np.maximum(eyes["L"]["upper_lash_rgba"], eyes["R"]["upper_lash_rgba"])),
        ("L06 torso_front", torso_front_rgba),
        ("L07 front_locks L+R", np.maximum(front_locks_L_rgba, front_locks_R_rgba)),
        ("L08 front_bangs", front_bangs_rgba),
        ("L09 earring", earring_rgba),
        ("L10 bat_bow", bat_bow_rgba),
        ("QC recomposite", np.dstack([comp, np.full((H, W), 255, np.uint8)])),
        ("QC diff x3", np.dstack([diff_vis, np.full((H, W), 255, np.uint8)])),
    ]
    tw, th = 448, 252
    atlas = np.zeros((th * 4, tw * 3, 3), dtype=np.uint8)
    cb = make_checkerboard(th, tw, 12)
    for idx, (label, rgba_im) in enumerate(grid_items):
        r_i, c_i = divmod(idx, 3)
        sm = cv2.resize(rgba_im, (tw, th), interpolation=cv2.INTER_AREA)
        tile_img = alpha_over(cb, sm)
        cv2.rectangle(tile_img, (0, 0), (220, 24), (18, 12, 22), -1)
        cv2.putText(tile_img, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 230), 1, cv2.LINE_AA)
        atlas[r_i * th:(r_i + 1) * th, c_i * tw:(c_i + 1) * tw] = tile_img
    cv2.imwrite(os.path.join(OUT_DIR, "QC_layers_atlas.png"), atlas)

    eye_qc_cols = []
    for title, im in [
        ("orig_head", head_rgba[:, :, :3]),
        ("no_iris", head_no_iris_rgba[:, :, :3]),
        ("irises_cb", alpha_over(make_checkerboard(H, W, 8), np.maximum(eyes["L"]["iris_rgba"], eyes["R"]["iris_rgba"]))),
        ("lashes_cb", alpha_over(make_checkerboard(H, W, 8), np.maximum(eyes["L"]["upper_lash_rgba"], eyes["R"]["upper_lash_rgba"]))),
        ("recomp", comp),
    ]:
        cr = im[220:390, 615:915].copy()
        cv2.rectangle(cr, (0, 0), (140, 22), (18, 12, 22), -1)
        cv2.putText(cr, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 230, 235), 1, cv2.LINE_AA)
        eye_qc_cols.append(cr)
    cv2.imwrite(os.path.join(OUT_DIR, "QC_eyes_zoom.png"), np.hstack(eye_qc_cols))

    lx, ly = eyes["L"]["meta"]["iris_center"]
    rx, ry = eyes["R"]["meta"]["iris_center"]
    head_tilt_rad = math.atan2(ry - ly, rx - lx)

    meta = {
        "width": W,
        "height": H,
        "head_pivot": [805.0, 488.0],
        "torso_pivot": [820.0, 745.0],
        "head_tilt_rad": round(head_tilt_rad, 4),
        "head_tilt_deg": round(math.degrees(head_tilt_rad), 2),
        "earring_pivot": [round(earring_pivot[0], 1), round(earring_pivot[1], 1)],
        "bow_pivot": [round(bow_pivot[0], 1), round(bow_pivot[1], 1)],
        "mouth_center": [778.0, 412.0],
        "eyes": {
            "L": eyes["L"]["meta"],
            "R": eyes["R"]["meta"],
        },
        "candle_flames": flames,
        "alignment_shifts": shifts,
        "qc": {
            "full_mae": round(mae_all, 2),
            "character_mae": round(mae_char, 2),
        },
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Done v2 extraction.")


if __name__ == "__main__":
    main()
