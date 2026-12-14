#!/usr/bin/env python3
"""Extract exact 4-view reference crops and anatomical landmarks from turnaround sheet."""
import json
from pathlib import Path
import cv2
import numpy as np

SHEET_PATH = Path(
    "/Users/niuxinxin/.gemini/antigravity/brain/"
    "96fe9a31-f6aa-4d53-89cc-a8be356a73c9/"
    "character_turnaround_4view_v2_1797141906166.jpg"
)
OUT_DIR = Path("/Users/niuxinxin/code/live2d/blender_char")
TOTAL_H = 1.60  # meters (ground z=0 to crown z=1.60)


def safe_crop_centered(img, cx, y0, y1, crop_w, crop_h):
    H, W = img.shape[:2]
    canvas = np.full((crop_h, crop_w, 3), 255, dtype=np.uint8)
    tx0 = cx - crop_w // 2
    tx1 = tx0 + crop_w
    sx0, sx1 = max(0, tx0), min(W, tx1)
    sy0, sy1 = max(0, y0), min(H, y1)
    dx0, dy0 = sx0 - tx0, sy0 - y0
    if sx1 > sx0 and sy1 > sy0:
        canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
    return canvas


def main():
    img = cv2.imread(str(SHEET_PATH))
    assert img is not None, f"Missing {SHEET_PATH}"
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray < 245).astype(np.uint8)

    col_sum = mask.sum(axis=0)
    in_seg = False
    segs = []
    for x in range(W):
        if col_sum[x] > 15 and not in_seg:
            s = x
            in_seg = True
        elif col_sum[x] <= 15 and in_seg:
            if x - s > 60:
                segs.append((s, x))
            in_seg = False
    if in_seg and W - s > 60:
        segs.append((s, W))
    assert len(segs) >= 4, f"Expected 4 views, got {segs}"

    # Note: In character_turnaround_4view_v2, let's check facing direction of views 2 and 4:
    # View 0: Front
    # View 1: Facing RIGHT (+X on screen -> character's LEFT profile facing viewer, nose points right)
    # View 2: Back
    # View 3: Facing LEFT (-X on screen -> character's RIGHT profile facing viewer, nose points left)
    names = ["front", "profile_r", "back", "profile_l"]
    stats = {}

    for name, (x0, x1) in zip(names, segs[:4]):
        sub = mask[:, x0:x1]
        ys = np.where(sub.sum(axis=1) > 3)[0]
        y0, y1 = int(ys[0]), int(ys[-1])
        h_px = y1 - y0
        # Find true vertical centerline (using head + boots center, not asymmetric waist bow!)
        boot_sub = sub[int(y1 - 0.14 * h_px) : y1, :]
        bxs = np.where(boot_sub.sum(axis=0) > 2)[0]
        head_sub = sub[y0 : int(y0 + 0.18 * h_px), :]
        hxs = np.where(head_sub.sum(axis=0) > 2)[0]
        if name in ("front", "back"):
            cx_local = int(round(0.5 * ((bxs[0] + bxs[-1]) / 2.0 + (hxs[0] + hxs[-1]) / 2.0)))
        else:
            cx_local = int(round((bxs[0] + bxs[-1]) / 2.0))
        cx = x0 + cx_local

        profile = {}
        for pct in range(0, 101, 2):
            y = max(0, min(H - 1, int(round(y1 - (pct / 100.0) * h_px))))
            xs = np.where(sub[y] > 0)[0]
            if len(xs) > 0:
                profile[str(pct)] = {
                    "z_m": round(pct / 100.0 * TOTAL_H, 4),
                    "w_m": round(float(xs[-1] - xs[0]) / h_px * TOTAL_H, 4),
                    "l_m": round(float(xs[0] - cx_local) / h_px * TOTAL_H, 4),
                    "r_m": round(float(xs[-1] - cx_local) / h_px * TOTAL_H, 4),
                }
        stats[name] = {
            "bbox": [x0, y0, x1, y1],
            "cx": cx,
            "h_px": h_px,
            "profile": profile,
        }

        # Full body reference canvas matching Blender ortho camera:
        # z in [-0.08, 1.72] -> span 1.80m; width span 1.17m (aspect 0.65)
        # pixel-per-meter = h_px / 1.60
        ppm = h_px / TOTAL_H
        top_y = int(round(y1 - 1.72 * ppm))
        bot_y = int(round(y1 - (-0.08) * ppm))
        crop_h = bot_y - top_y
        crop_w = int(round(crop_h * 0.65))
        canvas = safe_crop_centered(img, cx, top_y, bot_y, crop_w, crop_h)
        cv2.imwrite(str(OUT_DIR / f"ref_{name}.png"), canvas)

        # Head closeup canvas matching Blender head ortho camera:
        # z in [1.14, 1.66] -> span 0.52m, square 1:1
        h_top = int(round(y1 - 1.66 * ppm))
        h_bot = int(round(y1 - 1.14 * ppm))
        hh = h_bot - h_top
        hcx = x0 + int(round((hxs[0] + hxs[-1]) / 2.0))
        h_canvas = safe_crop_centered(img, hcx, h_top, h_bot, hh, hh)
        cv2.imwrite(str(OUT_DIR / f"ref_head_{name}.png"), h_canvas)

    # Measure facial landmarks on front view via skin/eye color detection
    f_box = stats["front"]["bbox"]
    fx0, fy0, fx1, fy1 = f_box
    fh = stats["front"]["h_px"]
    fcx = stats["front"]["cx"]
    front_rgb = cv2.cvtColor(img[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2RGB)
    # Skin pixels: high R (>215), warm peach (R>G>B, R-B in [12,60])
    R, G, B = front_rgb[:, :, 0].astype(int), front_rgb[:, :, 1].astype(int), front_rgb[:, :, 2].astype(int)
    skin = (R > 215) & (G > 180) & (B > 155) & ((R - B) > 12) & ((R - B) < 65) & (R >= G) & (G >= B)
    # Face skin only in top 25% near centerline
    mid = fcx - fx0
    face_skin = skin[: int(0.24 * fh), max(0, mid - 60) : min(front_rgb.shape[1], mid + 60)]
    fs_ys, fs_xs = np.where(face_skin)
    chin_y = int(fs_ys.max())
    forehead_y = int(fs_ys.min())
    face_w_px = int(fs_xs.max() - fs_xs.min())
    chin_z = (fh - chin_y) / fh * TOTAL_H
    forehead_z = (fh - forehead_y) / fh * TOTAL_H
    face_w_m = face_w_px / fh * TOTAL_H

    # Golden amber eyes: R>180, G in [110,200], B<110
    gold_eye = (R > 160) & (G > 90) & (G < 200) & (B < 100) & ((R - B) > 70)
    eye_roi = gold_eye[: int(0.20 * fh), max(0, mid - 55) : min(front_rgb.shape[1], mid + 55)]
    ey_ys, ey_xs = np.where(eye_roi)
    eye_center_y = float(ey_ys.mean()) if len(ey_ys) else 0.115 * fh
    eye_z = (fh - eye_center_y) / fh * TOTAL_H

    landmarks = {
        "total_height_m": TOTAL_H,
        "crown_z": TOTAL_H,
        "forehead_visible_z": round(forehead_z, 4),
        "eye_center_z": round(eye_z, 4),
        "chin_z": round(chin_z, 4),
        "face_width_m": round(face_w_m, 4),
        "head_height_m": round(TOTAL_H - chin_z, 4),
        "head_ratio_total": round(TOTAL_H / (TOTAL_H - chin_z), 2),
    }
    stats["landmarks"] = landmarks
    with open(OUT_DIR / "ref_metrics.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("LANDMARKS:", json.dumps(landmarks, indent=2))
    print("\n=== PROFILE SUMMARY (z in meters) ===")
    for pct in [98, 94, 90, 86, 82, 78, 74, 70, 64, 58, 52, 46, 40, 32, 24, 16, 10, 4]:
        fp = stats["front"]["profile"].get(str(pct), {})
        rp = stats["profile_r"]["profile"].get(str(pct), {})
        z_m = pct / 100.0 * TOTAL_H
        print(
            f"z={z_m:.3f}m ({pct:2d}%): FrontW={fp.get('w_m',0):.3f}m "
            f"[{fp.get('l_m',0):+.3f},{fp.get('r_m',0):+.3f}] | "
            f"SideD={rp.get('w_m',0):.3f}m [{rp.get('l_m',0):+.3f},{rp.get('r_m',0):+.3f}]"
        )


if __name__ == "__main__":
    main()
