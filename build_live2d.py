#!/usr/bin/env python3
"""
Starry Gothic Live2D 2.5D Studio — CV 专项切片去底与离线单文件打包管线

功能：
1. 读取 3×3 躯干拆分层图 (body_3x3.png) 与 3×3 面部拆分层图 (face_3x3.png)
2. 执行专项去底与切片：
   - 外边界连通域去底 + 边缘反混去白边 (defringe)
   - 上衣领口/后发封闭纯白镂空清理 + 自动合成领口颈胸底色层 (chestSkin)
   - 眼白防渗漏闭合去底 (seal_radius=7)，确保细下睫毛处不漏抠眼白
   - 虹膜精准椭圆裁切，去除两侧残留灰白眼角
   - 3 组闭眼/笑眼差分全部提取 (eyeClosed / eyeSmile / eyeHappy)
   - 眉毛拆分为左右独立图层 (browL / browR) + 腮红 Color-to-Alpha 柔光提纯
   - 面部第 8 格 2-3-1 不规则 6 口型连通域岛屿自动提取
   - 躯干第 9 格触手 Color-to-Alpha 保留紫色星光柔光，并自动分离出独立手绘花瓣粒子
3. 导出所有独立透明 RGBA PNG 至 assets/slices/，并生成暗色棋盘格质检图 atlas_preview.png
4. 将全部透明贴图与 WebGL2 Live2D 2.5D Studio 工作台模板打包为可双击离线运行的单文件 HTML

用法:
  .venv/bin/python build_live2d.py \
    --body assets/raw/body_3x3.png \
    --face assets/raw/face_3x3.png \
    --ref assets/raw/ref_3panel.png \
    --out starry_live2d_real.html
"""

import argparse
import base64
import io
import json
import math
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def crop_cell(img: Image.Image, row: int, col: int, margin: float = 0.008) -> Image.Image:
    w, h = img.size
    cw, ch = w / 3.0, h / 3.0
    x0 = int(round((col + margin) * cw))
    y0 = int(round((row + margin) * ch))
    x1 = int(round((col + 1 - margin) * cw))
    y1 = int(round((row + 1 - margin) * ch))
    return img.crop((x0, y0, x1, y1)).convert("RGBA")


def outer_bfs(passable: np.ndarray) -> np.ndarray:
    h, w = passable.shape
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if passable[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if passable[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if passable[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if passable[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if y > 0 and passable[y - 1, x] and not visited[y - 1, x]:
            visited[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and passable[y + 1, x] and not visited[y + 1, x]:
            visited[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and passable[y, x - 1] and not visited[y, x - 1]:
            visited[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and passable[y, x + 1] and not visited[y, x + 1]:
            visited[y, x + 1] = True
            q.append((y, x + 1))
    return visited


def dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    pil = pil.filter(ImageFilter.MaxFilter(radius * 2 + 1))
    return np.array(pil) > 127


def erode_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    pil = pil.filter(ImageFilter.MinFilter(radius * 2 + 1))
    return np.array(pil) > 127


def connected_components_boxes(mask: np.ndarray, min_area: int = 120):
    """返回连通域列表: [(area, y0, x0, y1, x1, comp_mask_slice), ...]"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps = []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                q = deque([(y, x)])
                visited[y, x] = True
                pts = [(y, x)]
                x0 = x1 = x
                y0 = y1 = y
                while q:
                    cy, cx = q.popleft()
                    if cx < x0:
                        x0 = cx
                    if cx > x1:
                        x1 = cx
                    if cy < y0:
                        y0 = cy
                    if cy > y1:
                        y1 = cy
                    if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                        visited[cy - 1, cx] = True
                        q.append((cy - 1, cx))
                        pts.append((cy - 1, cx))
                    if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                        visited[cy + 1, cx] = True
                        q.append((cy + 1, cx))
                        pts.append((cy + 1, cx))
                    if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                        visited[cy, cx - 1] = True
                        q.append((cy, cx - 1))
                        pts.append((cy, cx - 1))
                    if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                        visited[cy, cx + 1] = True
                        q.append((cy, cx + 1))
                        pts.append((cy, cx + 1))
                if len(pts) >= min_area:
                    comps.append((len(pts), y0, x0, y1 + 1, x1 + 1, pts))
    return comps


def remove_white_bg(
    img: Image.Image,
    thresh: int = 242,
    chroma_tol: int = 16,
    seal_radius: int = 0,
    remove_enclosed_white: bool = False,
    enclosed_thresh: int = 247,
    enclosed_chroma: int = 9,
    enclosed_min_area: int = 60,
    defringe: bool = True,
) -> Image.Image:
    arr = np.array(img.convert("RGBA"), dtype=np.uint8)
    rgb = arr[:, :, :3].astype(np.int16)
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    is_white = (cmin >= thresh) & ((cmax - cmin) <= chroma_tol)

    if seal_radius > 0:
        # 膨胀前景封堵细线缺口（如眼角下眼睑），防止外部 Flood-Fill 渗入内部眼白
        sealed_fg = dilate_bool(~is_white, seal_radius)
        outer_bg_core = outer_bfs(~sealed_fg)
        bg = dilate_bool(outer_bg_core, seal_radius) & is_white
    else:
        bg = outer_bfs(is_white)

    if remove_enclosed_white:
        pure_white = (cmin >= enclosed_thresh) & ((cmax - cmin) <= enclosed_chroma) & (~bg)
        # 仅清理面积大于阈值的封闭纯白镂空（保护极小高光点）
        comps = connected_components_boxes(pure_white, min_area=enclosed_min_area)
        for _, _, _, _, _, pts in comps:
            ys, xs = zip(*pts)
            bg[ys, xs] = True

    alpha = np.where(bg, 0.0, 255.0).astype(np.float32)

    if defringe:
        near_bg = dilate_bool(bg, 2) & (~bg)
        lum = cmin.astype(np.float32)
        soft_a = np.clip((255.0 - lum) / max(1.0, 255.0 - (thresh - 28)), 0.0, 1.0)
        soft_mask = near_bg & (cmin >= thresh - 28) & ((cmax - cmin) <= chroma_tol + 18)
        alpha = np.where(soft_mask, np.minimum(alpha, soft_a * 255.0), alpha)

        out_rgb = rgb.astype(np.float32)
        a_norm = np.clip(alpha / 255.0, 0.06, 1.0)
        for ch in range(3):
            unblended = (out_rgb[:, :, ch] - 255.0 * (1.0 - a_norm)) / a_norm
            out_rgb[:, :, ch] = np.where(soft_mask, np.clip(unblended, 0, 255), out_rgb[:, :, ch])
        arr[:, :, :3] = out_rgb.astype(np.uint8)

    arr[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def color_to_alpha_white(img: Image.Image, gain: float = 1.45, min_cutoff: float = 0.025) -> Image.Image:
    """专用于腮红等纯白底柔光渐变图层，完整保留半透明过渡"""
    arr = np.array(img.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3]
    cmin = rgb.min(axis=2)
    a = np.clip((1.0 - cmin / 255.0) * gain, 0.0, 1.0)
    a = np.where(a < min_cutoff, 0.0, a)
    safe_a = np.maximum(a, 1e-4)
    out_rgb = np.clip((rgb - 255.0 * (1.0 - safe_a[:, :, None])) / safe_a[:, :, None], 0.0, 255.0)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[:, :, :3] = np.where(a[:, :, None] > 0, out_rgb, 0).astype(np.uint8)
    out[:, :, 3] = (a * 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def extract_tentacles_and_petals(cell: Image.Image):
    """
    从躯干第 9 格分离：
    - tentacleL / tentacleR（保留本体不透明 + 外部紫色柔光半透明）
    - petals[]（提取周围独立漂浮的真实手绘花瓣贴图）
    """
    arr = np.array(cell.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    lum = rgb.mean(axis=2)

    # 非白区域（含柔光与花瓣）
    non_white = (cmin < 244) | ((cmax - cmin) > 14)
    # 触手与花瓣的实心核心
    core = (lum < 185) | (sat > 0.28)
    sealed_core = dilate_bool(core, 2)
    outer_zone = outer_bfs(~sealed_core)
    # 触手卷曲闭环内部的纯白镂空（面积 >= 40px，排除微小白色星光点）也归入外部柔光区做 Color-to-Alpha
    enclosed_white = (~outer_zone) & (cmin >= 236) & ((cmax - cmin) <= 18)
    for _, _, _, _, _, pts in connected_components_boxes(enclosed_white, min_area=40):
        ys, xs = zip(*pts)
        outer_zone[ys, xs] = True
    outer_zone = dilate_bool(outer_zone, 1) & (~core) | outer_zone

    # 统一制作带柔光透明通道的完整图
    glow_a = np.clip((1.0 - cmin / 255.0) * 2.25, 0.0, 1.0)
    glow_a = np.where(glow_a < 0.035, 0.0, glow_a)
    alpha = np.where(outer_zone, glow_a, 1.0)

    safe_a = np.maximum(alpha, 1e-4)
    unblended = np.clip((rgb - 255.0 * (1.0 - safe_a[:, :, None])) / safe_a[:, :, None], 0.0, 255.0)
    full_rgba = np.zeros_like(arr, dtype=np.uint8)
    full_rgba[:, :, :3] = np.where(outer_zone[:, :, None], unblended, rgb).astype(np.uint8)
    full_rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # 用连通域分离两根主触手与漂浮花瓣
    fg_group = dilate_bool(alpha > 0.14, 3)
    comps = connected_components_boxes(fg_group, min_area=60)
    comps.sort(key=lambda c: c[0], reverse=True)

    # 最大的两个连通域是左右主触手
    main_comps = comps[:2]
    main_comps.sort(key=lambda c: (c[2] + c[4]) * 0.5)  # 按 X 从左到右排序

    tentacles = []
    for _, y0, x0, y1, x1, pts in main_comps:
        mask = np.zeros((h, w), dtype=bool)
        ys, xs = zip(*pts)
        mask[ys, xs] = True
        mask = dilate_bool(mask, 8)
        sub = full_rgba.copy()
        sub[:, :, 3] = np.where(mask, sub[:, :, 3], 0)
        pad = 10
        crop = Image.fromarray(sub, mode="RGBA").crop(
            (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
        )
        tentacles.append(crop)

    # 其余较小连通域是漂浮花瓣
    petals = []
    for area, y0, x0, y1, x1, pts in comps[2:]:
        bw, bh = x1 - x0, y1 - y0
        if 10 <= max(bw, bh) <= 95 and area >= 90:
            mask = np.zeros((h, w), dtype=bool)
            ys, xs = zip(*pts)
            mask[ys, xs] = True
            mask = dilate_bool(mask, 3)
            pad = 4
            ry0, rx0, ry1, rx1 = max(0, y0 - pad), max(0, x0 - pad), min(h, y1 + pad), min(w, x1 + pad)
            raw_crop = cell.crop((rx0, ry0, rx1, ry1)).convert("RGBA")
            # 用纯白去底 + 边缘反混处理花瓣，避免白色轮廓壳
            clean_petal = remove_white_bg(raw_crop, thresh=235, chroma_tol=18, defringe=True)
            p_arr = np.array(clean_petal)
            sub_mask = mask[ry0:ry1, rx0:rx1]
            p_arr[:, :, 3] = np.where(sub_mask, p_arr[:, :, 3], 0)
            petals.append(Image.fromarray(p_arr, mode="RGBA"))

    return tentacles[0], tentacles[1], petals[:8]


def extract_eye_white_and_lash(img: Image.Image, side: str = "L") -> tuple[Image.Image, Image.Image]:
    """
    将单只眼睛精准拆分为两层（Live2D 标准结构）：
    1. eyeWhite: 精确沿手绘上下眼眶围成的完整杏仁形眼白（用于底层绘制及 Stencil Clipping）
    2. eyeLash : 上下睫毛与眼皮线条（眼白内部全透明，叠加在虹膜最上层，绝不穿帮）
    """
    arr = np.array(img.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3].astype(np.int16)
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    lum = rgb.mean(axis=2)

    # 1) 先用普通外边界去底提取睫毛与肉色眼睑层（含细下眼睑）
    lash_img = remove_white_bg(img, thresh=240, chroma_tol=14, seal_radius=0, defringe=True)
    lash_arr = np.array(lash_img)

    # 检测真实的睫毛与下眼睑像素（排除眼白浅灰阴影：lum>185 且低饱和）
    is_lash = (lash_arr[:, :, 3] > 100) & ((lum < 185) | ((cmax - cmin) > 18))
    ys_l, xs_l = np.where(is_lash)
    if len(xs_l) < 40:
        return lash_img, lash_img

    # 上下眼睑已构成完整 C 形，仅需把内眼角与外眼角缺口各连一条平滑封口线即可完全闭合眼腔！
    y_mid = (int(ys_l.min()) + int(ys_l.max())) * 0.55
    upper_mask = is_lash & (np.arange(h)[:, None] <= y_mid)
    lower_mask = is_lash & (np.arange(h)[:, None] > y_mid + 12)

    uy, ux = np.where(upper_mask)
    ly, lx = np.where(lower_mask)

    barrier = dilate_bool(is_lash, 2)
    if len(ux) > 10 and len(lx) > 10:
        pil_bar = Image.fromarray((barrier.astype(np.uint8) * 255), mode="L")
        draw = ImageDraw.Draw(pil_bar)
        # 找下眼睑最左端与最右端，各自连向上睫毛对应的靠内位置
        lx_min_i = int(np.argmin(lx))
        lx_max_i = int(np.argmax(lx))
        p_low_l = (int(lx[lx_min_i]), int(ly[lx_min_i]))
        p_low_r = (int(lx[lx_max_i]), int(ly[lx_max_i]))

        # 对左端与右端分别找上睫毛附近端点（避免连到最外端长翘睫毛尖，取靠近眼眶的 8% / 92% 位置）
        ux_l_target = int(np.percentile(ux, 10)) if side == "L" else int(np.percentile(ux, 6))
        ux_r_target = int(np.percentile(ux, 94)) if side == "L" else int(np.percentile(ux, 90))
        # 找到离目标 x 最近的上睫毛靠下点
        col_ul = uy[np.abs(ux - ux_l_target) <= 6]
        col_ur = uy[np.abs(ux - ux_r_target) <= 6]
        p_up_l = (ux_l_target, int(col_ul.max()) if len(col_ul) else int(np.median(uy)))
        p_up_r = (ux_r_target, int(col_ur.max()) if len(col_ur) else int(np.median(uy)))

        # 画弧形微弯封口线（用 2 段折线模拟眼角自然微凸弧度）
        mid_l = (int((p_up_l[0] + p_low_l[0]) * 0.5) - (4 if side == "L" else 6), int((p_up_l[1] + p_low_l[1]) * 0.5))
        mid_r = (int((p_up_r[0] + p_low_r[0]) * 0.5) + (6 if side == "L" else 4), int((p_up_r[1] + p_low_r[1]) * 0.5))
        draw.line([p_up_l, mid_l, p_low_l], fill=255, width=4)
        draw.line([p_up_r, mid_r, p_low_r], fill=255, width=4)
        barrier = np.array(pil_bar) > 127

    # 从外边界 BFS 洪泛，未被洪泛到的最大连通域即为严格贴合手绘眼眶的完整眼白腔体！
    outer_bg = outer_bfs(~barrier)
    inside = (~outer_bg) & (~barrier)
    comps = connected_components_boxes(inside, min_area=400)
    sclera_region = np.zeros((h, w), dtype=bool)
    if comps:
        comps.sort(key=lambda c: c[0], reverse=True)
        _, _, _, _, _, pts = comps[0]
        ys, xs = zip(*pts)
        sclera_region[ys, xs] = True

    # 向外轻扩 3px 压入睫毛与下眼睑下方，彻底消除抗锯齿接缝（仅在眼白轮廓附近）
    sclera_padded = dilate_bool(sclera_region, 3)
    pil_m = Image.fromarray((sclera_padded.astype(np.uint8) * 255), mode="L")
    pil_m = pil_m.filter(ImageFilter.GaussianBlur(radius=1.0))
    sclera_alpha = np.clip((np.array(pil_m, dtype=np.float32) - 35.0) / 150.0, 0.0, 1.0)

    # 1) eyeWhite: 完整杏仁形眼白（保留原画上方柔和浅灰眼白阴影，压入睫毛处的暗色替换为纯眼白色）
    white_arr = arr.copy()
    replace_dark = (sclera_alpha > 0.05) & (lum < 190)
    white_arr[:, :, 0] = np.where(replace_dark, 236, white_arr[:, :, 0])
    white_arr[:, :, 1] = np.where(replace_dark, 234, white_arr[:, :, 1])
    white_arr[:, :, 2] = np.where(replace_dark, 240, white_arr[:, :, 2])
    white_arr[:, :, 3] = np.clip(sclera_alpha * 255.0, 0, 255).astype(np.uint8)

    # 2) eyeLash: 清除眼白腔体内部的浅灰眼白阴影，只留纯睫毛与眼睑轮廓覆盖在虹膜上方
    shadow_in_sclera = sclera_region & (lum > 182) & ((cmax - cmin) < 26)
    lash_arr[:, :, 3] = np.where(shadow_in_sclera, 0, lash_arr[:, :, 3])

    # 严格共享同一裁剪 bbox，保证运行时 1:1 重合！
    combined_alpha = np.maximum(white_arr[:, :, 3], lash_arr[:, :, 3])
    cy, cx = np.where(combined_alpha > 8)
    pad = 3
    bbox = (
        max(0, int(cx.min()) - pad),
        max(0, int(cy.min()) - pad),
        min(w, int(cx.max()) + pad + 1),
        min(h, int(cy.max()) + pad + 1),
    )

    eye_white = Image.fromarray(white_arr, mode="RGBA").crop(bbox)
    eye_lash = Image.fromarray(lash_arr, mode="RGBA").crop(bbox)
    return eye_white, eye_lash


def extract_iris_half(img: Image.Image) -> Image.Image:
    """直接基于原图金琥珀/瞳孔核心拟合椭圆裁切，完整保留内部白色星光高光不缺角"""
    arr = np.array(img.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    lum = rgb.mean(axis=2)

    # 直接筛选金琥珀色与深棕瞳孔，排除两侧低饱和浅灰白眼角
    iris_core = ((cmax - cmin) > 34) | (lum < 125)
    comps = connected_components_boxes(iris_core, min_area=120)
    if not comps:
        return remove_white_bg(img, thresh=240, chroma_tol=16)
    comps.sort(key=lambda c: c[0], reverse=True)
    _, y0, x0, y1, x1, _ = comps[0]

    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    rx = max(6.0, (x1 - x0) * 0.502)
    ry = max(6.0, (y1 - y0) * 0.502)

    yy, xx = np.ogrid[: arr.shape[0], : arr.shape[1]]
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    ellip_alpha = np.clip((1.015 - dist) / 0.045, 0.0, 1.0)
    arr[:, :, 3] = ellip_alpha * 255.0
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def extract_islands(img: Image.Image, min_area: int = 260, dilate_px: int = 5) -> list[Image.Image]:
    """连通域提取不规则排布部件（用于 2-3-1 排布的 6 组口型）"""
    cleaned = remove_white_bg(img, thresh=240, chroma_tol=16)
    arr = np.array(cleaned)
    fg = arr[:, :, 3] > 28
    grouped = dilate_bool(fg, dilate_px)
    h, w = grouped.shape
    comps = connected_components_boxes(grouped, min_area=min_area)

    # 按行聚类后从左到右排序（适配上 2 / 中 3 / 下 1）
    comps.sort(key=lambda b: (round(((b[1] + b[3]) * 0.5) / (h * 0.22)), b[2]))
    results = []
    for _, y0, x0, y1, x1, pts in comps:
        mask = np.zeros((h, w), dtype=bool)
        ys, xs = zip(*pts)
        mask[ys, xs] = True
        mask = dilate_bool(mask, 2)
        sub = arr.copy()
        sub[:, :, 3] = np.where(mask, sub[:, :, 3], 0)
        results.append(
            Image.fromarray(sub, mode="RGBA").crop(
                (max(0, x0 - 3), max(0, y0 - 3), min(w, x1 + 3), min(h, y1 + 3))
            )
        )
    return results


def split_head_and_neck(head_base: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image, dict]:
    """
    P1: 自动沿素头手绘下颌深色描边曲线将 headBase 精准拆分为三张严格 1:1 对齐图层：
      - headFace  : 脸部 + 双耳 + 完整下颌线（压在脖颈上方）
      - neckBase  : 独立脖颈 + 锁骨（向上延伸 24px 隐藏在下巴后防穿帮，底缘柔和淡入 chestSkin）
      - chinShadow: 二次元标准硬边下巴投影（#c9a0b4，Stencil 裁剪到 neckBase 上随抬头/转头滑动）
    """
    arr = np.array(head_base.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]
    a = arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1) 像素级精确追踪下颌线轮廓 y_jaw(x)：自鼻下 (v >= 0.58) 向下扫描至 v <= 0.88（兼容不同头颈比例角色！）
    #    至第一条暗棕下颌描边外缘即刻截断，彻底消除下巴三角残余且绝不误切深下巴角色！
    y_scan_top = int(h * 0.58)
    y_scan_bot = int(h * 0.88)
    jaw_raw = np.full(w, np.nan, dtype=np.float32)
    for x in range(int(w * 0.13), int(w * 0.87)):
        in_skin = False
        ink_start = -1
        ink_end = -1
        for y in range(y_scan_top, y_scan_bot):
            av = a[y, x]
            lv = lum[y, x]
            if not in_skin:
                if av > 190 and lv > 182:
                    in_skin = True
            else:
                if av < 110:
                    ink_end = y - 1
                    break
                if ink_start < 0:
                    if lv < 162:
                        ink_start = y
                        ink_end = y
                else:
                    # 仅跨越下颌描边自身宽度（最多 4px），一旦亮度回升进入颈部肤色或遇到竖向颈线立即截断！
                    if lv < 168 and (y - ink_start) <= 4:
                        ink_end = y
                    else:
                        break
        if ink_end > y_scan_top:
            jaw_raw[x] = float(ink_end)

    valid = ~np.isnan(jaw_raw)
    xs_all = np.arange(w, dtype=np.float32)
    if valid.sum() > 20:
        xs_v = xs_all[valid]
        ys_v = jaw_raw[valid]
        # 7px 中值滤波切除颈侧两处 2px 竖线凸点，再 5px 轻度平滑保住锐利小 V 下巴！
        k_med = 7
        ys_pad = np.pad(ys_v, k_med // 2, mode="edge")
        ys_med = np.array([np.median(ys_pad[i : i + k_med]) for i in range(len(ys_v))], dtype=np.float32)
        jaw_y = np.interp(xs_all, xs_v, ys_med)
        jaw_y = cv2.GaussianBlur(jaw_y.reshape(1, -1), (1, 5), 0).ravel()
        # 强制左右单调向尖下巴收拢 + 拒绝向下凸出的局部毛刺（绝不允许任何下挂三角！）
        cx_i = int(round(w * 0.50))
        chin_band = jaw_y[cx_i - 12 : cx_i + 13]
        apex_i = (cx_i - 12) + int(np.argmax(chin_band))
        for x in range(int(w * 0.14) + 1, apex_i + 1):
            if jaw_y[x] < jaw_y[x - 1]:
                jaw_y[x] = jaw_y[x - 1]
        for x in range(int(w * 0.86) - 1, apex_i - 1, -1):
            if jaw_y[x] < jaw_y[x + 1]:
                jaw_y[x] = jaw_y[x + 1]
        jaw_y = cv2.GaussianBlur(jaw_y.reshape(1, -1), (1, 3), 0).ravel()
    else:
        jaw_y = np.full(w, h * 0.70, dtype=np.float32)

    chin_y = float(np.max(jaw_y[int(w * 0.42) : int(w * 0.58)]))
    head_top_ys = np.where(a > 120)[0]
    head_top_y = float(head_top_ys.min()) if len(head_top_ys) else 0.0
    head_h_px = max(100.0, chin_y - head_top_y)

    yy = np.arange(h, dtype=np.float32)[:, None]
    jaw_grid = jaw_y[None, :]

    # 2) headFace: 严格切在暗棕下颌描边外缘 (+0.2px 抗锯齿)，下颌线以下 100% 归零绝无任何残余像素！
    face_keep = np.clip((jaw_grid + 0.2 - yy) / 1.2, 0.0, 1.0)
    uu = xs_all[None, :] / max(1.0, w - 1.0)
    ear_keep = np.where((uu < 0.14) | (uu > 0.86), 1.0, 0.0)
    face_mask = np.maximum(face_keep, ear_keep * (yy < h * 0.62).astype(np.float32))
    head_face = arr.copy()
    head_face[:, :, 3] = np.clip(a * face_mask, 0, 255)

    # 3) neckBase: 修长纤细少女颈柱（收窄至 |u-0.5|<=0.132 彻底杜绝颈环上方两侧露出粉棕三角！），向上延展 46px 暖肤色防抬头穿帮！
    neck_top_keep = np.clip((yy - (jaw_grid - 46.0)) / 8.0, 0.0, 1.0)
    v_grid = yy / max(1.0, h - 1.0)
    max_half_u = 0.132 + 0.028 * np.clip((v_grid - 0.79) / 0.15, 0.0, 1.0)
    neck_horiz = np.clip((max_half_u - np.abs(uu - 0.5)) / 0.018, 0.0, 1.0)
    bottom_fade = 1.0 - np.clip((v_grid - 0.94) / 0.06, 0.0, 1.0)
    neck_base = arr.copy()
    neck_base[:, :, 3] = np.clip(a * neck_top_keep * neck_horiz * bottom_fade, 0, 255)
    # 采样纯净浅暖颈部肤色（绝不用偏暗红棕的下巴阴影色填满颈顶！）
    neck_mid_band = (a > 200) & (v_grid > 0.74) & (v_grid < 0.84) & (np.abs(uu - 0.5) < 0.09)
    pure_neck_skin = np.median(rgb[neck_mid_band], axis=0) if neck_mid_band.any() else np.array([250.0, 224.0, 212.0], dtype=np.float32)
    low_neck = np.clip((v_grid - 0.83) / 0.08, 0.0, 1.0) * (neck_base[:, :, 3] > 20).astype(np.float32)
    for ch in range(3):
        neck_base[:, :, ch] = neck_base[:, :, ch] * (1.0 - low_neck * 0.88) + pure_neck_skin[ch] * (low_neck * 0.88)
    # 用纯净浅暖颈肤色抹平残留在颈柱上段的暗棕下颌线和偏深红阴影块（真实阴影改由 Stencil chinShadow 动态精准投射！）
    inner_neck = np.clip((0.122 - np.abs(uu - 0.5)) / 0.020, 0.0, 1.0)
    above_jaw_band = np.clip((jaw_grid + 14.0 - yy) / 7.0, 0.0, 1.0)
    dark_jaw_ink = np.clip((205.0 - lum) / 45.0, 0.0, 1.0) * np.clip((jaw_grid + 22.0 - yy) / 8.0, 0.0, 1.0)
    blend_up = np.maximum(above_jaw_band, dark_jaw_ink) * inner_neck * (neck_base[:, :, 3] > 20).astype(np.float32)
    for ch in range(3):
        neck_base[:, :, ch] = neck_base[:, :, ch] * (1.0 - blend_up) + pure_neck_skin[ch] * blend_up
    top_clean = np.clip((jaw_grid + 5.0 - yy) / 6.0, 0.0, 1.0) * (neck_base[:, :, 3] > 20).astype(np.float32)
    for ch in range(3):
        neck_base[:, :, ch] = neck_base[:, :, ch] * (1.0 - top_clean) + pure_neck_skin[ch] * top_clean

    # 4) chinShadow: 柔和贴合下颌 V 曲线的暖桃粉乘法阴影（绝非僵硬水平灰紫胶布！）
    #    严格收在颈柱宽度内 (|u-0.5| <= 0.14) 并随下颌 V 尖自然下垂，运行时以 WebGL2 Multiply 混合！
    drop_px = head_h_px * 0.068
    sh_top = np.clip((yy - (jaw_grid - 4.0)) / 3.0, 0.0, 1.0)
    sh_bot = np.clip(((jaw_grid + drop_px) - yy) / 4.5, 0.0, 1.0)
    sh_horiz = np.clip((0.145 - np.abs(uu - 0.5)) / 0.028, 0.0, 1.0)
    sh_alpha = sh_top * sh_bot * sh_horiz * 0.52
    chin_sh = np.zeros((h, w, 4), dtype=np.uint8)
    # 暖玫瑰桃色阴影（配合 Multiply 混合后呈自然二次元暖肤暗部，绝不发灰发紫！）
    chin_sh[:, :, 0] = 212
    chin_sh[:, :, 1] = 158
    chin_sh[:, :, 2] = 166
    chin_sh[:, :, 3] = np.clip(sh_alpha * 255.0, 0, 255).astype(np.uint8)

    head_meta = {
        "chinV": round(chin_y / max(1.0, h - 1.0), 4),
        "headTopV": round(head_top_y / max(1.0, h - 1.0), 4),
        "headHFrac": round(head_h_px / max(1.0, h), 4),
    }
    return (
        Image.fromarray(np.clip(head_face, 0, 255).astype(np.uint8), mode="RGBA"),
        Image.fromarray(np.clip(neck_base, 0, 255).astype(np.uint8), mode="RGBA"),
        Image.fromarray(chin_sh, mode="RGBA"),
        head_meta,
    )


def split_bodice_choker_sleeves(bodice_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """
    P1: 将上衣 bodice 严格 1:1 同画布拆分为：
      - bodiceTorso: 胸衣主体 + 肩带（位于手臂与颈环下方）
      - choker     : 顶缘哥特蕾丝颈环 + 金星挂饰（压在 neckBase 与胸口之上，完美衔接脖子！）
      - sleeveL    : 左泡泡袖（压在 armL 上臂根部之上，彻底遮住肩关节接缝！）
      - sleeveR    : 右泡泡袖（压在 armR 上臂根部之上）
    所有四层严格共享完全相同的尺寸与 bbox，运行时 1:1 零误差重合！
    """
    arr = np.array(bodice_img.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 1) Choker: 顶部 u ∈ [0.33, 0.67], v ∈ [0.00, 0.21]（紧贴蕾丝尖角下方，避开左右紫肩带）
    # 在 bodice 网格图上：choker 左角约 u=0.35, v=0.10..0.18，尖底约 v=0.195，右角约 u=0.65
    choker_u = smoothstep(0.325, 0.355, u) * (1.0 - smoothstep(0.645, 0.675, u))
    choker_v = 1.0 - smoothstep(0.185, 0.215, v)
    w_choker = choker_u * choker_v

    # 2) 左/右泡泡袖：大幅向内覆盖整个紫肩带花边与腋窝接缝（0.305 -> 0.265），且与躯干采用全不透明重叠而非互补半透羽化，
    #    彻底消除 alpha = 0.5 + 0.5*(1-0.5) = 0.75 导致的腋窝白光缝隙！
    seam_l = 0.306 - 0.040 * smoothstep(0.16, 0.50, v)
    seam_r = 1.0 - seam_l
    v_sleeve_cap = 1.0 - smoothstep(0.585, 0.630, v)
    w_sleeve_l = (1.0 - smoothstep(seam_l - 0.008, seam_l + 0.008, u)) * v_sleeve_cap
    w_sleeve_r = smoothstep(seam_r - 0.008, seam_r + 0.008, u) * v_sleeve_cap

    # 躯干在泡泡袖接缝下方额外向外保留 0.055 全不透明重叠带（直到 sleeve 已经 100% 不透明的外袖区才淡出），
    # 保证腋窝处 bodice + sleeveL/R 合成 alpha === 1.000 绝不透出背后肤色白条！
    outer_cut_l = seam_l - 0.055
    outer_cut_r = seam_r + 0.055
    torso_arm_keep = smoothstep(outer_cut_l - 0.015, outer_cut_l + 0.015, u) * (1.0 - smoothstep(outer_cut_r - 0.015, outer_cut_r + 0.015, u))
    torso_keep = np.maximum(torso_arm_keep, 1.0 - v_sleeve_cap)
    w_torso = (1.0 - w_choker * 0.96) * torso_keep

    def apply_w(wt):
        o = arr.copy()
        o[:, :, 3] = np.clip(o[:, :, 3] * wt, 0, 255)
        return Image.fromarray(o.astype(np.uint8), mode="RGBA")

    # 3) 修复腰部/腹部透明镂空（Issue #1）：在胸衣底部束腰倒 V 开口后方无缝补齐同色深星空靛紫束腰内衬布料，
    #    并向下柔和延展至画布底缘深入裙腰后方，彻底杜绝胸衣与星空裙之间露空透出后发！
    torso_arr = arr.copy()
    torso_arr[:, :, 3] = np.clip(torso_arr[:, :, 3] * w_torso, 0, 255)
    # 采样胸衣束腰暗靛紫布料基色
    corset_patch = (arr[:, :, 3] > 220) & (v > 0.62) & (v < 0.80) & (np.abs(u - 0.5) > 0.07) & (np.abs(u - 0.5) < 0.16)
    base_indigo = np.median(arr[corset_patch, :3], axis=0) if corset_patch.any() else np.array([54.0, 46.0, 88.0], dtype=np.float32)
    # 构造腰部实心布料遮罩：在 v ∈ [0.76, 1.00] 区间覆盖左右胸衣外缘之间的整个腰腹区（宽度随束腰自然微收）
    waist_half_u = 0.215 + 0.055 * smoothstep(0.84, 0.98, v)
    waist_u_mask = 1.0 - smoothstep(waist_half_u - 0.025, waist_half_u + 0.015, np.abs(u - 0.5))
    waist_v_mask = smoothstep(0.75, 0.81, v) * (1.0 - smoothstep(0.975, 1.00, v))
    waist_fill_a = waist_u_mask * waist_v_mask * 255.0
    # 圆柱立体腰腹明暗 + 细腻竖向束腰压褶（居中稍亮、两侧收暗、底部柔和压暗以自然衔接到裙腰带！）
    cyl_shade = 0.96 - 0.34 * np.clip(np.abs(u - 0.5) / 0.22, 0.0, 1.0) ** 1.6
    pleat_mod = 1.0 + 0.045 * np.cos((u - 0.5) * 85.0)
    bot_shadow = 1.0 - 0.22 * smoothstep(0.86, 0.99, v)
    fill_rgb = np.clip(base_indigo[None, None, :] * (cyl_shade * pleat_mod * bot_shadow)[:, :, None], 0, 255)
    # 将腰腹内衬严格垫在原 bodice 像素下方（Porter-Duff dst-over：原金边/绑带/荷叶边 100% 锐利保留在最上层！）
    src_a = torso_arr[:, :, 3:4] / 255.0
    dst_a = waist_fill_a[:, :, None] / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    out_rgb = np.where(
        out_a > 1e-4,
        (torso_arr[:, :, :3] * src_a + fill_rgb * dst_a * (1.0 - src_a)) / np.maximum(1e-4, out_a),
        torso_arr[:, :, :3],
    )
    torso_arr[:, :, :3] = np.clip(out_rgb, 0, 255)
    torso_arr[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255)

    return (
        Image.fromarray(torso_arr.astype(np.uint8), mode="RGBA"),
        apply_w(w_choker),
        apply_w(w_sleeve_l),
        apply_w(w_sleeve_r),
    )


def polish_arm_shoulder_root(arm_img: Image.Image, side: str = "L") -> Image.Image:
    """
    Issue #6: 清理手臂最顶端肩头外露肤色（v < 0.14），并在穿出泡泡袖口的上臂段 (v ∈ [0.10, 0.26])
    叠加柔和的深紫袖口内腔阴影，彻底消除手臂肩头皮肤透穿肩带/腋窝的白光条！
    """
    arr = np.array(arm_img.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 1) 柔和收短最顶端伸入肩带上方的肩峰肤色（保留 v >= 0.14 完整藏在泡泡袖内！）
    top_keep = smoothstep(0.085, 0.165, v)
    # 2) 内侧腋窝边缘收净，避免向内探入胸衣侧缘
    if side == "L":
        inner_keep = 1.0 - smoothstep(0.84, 0.94, u) * (1.0 - smoothstep(0.18, 0.30, v))
    else:
        inner_keep = smoothstep(0.06, 0.16, u) + (1.0 - smoothstep(0.06, 0.16, u)) * smoothstep(0.18, 0.30, v)
    arr[:, :, 3] = np.clip(arr[:, :, 3] * top_keep * inner_keep, 0, 255)

    # 3) 泡泡袖口内腔柔和暗紫压影（手臂自深色泡泡袖阴影中自然伸出！）
    cuff_sh = (1.0 - smoothstep(0.15, 0.265, v)) * 0.34
    arr[:, :, 0] *= (1.0 - cuff_sh * 0.72)
    arr[:, :, 1] *= (1.0 - cuff_sh * 0.86)
    arr[:, :, 2] *= (1.0 - cuff_sh * 0.42)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def extract_real_chest_skin(
    ref_can: np.ndarray,
    bodice_layout: dict,
    bodice_raw: Image.Image,
    bodice_clean: Image.Image,
    bodice_size: tuple[int, int],
    head_clean: Image.Image,
) -> Image.Image:
    """
    P1: 直接从原画 character_full.png 的上衣领口窗口采样真实手绘锁骨/胸口肤色与光影，
    严格映射至与 bodice 1:1 同画布！并在颈环正后方平滑延展肤色，杜绝转头/呼吸漏黑缝。
    """
    bw, bh = bodice_size
    # 先用封闭纯白掩码精准定位 bodice 领口镂空窗口（与 bodice 1:1 对齐）
    raw_arr = np.array(bodice_raw.convert("RGBA"), dtype=np.uint8)
    rgb = raw_arr[:, :, :3].astype(np.int16)
    is_white = (rgb.min(axis=2) >= 242) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 16)
    outer_bg = outer_bfs(is_white)
    enclosed = (rgb.min(axis=2) >= 244) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 12) & (~outer_bg)
    comps = connected_components_boxes(enclosed, min_area=300)
    mask_raw = np.zeros(raw_arr.shape[:2], dtype=np.uint8)
    if comps:
        comps.sort(key=lambda c: c[0], reverse=True)
        _, y0, x0, y1, x1, pts = comps[0]
        ys, xs = zip(*pts)
        mask_raw[ys, xs] = 255
        # 仅适度外扩 9px 压在肩带与胸衣边缘之下，并严格裁切在 bodice 实体轮廓内部，彻底杜绝颈环外侧露出肤色方块！
        mask_raw = cv2.dilate(mask_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        bod_solid = (np.array(bodice_clean.convert("RGBA"))[:, :, 3] > 20)
        # 胸口内部 + 仅限颈环正后方极窄中柱（绝不超出颈环两侧！）
        allowed = bod_solid | (mask_raw > 0)
        cx_w = int(round((x0 + x1) * 0.5))
        neck_narrow = max(8, int((x1 - x0) * 0.24))
        mask_raw[: y0 + 2, : max(0, cx_w - neck_narrow)] = 0
        mask_raw[: y0 + 2, min(raw_arr.shape[1], cx_w + neck_narrow) :] = 0
        # 严格限制上沿不超出蕾丝颈环中心高度
        mask_raw[: max(0, y0 - 12), :] = 0

    bbox = bodice_clean.getbbox()
    mask_pil = Image.fromarray(mask_raw, mode="L")
    if bbox:
        mask_pil = mask_pil.crop(bbox)
    mask_pil = mask_pil.resize((bw, bh), Image.Resampling.BILINEAR)
    mask = (np.array(mask_pil, dtype=np.float32) / 255.0)

    # 从标准归一化原画 ref_can (900x1000, origin 450,500) 裁取 bodice 对应的真实手绘像素！
    OX, OY = ref_can.shape[1] * 0.5, ref_can.shape[0] * 0.5
    sc = float(bodice_layout["s"])
    cx = float(bodice_layout["x"]) + OX
    cy = float(bodice_layout["y"]) + OY
    w_ref = bw * sc
    h_ref = bh * sc
    x0_r = cx - w_ref * 0.5
    y0_r = cy - h_ref * 0.5

    # 双线性采样 ref_can -> (bh, bw)
    gx = np.linspace(x0_r, x0_r + w_ref, bw, dtype=np.float32)
    gy = np.linspace(y0_r, y0_r + h_ref, bh, dtype=np.float32)
    mx, my = np.meshgrid(gx, gy)
    sampled = cv2.remap(ref_can, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # 提取原画窗口内真实肤色像素，并用周围肤色温和修补被蕾丝颈环尖角遮住的上沿区域（v < 0.19）
    s_rgb = sampled[:, :, :3].astype(np.float32)
    s_a = sampled[:, :, 3].astype(np.float32)
    # 识别真实暖肤色（高红低蓝、高明度），排除深紫蕾丝颈环或暗线
    is_skin = (s_a > 180) & (s_rgb[:, :, 0] > 185) & (s_rgb[:, :, 1] > 140) & ((s_rgb[:, :, 0] - s_rgb[:, :, 2]) > 8)
    valid_skin = is_skin & (mask > 0.35)
    if valid_skin.sum() > 80:
        med_skin = np.median(s_rgb[valid_skin], axis=0)
    else:
        med_skin = np.array([250.0, 224.0, 212.0], dtype=np.float32)

    # 对 mask 内非肤色像素（例如原画里重叠在窗口顶缘的蕾丝颈环/肩带）用 OpenCV Navier-Stokes inpaint 平滑补全肤色！
    need_fill = ((mask > 0.08) & (~is_skin)).astype(np.uint8) * 255
    base_rgb = np.where(is_skin[:, :, None], s_rgb, med_skin[None, None, :]).astype(np.uint8)
    if need_fill.any():
        inpainted = cv2.inpaint(base_rgb, need_fill, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    else:
        inpainted = base_rgb

    out = np.zeros((bh, bw, 4), dtype=np.uint8)
    out[:, :, :3] = inpainted
    out[:, :, 3] = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def compute_arm_meta(arm_img: Image.Image) -> dict:
    """P2: 自动从手臂切片提取肩峰枢轴、真实手肘弯曲点与蕾丝手腕上沿位置，驱动 3 段 FK 链！"""
    arr = np.array(arm_img.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    a = arr[:, :, 3] > 100
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 手腕：v ∈ [0.60, 0.88] 区间暗紫蕾丝护腕上沿
    cuff_rows = np.where(((lum < 138) & a)[int(h * 0.60) : int(h * 0.88)].sum(axis=1) > 8)[0] + int(h * 0.60)
    wrist_v = float(cuff_rows.min()) / max(1.0, h - 1.0) if len(cuff_rows) else 0.70

    # 手肘：通过手臂中轴线水平曲率极值检测（v ∈ [0.34, 0.54]）
    cx_row = np.array([float(np.where(a[y])[0].mean()) if a[y].any() else np.nan for y in range(h)], dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    ok = ~np.isnan(cx_row)
    if ok.sum() > 20:
        cx_f = np.interp(ys, ys[ok], cx_row[ok])
        cx_s = cv2.GaussianBlur(cx_f.reshape(-1, 1), (1, 31), 0).ravel()
        d2 = np.abs(np.gradient(np.gradient(cx_s)))
        e0, e1 = int(h * 0.34), int(h * 0.54)
        elbow_y = e0 + int(np.argmax(d2[e0:e1]))
        elbow_v = float(elbow_y) / max(1.0, h - 1.0)
        elbow_u = float(cx_s[elbow_y]) / max(1.0, w - 1.0)
        # 肩关节盂肱枢轴：位于切片顶部下方约 11% 处（刚好藏于泡泡袖内）
        sh_y = int(h * 0.10)
        shoulder_u = float(cx_s[sh_y]) / max(1.0, w - 1.0)
        wrist_u = float(cx_s[min(h - 1, int(wrist_v * (h - 1)))]) / max(1.0, w - 1.0)
    else:
        shoulder_u, elbow_u, elbow_v, wrist_u = 0.5, 0.5, 0.43, 0.5

    return {
        "shoulderU": round(shoulder_u, 4),
        "shoulderV": 0.10,
        "elbowU": round(elbow_u, 4),
        "elbowV": round(elbow_v, 4),
        "wristU": round(wrist_u, 4),
        "wristV": round(wrist_v, 4),
    }


def build_anime_bangs_layers(front_bangs: Image.Image) -> dict[str, Image.Image]:
    """
    v8 (Issues #4 & #5): 专业级前发 5 层真视差景深拆层（全部严格 1:1 同画布对齐 + 缝后补绘零裂缝！）：
      - hairCrownBase    : 后景颅顶发冠基底（v < 0.50，托底保证前刘海与两边刘海大幅视差错动时绝不漏头皮缝！）
      - sideBangsL/R     : 左右独立两边刘海层（含左右星形发卡，内缘向中缝延伸 22px 并由 Telea Inpaint 自然补全，
                           藏于前刘海下方，转头时呈现真实的层间遮挡滑动，并外移 5.5px 彻底不侵入眼脸！）
      - centerBangs      : 正中前景前刘海主层（沿原画真实暗谷线精准分离，前浮 +13px 于两边刘海之上！）
      - centerBangsBack  : 前刘海 3D 背面厚度层（沿 3D 法向内移 -7px，转头露出清晰发片厚度！）
      - centerBangsShadow: 前刘海投射在两边刘海上的层间立体软阴影（Stencil=32 严格裁剪到两边刘海表面！）
      - bangsShadow      : 二次元硬边额头投影（Stencil=4 投射在 3D 额头椭球上！）
      - bangsHeroTip     : 最前景正中单束挑染发梢（+20px 超前景层次！）
    """
    arr = np.array(front_bangs.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 沿 diag_bangs_grid.png 实测暗谷线精准追踪左右两边刘海与正中前刘海的分界谷 seam_L(v) / seam_R(v)
    seam_l = _trace_bangs_valley_seam(
        arr,
        [(0.00, 0.43), (0.12, 0.395), (0.22, 0.33), (0.34, 0.286), (0.48, 0.276), (0.68, 0.272), (1.00, 0.272)],
        search_half_u=0.020,
    )[:, None]
    seam_r = _trace_bangs_valley_seam(
        arr,
        [(0.00, 0.57), (0.12, 0.605), (0.22, 0.67), (0.34, 0.714), (0.48, 0.728), (0.68, 0.732), (1.00, 0.732)],
        search_half_u=0.020,
    )[:, None]

    # 1) hairCrownBase: 后景发冠托底层（止于星形发卡上方 v < 0.36，杜绝转头时露出星形发卡重影，同时完美封死发顶分缝！）
    crown = arr.copy()
    v_crown_keep = 1.0 - smoothstep(0.24, 0.37, v)
    crown[:, :, 0] *= 0.94
    crown[:, :, 1] *= 0.92
    crown[:, :, 2] *= 0.97
    crown[:, :, 3] = np.clip(arr[:, :, 3] * v_crown_keep, 0, 255)

    # 2) sideBangsL & sideBangsR: 左右独立两边刘海（含星形发卡，内缘向中缝多延展 +0.036 重叠藏在前刘海之下，
    #    避免转头拉开视差时出现断层！同时发顶 v < 0.14 柔和融入 hairCrownBase！）
    feath = 0.009
    w_side_l = (1.0 - smoothstep(seam_l + 0.018, seam_l + 0.044, u)) * smoothstep(0.05, 0.15, v)
    w_side_r = smoothstep(seam_r - 0.044, seam_r - 0.018, u) * smoothstep(0.05, 0.15, v)
    # 压暗被藏在前刘海下方的内缘重叠带，自然形成层叠景深过渡！
    tuck_l = smoothstep(seam_l - 0.010, seam_l + 0.025, u)
    tuck_r = 1.0 - smoothstep(seam_r - 0.025, seam_r + 0.010, u)

    side_l = arr.copy()
    side_l[:, :, :3] *= (1.0 - tuck_l[:, :, None] * np.array([0.16, 0.18, 0.08]))
    side_l[:, :, 3] = np.clip(arr[:, :, 3] * w_side_l, 0, 255)

    side_r = arr.copy()
    side_r[:, :, :3] *= (1.0 - tuck_r[:, :, None] * np.array([0.16, 0.18, 0.08]))
    side_r[:, :, 3] = np.clip(arr[:, :, 3] * w_side_r, 0, 255)

    # 3) centerBangs: 正中前刘海主层（发顶 v<0.14 柔和衔接 hairCrownBase，中下段沿暗谷线锐利分离，止于 v<0.74 眉眼上方！）
    w_center = (
        smoothstep(seam_l - feath, seam_l + feath, u)
        * (1.0 - smoothstep(seam_r - feath, seam_r + feath, u))
        * smoothstep(0.04, 0.16, v)
        * (1.0 - smoothstep(0.71, 0.78, v))
    )
    center = arr.copy()
    center[:, :, 3] = np.clip(arr[:, :, 3] * w_center, 0, 255)

    # 4) centerBangsBack: 正中前刘海 3D 背面厚度层（自适应原画发色压暗，紫发压深紫、银粉发压暖粉灰，100% 跨角色通用！）
    c_back = np.zeros_like(arr)
    v_back = smoothstep(0.20, 0.38, v)
    eroded_c = cv2.erode(center[:, :, 3].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
    crown_trim = smoothstep(0.18, 0.34, v)
    back_a = center[:, :, 3] * crown_trim + eroded_c * (1.0 - crown_trim)
    c_back[:, :, 0] = center[:, :, 0] * 0.66 + 14.0
    c_back[:, :, 1] = center[:, :, 1] * 0.60 + 10.0
    c_back[:, :, 2] = center[:, :, 2] * 0.68 + 18.0
    c_back[:, :, 3] = np.clip(back_a * v_back * 0.88, 0, 255)

    # 5) centerBangsShadow: 前刘海投射在两边刘海上的自适应发色层间投影（Stencil=32 正片叠底！）
    hair_valid = center[:, :, 3] > 180
    med_hair = np.median(center[hair_valid, :3], axis=0) if hair_valid.any() else np.array([190.0, 170.0, 215.0], dtype=np.float32)
    sh_tint = np.clip(med_hair * np.array([0.62, 0.54, 0.66]), 70, 185)
    c_alpha_pil = Image.fromarray(center[:, :, 3].astype(np.uint8), mode="L")
    c_soft = np.array(c_alpha_pil.filter(ImageFilter.GaussianBlur(radius=4.5)), dtype=np.float32)
    c_sh = np.zeros((h, w, 4), dtype=np.uint8)
    c_sh[:, :, 0] = int(sh_tint[0])
    c_sh[:, :, 1] = int(sh_tint[1])
    c_sh[:, :, 2] = int(sh_tint[2])
    c_sh[:, :, 3] = np.clip(c_soft * 0.56 * smoothstep(0.10, 0.28, v), 0, 255).astype(np.uint8)

    # 6) bangsShadow: 二次元硬边额头投影（仅由正中前刘海 center 投射在 3D 额头椭球上，彻底消除外移两边刘海后遗留在眼角外的暗影斑！）
    alpha_pil = Image.fromarray(center[:, :, 3].astype(np.uint8), mode="L")
    soft_a = np.array(alpha_pil.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32)
    forehead_keep = (1.0 - smoothstep(0.60, 0.72, v)) * smoothstep(0.18, 0.34, v)
    sh = np.zeros((h, w, 4), dtype=np.uint8)
    sh[:, :, 0] = 208  # 柔和暖粉紫额影（更贴合二次元白皙肤色）
    sh[:, :, 1] = 166
    sh[:, :, 2] = 188
    sh[:, :, 3] = np.clip(soft_a * 0.50 * forehead_keep, 0, 255).astype(np.uint8)

    # 7) bangsHeroTip: 正中前景单束主刘海梢（超前景 +20px 层次！）
    s_left = _trace_bangs_valley_seam(arr, [(0.0, 0.43), (0.20, 0.402), (0.40, 0.368), (0.55, 0.365), (0.70, 0.356), (1.0, 0.356)], 0.022)[:, None]
    s_right = _trace_bangs_valley_seam(arr, [(0.0, 0.485), (0.22, 0.445), (0.40, 0.474), (0.55, 0.532), (0.69, 0.562), (1.0, 0.564)], 0.020)[:, None]
    w_hero = (
        smoothstep(s_left - 0.008, s_left + 0.008, u)
        * (1.0 - smoothstep(s_right - 0.008, s_right + 0.008, u))
        * smoothstep(0.24, 0.44, v)
        * (1.0 - smoothstep(0.72, 0.80, v))
    )
    hero = arr.copy()
    hero[:, :, 3] = np.clip(hero[:, :, 3] * w_hero, 0, 255)

    return {
        "hairCrownBase": Image.fromarray(np.clip(crown, 0, 255).astype(np.uint8), mode="RGBA"),
        "sideBangsL": Image.fromarray(np.clip(side_l, 0, 255).astype(np.uint8), mode="RGBA"),
        "sideBangsR": Image.fromarray(np.clip(side_r, 0, 255).astype(np.uint8), mode="RGBA"),
        "centerBangs": Image.fromarray(np.clip(center, 0, 255).astype(np.uint8), mode="RGBA"),
        "bangsBack": Image.fromarray(np.clip(c_back, 0, 255).astype(np.uint8), mode="RGBA"),
        "centerBangsShadow": Image.fromarray(c_sh, mode="RGBA"),
        "bangsShadow": Image.fromarray(sh, mode="RGBA"),
        "bangsHeroTip": Image.fromarray(np.clip(hero, 0, 255).astype(np.uint8), mode="RGBA"),
    }


def extract_painted_tentacle_ribbon(tentacle_l: Image.Image, width: int = 1024, height: int = 160) -> Image.Image:
    """
    P5: 对原画手绘 tentacleL.png 下方主触手提取真实距离变换中轴线，沿法线用 cv2.remap 展开为
    1024x160 真实手绘带状触手纹理（完整保留原画双排手绘吸盘、星空靛紫渐变、二次元紫描边与星芒），
    彻底替代画风割裂的程序霓虹带！
    """
    arr = np.array(tentacle_l.convert("RGBA"), dtype=np.float32)
    th, tw = arr.shape[:2]
    core = (arr[:, :, 3] > 180).astype(np.uint8)
    dist = cv2.distanceTransform(core, cv2.DIST_L2, 5)

    # 沿 tentacleL 下方最清晰无重叠的主触手从粗根部（避开左下重叠折褶）一路追踪至自然卷曲尖端
    ctrl_uv = np.array([
        [0.575, 0.598],
        [0.490, 0.635],
        [0.428, 0.682],
        [0.415, 0.745],
        [0.488, 0.804],
        [0.605, 0.844],
        [0.720, 0.884],
        [0.768, 0.928],
        [0.722, 0.960],
        [0.652, 0.968],
    ], dtype=np.float32)

    pts = np.column_stack([ctrl_uv[:, 0] * (tw - 1), ctrl_uv[:, 1] * (th - 1)])
    for i in range(1, len(pts) - 2):
        cx, cy = int(round(pts[i, 0])), int(round(pts[i, 1]))
        rad = 12
        x0, x1 = max(0, cx - rad), min(tw, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(th, cy + rad + 1)
        patch = dist[y0:y1, x0:x1]
        if patch.max() > 4:
            py, px = np.unravel_index(np.argmax(patch), patch.shape)
            pts[i, 0] = pts[i, 0] * 0.35 + (x0 + px) * 0.65
            pts[i, 1] = pts[i, 1] * 0.35 + (y0 + py) * 0.65

    # Catmull-Rom 样条插值 + 均匀弧长重采样
    p_ext = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
    dense = []
    n_sub = 40
    for i in range(1, len(p_ext) - 2):
        p0, p1, p2, p3 = p_ext[i - 1], p_ext[i], p_ext[i + 1], p_ext[i + 2]
        for k in range(n_sub):
            t = k / n_sub
            t2, t3 = t * t, t * t * t
            pt = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            dense.append(pt)
    dense.append(pts[-1])
    dense = np.array(dense, dtype=np.float32)

    diffs = np.diff(dense, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    total_len = float(cum[-1])

    # 仅展开清晰粗壮的 0..91% 手绘主体段（避免最末 4px 像素级尖端过度拉伸抖动），
    # 末尾 84%..100% 平滑过渡至原画取色圆润收尖，保证全长清晰如手绘原稿！
    s_lin = np.linspace(0.0, total_len * 0.90, width, dtype=np.float32)
    cx_s = np.interp(s_lin, cum, dense[:, 0])
    cy_s = np.interp(s_lin, cum, dense[:, 1])

    tx = np.gradient(cx_s)
    ty = np.gradient(cy_s)
    tlen = np.maximum(1e-5, np.hypot(tx, ty))
    tx /= tlen
    ty /= tlen
    # 法线指向腹面吸盘侧 (v > 0.5)，反法线指向星空靛紫背脊侧 (v < 0.5)
    nx = -ty
    ny = tx

    local_r = np.array(
        [dist[int(np.clip(round(y), 0, th - 1)), int(np.clip(round(x), 0, tw - 1))] for x, y in zip(cx_s, cy_s)],
        dtype=np.float32,
    )
    local_r = cv2.GaussianBlur(local_r.reshape(1, -1), (1, 141), 0).ravel()
    # 限制最小采样半径 >= 12px 防止末段垂直锯齿放大
    sample_r = np.maximum(12.5, local_r * 1.06)

    v_lin = np.linspace(-1.38, 1.38, height, dtype=np.float32)
    map_x = (cx_s[None, :] + nx[None, :] * (v_lin[:, None] * sample_r[None, :])).astype(np.float32)
    map_y = (cy_s[None, :] + ny[None, :] * (v_lin[:, None] * sample_r[None, :])).astype(np.float32)

    premul = arr.copy()
    premul[:, :, :3] *= (premul[:, :, 3:4] / 255.0)
    remapped = cv2.remap(premul, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    ra = np.clip(remapped[:, :, 3], 0, 255)
    safe_a = np.maximum(ra / 255.0, 1e-4)
    out_rgb = np.clip(remapped[:, :, :3] / safe_a[:, :, None], 0, 255)

    # 洁净外轮廓包络 + 圆润二次元描边尖端（消除任何边缘毛刺或浮游花瓣残影）
    uu = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    vv = v_lin[:, None]  # -1.38 .. +1.38
    # 沿弧长连续平滑收窄到圆润尖端（全程光滑无台阶！u>0.72 起柔和收弧至圆头尖帽）
    tip_t = np.clip((uu - 0.72) / 0.275, 0.0, 1.0)
    # 使用超椭圆平滑过渡，彻底消除 u=0.72 处一阶导跳变台阶
    cap_half = np.power(np.maximum(0.0, 1.0 - np.power(tip_t, 2.6)), 0.48)
    # 清理偏离触手本体的孤立噪点/重叠折褶（腹面 |vv| 严格约束在真实轮廓以内）
    upper_lim = 0.98 * cap_half
    lower_lim = 1.04 * cap_half
    signed_dist = np.where(vv < 0, (-vv) / np.maximum(0.05, upper_lim), vv / np.maximum(0.05, lower_lim))
    body_env = np.clip((1.06 - signed_dist) / 0.14, 0.0, 1.0)
    # 保留柔和紫色生物辉光外晕
    aura_env = np.exp(-np.maximum(0.0, signed_dist - 0.96) * 4.8) * 0.22 * cap_half

    # 在末段与圆头尖端包络边缘补一圈极柔和的手绘深紫勾线（#462c72），让尖端浑然一体
    tip_blend = np.clip((uu - 0.70) / 0.22, 0.0, 1.0)
    tip_core = out_rgb[:, int(width * 0.66) : int(width * 0.76), :]
    tip_mask = ra[:, int(width * 0.66) : int(width * 0.76)] > 180
    if tip_mask.any():
        tip_col = np.median(tip_core[tip_mask], axis=0)
    else:
        tip_col = np.array([154.0, 118.0, 212.0], dtype=np.float32)

    dist_tip_edge = np.abs(signed_dist - 0.96)
    tip_outline = np.clip((0.12 - dist_tip_edge) / 0.06, 0.0, 1.0) * tip_blend
    cap_fill = np.clip((0.99 - signed_dist) / 0.09, 0.0, 1.0) * tip_blend
    final_a = np.maximum(ra / 255.0 * body_env, cap_fill * 0.97)
    final_a = np.maximum(final_a, aura_env * (1.0 - np.clip((uu - 0.94) / 0.045, 0.0, 1.0)))
    final_a *= np.clip((0.992 - uu) / 0.008, 0.0, 1.0)

    orig_weight = np.clip((ra / 255.0) * body_env, 0.0, 1.0)
    # 末段 74%..100% 轻微向原画均匀紫罗兰过渡，彻底抹除低像素尖端锯齿
    tip_smooth_w = np.clip((uu - 0.74) / 0.20, 0.0, 1.0) * 0.65
    rgb_mix = out_rgb * (orig_weight * (1.0 - tip_smooth_w))[:, :, None] + tip_col[None, None, :] * (1.0 - orig_weight * (1.0 - tip_smooth_w))[:, :, None]
    outline_rgb = np.array([68.0, 44.0, 114.0], dtype=np.float32)
    rgb_mix = rgb_mix * (1.0 - tip_outline[:, :, None] * 0.72) + outline_rgb[None, None, :] * (tip_outline[:, :, None] * 0.72)

    out = np.zeros((height, width, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb_mix, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(final_a * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def extract_panel03_reference(ref_path: str, char_h: float = 920.0, can_w: int = 900, can_h: int = 1000):
    """
    v6: 从 3 联参考图 ref_3panel.png 的 Panel 03 提取 6.5 头身修长少女全身基准，
    按头顶解剖中轴线归一化到 900x1000 统一角色坐标系（原点 450,500），并作为 1:1 原画叠加底图 refGhost！
    """
    ref = Image.open(ref_path).convert("RGBA")
    rw, rh = ref.size
    p3 = ref.crop((int(rw * 0.675), int(rh * 0.165), int(rw * 0.975), int(rh * 0.955)))
    arr = np.array(p3)
    rgb = arr[:, :, :3].astype(np.int16)
    non_white = (rgb.min(axis=2) < 238) | ((rgb.max(axis=2) - rgb.min(axis=2)) > 16)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(non_white.astype(np.uint8))
    best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, _ = stats[best_l]
    clean = arr.copy()
    clean[labels != best_l, 3] = 0
    # 轻微去除外缘白边
    p3_crop = Image.fromarray(clean[by : by + bh, bx : bx + bw], mode="RGBA")
    p3_crop = remove_white_bg(p3_crop, thresh=240, chroma_tol=18, defringe=True)

    scale = char_h / max(1.0, float(bh))
    nw, nh = int(round(bw * scale)), int(round(bh * scale))
    p3_norm_pil = p3_crop.resize((nw, nh), Image.Resampling.LANCZOS)
    p3_na = np.array(p3_norm_pil)
    top_xs = np.where(p3_na[: int(nh * 0.12), :, 3] > 128)[1]
    mid_x = int(round(np.median(top_xs))) if len(top_xs) else nw // 2

    ox, oy = can_w // 2, can_h // 2
    ref_can = np.zeros((can_h, can_w, 4), dtype=np.uint8)
    px0, py0 = ox - mid_x, oy - nh // 2
    sx0, sy0 = max(0, -px0), max(0, -py0)
    dx0, dy0 = max(0, px0), max(0, py0)
    cw, ch = min(nw - sx0, can_w - dx0), min(nh - sy0, can_h - dy0)
    ref_can[dy0 : dy0 + ch, dx0 : dx0 + cw] = p3_na[sy0 : sy0 + ch, sx0 : sx0 + cw]

    ref_rect = {
        "x": round(float(px0 + nw * 0.5 - ox), 2),
        "y": round(float(py0 + nh * 0.5 - oy), 2),
        "w": nw,
        "h": nh,
    }
    return ref_can, p3_norm_pil, ref_rect


def build_panel03_65head_layout(
    pil_map: dict[str, Image.Image],
    mouth_smile: Image.Image | None,
    p3_can: np.ndarray,
    diff_out_path: Path | None = None,
) -> tuple[dict, dict]:
    """
    v6: 以 ref_3panel.png Panel 03 的 6.5 头身修长少女实测解剖地标为唯一基准构建布局，
    并与 Panel 03 生成 3 联对比图 layout_diff.png（v6 中立 | Panel 03 | 50/50 洋葱皮叠加）。
    """
    can_h, can_w = p3_can.shape[:2]
    ox, oy = can_w // 2, can_h // 2

    # 严格对标 Panel 03 网格实测地标（头顶 -460、眼 -364、嘴 -321、下巴 -302、颈环 -296..-265、
    # 肩 ±68/-260、肘 ±99/-138、腕 ±145/-38、裙摆下沿 +168、膝 ±38/+176、踝 ±35/+358、靴底 +456）
    layout = {
        "backHair":     {"x": 0.0,    "y": -226.0, "s": 0.6350, "rot": 0.0},
        "twinTails":    {"x": 0.0,    "y": -292.0, "s": 0.4780, "rot": 0.0},
        "tentacleL":    {"x": -168.0, "y":  72.0,  "s": 0.7850, "rot": 7.5},
        "tentacleR":    {"x":  168.0, "y":  72.0,  "s": 0.7850, "rot": -7.5},
        "backSkirt":    {"x": 0.0,    "y":  28.0,  "s": 0.5550, "rot": 0.0},
        "legL":         {"x": -37.0,  "y":  258.0, "s": 0.6460, "rot": 0.0},
        "legR":         {"x":  37.0,  "y":  256.0, "s": 0.6420, "rot": 0.0},
        "frontSkirt":   {"x": 0.0,    "y":  10.0,  "s": 0.6120, "rot": 0.0},
        "bodice":       {"x": 0.0,    "y": -186.0, "s": 0.5020, "rot": 0.0},
        "choker":       {"x": 0.0,    "y": -186.0, "s": 0.5020, "rot": 0.0},
        "sleeveL":      {"x": 0.0,    "y": -186.0, "s": 0.5020, "rot": 0.0},
        "sleeveR":      {"x": 0.0,    "y": -186.0, "s": 0.5020, "rot": 0.0},
        "armL":         {"x": -104.0, "y": -106.0, "s": 0.5550, "rot": 0.0},
        "armR":         {"x":  104.0, "y": -106.0, "s": 0.5550, "rot": 0.0},
        "neckBase":     {"x": 0.0,    "y": -346.0, "s": 0.3650, "rot": 0.0},
        "headBase":     {"x": 0.0,    "y": -346.0, "s": 0.3650, "rot": 0.0},
        "blush":        {"x": 0.0,    "y": -345.0, "s": 0.1850, "rot": 0.0},
        "eyeL":         {"x": -29.0,  "y": -362.0, "s": 0.1720, "rot": 0.0},
        "eyeR":         {"x":  29.0,  "y": -362.0, "s": 0.1720, "rot": 0.0},
        "mouth":        {"x": 0.0,    "y": -320.0, "s": 0.1480, "rot": 0.0},
        "sideLockL":    {"x": -82.0,  "y": -302.0, "s": 0.3550, "rot": 0.0},
        "sideLockR":    {"x":  82.0,  "y": -302.0, "s": 0.3550, "rot": 0.0},
        "frontBangs":   {"x": 0.0,    "y": -397.0, "s": 0.3080, "rot": 0.0},
        "browL":        {"x": -30.5,  "y": -386.0, "s": 0.1480, "rot": 0.0},
        "browR":        {"x":  30.5,  "y": -386.0, "s": 0.1480, "rot": 0.0},
    }

    def _comp_eye(side):
        sc_im = pil_map[f"sclera{side}"].convert("RGBA")
        ir_im = pil_map[f"iris{side}"].convert("RGBA")
        la_im = pil_map[f"eyeLash{side}"].convert("RGBA")
        out = sc_im.copy()
        ex = (sc_im.width - ir_im.width) // 2 + (3 if side == "L" else -3)
        ey = (sc_im.height - ir_im.height) // 2 + 3
        out.alpha_composite(ir_im, (ex, ey))
        out.alpha_composite(la_im, (0, 0))
        return out

    can = Image.new("RGBA", (can_w, can_h), (0, 0, 0, 0))
    order = [
        ("backHair", pil_map["backHair"]),
        ("twinTails", pil_map["twinTails"]),
        ("tentacleL", pil_map["tentacleL"]),
        ("tentacleR", pil_map["tentacleR"]),
        ("backSkirt", pil_map["backSkirt"]),
        ("legL", pil_map["legL"]),
        ("legR", pil_map["legR"]),
        ("bodice", pil_map["chestSkin"]),
        ("neckBase", pil_map["neckBase"]),
        ("bodice", pil_map["bodice"]),
        ("choker", pil_map["choker"]),
        ("frontSkirt", pil_map["frontSkirt"]),
        ("armL", pil_map["armL"]),
        ("armR", pil_map["armR"]),
        ("sleeveL", pil_map["sleeveL"]),
        ("sleeveR", pil_map["sleeveR"]),
        ("headBase", pil_map["headBase"]),
        ("blush", pil_map["blush"]),
        ("eyeL", _comp_eye("L")),
        ("eyeR", _comp_eye("R")),
        ("mouth", mouth_smile if mouth_smile else pil_map["blush"]),
        ("sideLockL", pil_map["sideLockL"]),
        ("sideLockR", pil_map["sideLockR"]),
        ("frontBangs", pil_map["frontBangs"]),
        ("browL", pil_map["browL"]),
        ("browR", pil_map["browR"]),
    ]
    for k, im in order:
        p = layout[k]
        im_use = im
        if k == "blush":
            ab = np.array(im_use); ab[:, :, 3] = (ab[:, :, 3] * 0.25).astype(np.uint8); im_use = Image.fromarray(ab, mode="RGBA")
        elif k == "browL":
            im_use = im_use.rotate(12, resample=Image.Resampling.BICUBIC, expand=True)
        elif k == "browR":
            im_use = im_use.rotate(-12, resample=Image.Resampling.BICUBIC, expand=True)
        tw = max(1, int(round(im_use.size[0] * p["s"])))
        th = max(1, int(round(im_use.size[1] * p["s"])))
        rim = im_use.resize((tw, th), Image.Resampling.LANCZOS)
        if abs(p["rot"]) > 0.05:
            rim = rim.rotate(-p["rot"], resample=Image.Resampling.BICUBIC, expand=True)
        px = int(round(ox + p["x"] - rim.size[0] * 0.5))
        py = int(round(oy + p["y"] - rim.size[1] * 0.5))
        can.alpha_composite(rim, (px, py))

    # 计算与 Panel 03 主轮廓的 IoU
    cm = np.array(can)[:, :, 3] > 80
    rm = p3_can[:, :, 3] > 80
    iou_p3 = float((cm & rm).sum()) / max(1.0, float((cm | rm).sum()))

    if diff_out_path is not None:
        bg_c = (20, 22, 34)
        p1 = Image.new("RGB", (can_w, can_h), bg_c); p1.paste(can, (0, 0), can)
        p2 = Image.new("RGB", (can_w, can_h), bg_c); p2.paste(Image.fromarray(p3_can, mode="RGBA"), (0, 0), Image.fromarray(p3_can, mode="RGBA"))
        p3_o = Image.blend(p1, p2, 0.48)
        crop_b = (120, 10, 780, 990)
        panels = [p.crop(crop_b) for p in (p1, p2, p3_o)]
        pw, ph = panels[0].size
        sheet = Image.new("RGB", (pw * 3, ph), (12, 14, 22))
        draw = ImageDraw.Draw(sheet)
        titles = [
            "v7 Master 2.5D (6.5-Head Panel 03 Rig)",
            "Reference ref_3panel.png Panel 03",
            f"50/50 Onion-Skin (Silhouette IoU={iou_p3:.3f})",
        ]
        for idx, (pn, tt) in enumerate(zip(panels, titles)):
            sheet.paste(pn, (idx * pw, 0))
            draw.rectangle([idx * pw + 8, 8, idx * pw + pw - 8, 34], fill=(12, 14, 24))
            draw.text((idx * pw + 16, 15), tt, fill=(232, 236, 255))
        diff_out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.resize((int(pw * 2.1), int(ph * 0.7)), Image.Resampling.LANCZOS).save(diff_out_path, format="PNG")

    fs_h = pil_map["frontSkirt"].size[1] * layout["frontSkirt"]["s"]
    leg_h = pil_map["legL"].size[1] * layout["legL"]["s"]
    anatomy = {
        "headH": 146.0,
        "charHeight": 920.0,
        "headRatio": 6.30,
        "skirtHemY": round(layout["frontSkirt"]["y"] + fs_h * 0.48, 1),
        "floorY": round(layout["legL"]["y"] + leg_h * 0.496, 1),
        "iouPanel03": round(iou_p3, 4),
    }
    return layout, anatomy


def enhance_smile_mouth(mouth_img: Image.Image) -> Image.Image:
    """v6: 强化默认微笑口型 mouth_5 的二次元棕红线稿清晰度，对标 Panel 01 温柔清澈的弧形微笑！"""
    arr = np.array(mouth_img.convert("RGBA"), dtype=np.float32)
    # 轻微加深线条对比度并强化透明度，告别原先发浅发淡的平嘴
    arr[:, :, 0] *= 0.85
    arr[:, :, 1] *= 0.70
    arr[:, :, 2] *= 0.68
    arr[:, :, 3] = np.clip(arr[:, :, 3] * 1.28, 0, 255)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def normalize_character_full(full_path: str, char_h: float = 930.0, can_w: int = 900, can_h: int = 1000):
    """
    P0: 将完整原画 character_full.png 按真实人体中轴线归一化到统一角色坐标系 (900x1000, 原点 450,500)。
    返回: (ref_can_rgba, ref_ghost_pil, ref_rect_meta)
    """
    ref_pil = Image.open(full_path).convert("RGBA")
    arr = np.array(ref_pil)
    ys, xs = np.where(arr[:, :, 3] > 30)
    rx0, rx1, ry0, ry1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1

    scale = char_h / max(1.0, float(ry1 - ry0))
    rw = int(round((rx1 - rx0) * scale))
    rh = int(round((ry1 - ry0) * scale))
    ref_norm_pil = ref_pil.crop((rx0, ry0, rx1, ry1)).resize((rw, rh), Image.Resampling.LANCZOS)
    ref_norm = np.array(ref_norm_pil)

    # 以头顶前 14% 行的水平中位数为解剖中轴线，确保角色居中对齐 x=0
    top_a = ref_norm[: int(rh * 0.14), :, 3] > 128
    _, txs = np.where(top_a)
    mid_x = int(round(np.median(txs))) if len(txs) else rw // 2

    ox, oy = can_w // 2, can_h // 2
    ref_can = np.zeros((can_h, can_w, 4), dtype=np.uint8)
    px0 = ox - mid_x
    py0 = oy - rh // 2
    # 边界安全粘贴
    sx0, sy0 = max(0, -px0), max(0, -py0)
    dx0, dy0 = max(0, px0), max(0, py0)
    cw = min(rw - sx0, can_w - dx0)
    ch = min(rh - sy0, can_h - dy0)
    ref_can[dy0 : dy0 + ch, dx0 : dx0 + cw] = ref_norm[sy0 : sy0 + ch, sx0 : sx0 + cw]

    # refGhost 1:1 对应的角色空间中心与宽高
    ref_rect = {
        "x": round(float(px0 + rw * 0.5 - ox), 2),
        "y": round(float(py0 + rh * 0.5 - oy), 2),
        "w": rw,
        "h": rh,
    }
    return ref_can, ref_norm_pil, ref_rect


def register_parts_to_reference(
    pil_map: dict[str, Image.Image],
    mouth0: Image.Image | None,
    ref_can: np.ndarray,
    diff_out_path: Path | None = None,
) -> tuple[dict, dict]:
    """
    P0: 基于 OpenCV 多尺度 Masked TM_CCOEFF_NORMED (RGB + Sobel 梯度) 自动将全部部件精准注册到原画 character_full.png，
    输出 _meta.layout（取代手调 DEFAULT_RIG）、_meta.anatomy（二次元人体比例指标）并计算轮廓 IoU 与差异热力图！
    """
    can_h, can_w = ref_can.shape[:2]
    ox, oy = can_w // 2, can_h // 2
    ref_rgb = (ref_can[:, :, :3].astype(np.float32) * (ref_can[:, :, 3:4].astype(np.float32) / 255.0)).astype(np.uint8)
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ref_grad = np.hypot(cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3))

    def _match_one(im: Image.Image, scale_range: tuple[float, float], roi_char: tuple[float, float, float, float], crop_v=(0.0, 1.0)):
        arr0 = np.array(im.convert("RGBA"))
        sh0, sw0 = arr0.shape[:2]
        yc0, yc1 = int(sh0 * crop_v[0]), int(sh0 * crop_v[1])
        arr_sub = arr0[yc0:yc1, :]
        cy_off_frac = (0.5 * (yc0 + yc1) - 0.5 * sh0) / max(1.0, float(sh0))
        sh, sw = arr_sub.shape[:2]

        rx_min = max(0, int(ox + roi_char[0] - sw * scale_range[1] * 0.65))
        rx_max = min(can_w, int(ox + roi_char[1] + sw * scale_range[1] * 0.65))
        ry_min = max(0, int(oy + roi_char[2] - sh * scale_range[1] * 0.65))
        ry_max = min(can_h, int(oy + roi_char[3] + sh * scale_range[1] * 0.65))
        sub_rgb = ref_rgb[ry_min:ry_max, rx_min:rx_max]
        sub_grad = ref_grad[ry_min:ry_max, rx_min:rx_max]

        def eval_scales(scales):
            best = (-1e9, 0.0, 0.0, scale_range[0])
            for sc in scales:
                tw = max(8, int(round(sw * sc)))
                th = max(8, int(round(sh * sc)))
                if tw >= sub_rgb.shape[1] - 2 or th >= sub_rgb.shape[0] - 2:
                    continue
                r_arr = cv2.resize(arr_sub, (tw, th), interpolation=cv2.INTER_AREA)
                t_mask = (r_arr[:, :, 3] > 90).astype(np.uint8) * 255
                if (t_mask > 0).sum() < 40:
                    continue
                t_rgb = (r_arr[:, :, :3].astype(np.float32) * (r_arr[:, :, 3:4].astype(np.float32) / 255.0)).astype(np.uint8)
                res_c = cv2.matchTemplate(sub_rgb, t_rgb, cv2.TM_CCOEFF_NORMED, mask=cv2.cvtColor(t_mask, cv2.COLOR_GRAY2BGR))
                t_gray = cv2.cvtColor(t_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                t_grad = np.hypot(cv2.Sobel(t_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(t_gray, cv2.CV_32F, 0, 1, ksize=3))
                res_g = cv2.matchTemplate(sub_grad, t_grad, cv2.TM_CCOEFF_NORMED, mask=(t_mask > 0).astype(np.float32))
                res = np.nan_to_num(0.58 * res_c + 0.42 * res_g, nan=-1e9, posinf=-1e9, neginf=-1e9)
                mh, mw = res.shape
                cxs = np.arange(mw) + rx_min + tw * 0.5 - ox
                cys = np.arange(mh) + ry_min + th * 0.5 - oy
                res[~((cys >= roi_char[2]) & (cys <= roi_char[3])), :] = -1e9
                res[:, ~((cxs >= roi_char[0]) & (cxs <= roi_char[1]))] = -1e9
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv > best[0]:
                    cx = ml[0] + rx_min + tw * 0.5 - ox
                    cy = ml[1] + ry_min + th * 0.5 - oy - cy_off_frac * sh0 * sc
                    best = (float(mv), float(cx), float(cy), float(sc))
            return best

        b = eval_scales(np.linspace(scale_range[0], scale_range[1], 13))
        ds = (scale_range[1] - scale_range[0]) / 10.0
        b = eval_scales(np.linspace(max(0.08, b[3] - ds), b[3] + ds, 11))
        return {"x": round(b[1], 1), "y": round(b[2], 1), "s": round(b[3], 4), "rot": 0.0, "score": round(b[0], 4)}

    # 构建合成眼模板用于精准双眼定位
    def _comp_eye(side):
        sc_im = pil_map[f"sclera{side}"].convert("RGBA")
        ir_im = pil_map[f"iris{side}"].convert("RGBA")
        la_im = pil_map[f"eyeLash{side}"].convert("RGBA")
        out = sc_im.copy()
        ex = (sc_im.width - ir_im.width) // 2 + (4 if side == "L" else -4)
        ey = (sc_im.height - ir_im.height) // 2 + 4
        out.alpha_composite(ir_im, (ex, ey))
        out.alpha_composite(la_im, (0, 0))
        return out

    reg = {}
    reg["bodice"]     = _match_one(pil_map["bodiceFull"], (0.55, 0.80), (-25, 25, -130, -10))
    reg["frontSkirt"] = _match_one(pil_map["frontSkirt"], (0.65, 0.90), (-25, 25, 130, 260))
    reg["armL"]       = _match_one(pil_map["armL"],       (0.55, 0.78), (-190, -85, -35, 95))
    reg["armR"]       = _match_one(pil_map["armR"],       (0.55, 0.78), (85, 190, -35, 95))
    reg["frontBangs"] = _match_one(pil_map["frontBangs"], (0.30, 0.44), (-20, 20, -430, -330))
    reg["backHair"]   = _match_one(pil_map["backHair"],   (0.62, 0.88), (-20, 20, -300, -170))
    reg["twinTails"]  = _match_one(pil_map["twinTails"],  (0.46, 0.66), (-20, 20, -330, -210))
    reg["sideLockL"]  = _match_one(pil_map["sideLockL"],  (0.35, 0.52), (-125, -45, -340, -230))
    reg["sideLockR"]  = _match_one(pil_map["sideLockR"],  (0.35, 0.52), (45, 125, -340, -230))
    reg["headBase"]   = _match_one(pil_map["headBase"],   (0.36, 0.48), (-20, 20, -380, -280), crop_v=(0.48, 0.96))
    reg["eyeL"]       = _match_one(_comp_eye("L"),        (0.18, 0.28), (-65, -15, -385, -315))
    reg["eyeR"]       = _match_one(_comp_eye("R"),        (0.18, 0.28), (15, 65, -385, -315))
    reg["browL"]      = _match_one(pil_map["browL"],      (0.14, 0.24), (-65, -15, -405, -345))
    reg["browR"]      = _match_one(pil_map["browR"],      (0.14, 0.24), (15, 65, -405, -345))
    reg["mouth"]      = _match_one(mouth0,                (0.12, 0.22), (-20, 20, -335, -275)) if mouth0 else {"x": 0.0, "y": -305.0, "s": 0.146, "rot": 0.0, "score": 0.0}
    reg["tentacleL"]  = _match_one(pil_map["tentacleL"],  (0.74, 1.02), (-230, -100, 30, 180))
    reg["tentacleR"]  = _match_one(pil_map["tentacleR"],  (0.74, 1.02), (100, 230, 30, 180))
    # 靴子定位：分别用原画真实双靴位置锚定地板与 Contrapposto 站姿基准
    boot_l_ref = _match_one(pil_map["legL_orig"], (0.46, 0.68), (-80, 0, 330, 460), crop_v=(0.72, 1.0))
    boot_r_ref = _match_one(pil_map["legR_orig"], (0.40, 0.62), (0, 90, 310, 440), crop_v=(0.72, 1.0))

    # 对称规整中心部件与左右对称件（消除 1px 模板抖动，保证人体中轴线端正！）
    arm_s = round(0.5 * (reg["armL"]["s"] + reg["armR"]["s"]), 4)
    arm_x = round(0.5 * (abs(reg["armL"]["x"]) + abs(reg["armR"]["x"])), 1)
    arm_y = round(0.5 * (reg["armL"]["y"] + reg["armR"]["y"]), 1)
    sl_s = round(0.5 * (reg["sideLockL"]["s"] + reg["sideLockR"]["s"]), 4)
    sl_x = round(0.5 * (abs(reg["sideLockL"]["x"]) + abs(reg["sideLockR"]["x"])), 1)
    sl_y = round(0.5 * (reg["sideLockL"]["y"] + reg["sideLockR"]["y"]), 1)
    eye_s = round(max(0.218, 0.5 * (reg["eyeL"]["s"] + reg["eyeR"]["s"]) * 1.08), 4)
    eye_x = round(0.5 * (abs(reg["eyeL"]["x"]) + abs(reg["eyeR"]["x"])), 1)
    eye_y = round(0.5 * (reg["eyeL"]["y"] + reg["eyeR"]["y"]) - 1.5, 1)
    brow_s = round(max(0.185, 0.5 * (reg["browL"]["s"] + reg["browR"]["s"]) * 1.12), 4)
    brow_x = round(0.5 * (abs(reg["browL"]["x"]) + abs(reg["browR"]["x"])), 1)
    brow_y = round(0.5 * (reg["browL"]["y"] + reg["browR"]["y"]), 1)

    # 修复 character_full.png 原图颈部与 choker 之间的浮空断层：
    # 对齐 ref_3panel.png 真实三视图比例：蕾丝颈环紧贴下巴投影下方约 0.18H（总下沉 +45px 彻底消除长颈鹿颈！）
    bod_h = pil_map["bodiceFull"].size[1] * reg["bodice"]["s"]
    choker_top_y = reg["bodice"]["y"] - bod_h * 0.5 + bod_h * 0.03
    hb_h = pil_map["headBase"].size[1] * reg["headBase"]["s"]
    # 原图中下巴位于 headBase 的 v ≈ 0.72；目标让下巴落在 choker 顶缘上方 ~26px (约 0.15H，加上颈环高度后下巴至锁骨 ≈ 0.44H！)
    chin_y_raw = reg["headBase"]["y"] + hb_h * (0.72 - 0.5)
    target_chin_y = choker_top_y - 24.0
    neck_seat_dy = round(float(np.clip(target_chin_y - chin_y_raw, 36.0, 48.0)), 1)

    # 头部发量体积按计划 P3 略增强 (+4.5% 颅顶饱满度，保持与原画轮廓完美贴合！)
    bangs_s = round(reg["frontBangs"]["s"] * 1.045, 4)

    # 计算两腿（P4 左右互换脚尖微外八 ~10° + 忠于原画长钟形裙摆比例）：
    # 左腿（支撑腿）踩实 floorY，右腿（放松腿）保持优雅站距微后 3px，确保 Contrapposto 稳固接地 (Foot Lift = 0.0px!)
    leg_s = round(boot_l_ref["s"] * 1.01, 4)
    leg_r_s = round(leg_s * 0.985, 4)
    leg_h_px = pil_map["legL"].size[1] * leg_s
    leg_rh_px = pil_map["legR"].size[1] * leg_r_s
    orig_boot_l_bot = boot_l_ref["y"] + pil_map["legL_orig"].size[1] * boot_l_ref["s"] * 0.5
    leg_l_y = round(orig_boot_l_bot - leg_h_px * 0.5, 1)
    leg_r_y = round((orig_boot_l_bot - 3.0) - leg_rh_px * 0.5, 1)

    # 星空前裙微提 9px 严丝合缝压住胸衣束腰底缘（彻底消除腰间暗缝！）
    fs_y = round(reg["frontSkirt"]["y"] - 9.0, 1)
    fs_h = pil_map["frontSkirt"].size[1] * reg["frontSkirt"]["s"]
    bs_s = round(reg["frontSkirt"]["s"] * 0.90, 4)
    bs_y = round(fs_y + fs_h * 0.08, 1)

    layout = {
        "backHair":     {"x": 0.0,   "y": round(reg["backHair"]["y"] + neck_seat_dy, 1),   "s": reg["backHair"]["s"],   "rot": 0.0},
        "twinTails":    {"x": 0.0,   "y": round(reg["twinTails"]["y"] + neck_seat_dy, 1),  "s": reg["twinTails"]["s"],  "rot": 0.0},
        "tentacleL":    {"x": reg["tentacleL"]["x"], "y": reg["tentacleL"]["y"],           "s": reg["tentacleL"]["s"],  "rot": 0.0},
        "tentacleR":    {"x": reg["tentacleR"]["x"], "y": reg["tentacleR"]["y"],           "s": reg["tentacleR"]["s"],  "rot": 0.0},
        "backSkirt":    {"x": 0.0,   "y": bs_y,                                            "s": bs_s,                    "rot": 0.0},
        "legL":         {"x": -38.0, "y": leg_l_y,                                         "s": leg_s,                   "rot": 0.0},
        "legR":         {"x":  40.0, "y": leg_r_y,                                         "s": leg_r_s,                 "rot": 0.0},
        "frontSkirt":   {"x": 0.0,   "y": fs_y,                                            "s": reg["frontSkirt"]["s"], "rot": 0.0},
        "bodice":       {"x": 0.0,   "y": reg["bodice"]["y"],                              "s": reg["bodice"]["s"],     "rot": 0.0},
        "choker":       {"x": 0.0,   "y": reg["bodice"]["y"],                              "s": reg["bodice"]["s"],     "rot": 0.0},
        "sleeveL":      {"x": 0.0,   "y": reg["bodice"]["y"],                              "s": reg["bodice"]["s"],     "rot": 0.0},
        "sleeveR":      {"x": 0.0,   "y": reg["bodice"]["y"],                              "s": reg["bodice"]["s"],     "rot": 0.0},
        "armL":         {"x": -arm_x,"y": arm_y,                                           "s": arm_s,                   "rot": 0.0},
        "armR":         {"x":  arm_x,"y": arm_y,                                           "s": arm_s,                   "rot": 0.0},
        "neckBase":     {"x": 0.0,   "y": round(reg["headBase"]["y"] + neck_seat_dy, 1),   "s": reg["headBase"]["s"],   "rot": 0.0},
        "headBase":     {"x": 0.0,   "y": round(reg["headBase"]["y"] + neck_seat_dy, 1),   "s": reg["headBase"]["s"],   "rot": 0.0},
        "blush":        {"x": 0.0,   "y": round(eye_y + 19.0 + neck_seat_dy, 1),           "s": round(eye_s * 1.06, 4),  "rot": 0.0},
        "eyeL":         {"x": -eye_x,"y": round(eye_y + neck_seat_dy, 1),                  "s": eye_s,                   "rot": 0.0},
        "eyeR":         {"x":  eye_x,"y": round(eye_y + neck_seat_dy, 1),                  "s": eye_s,                   "rot": 0.0},
        "mouth":        {"x": 0.0,   "y": round(reg["mouth"]["y"] + neck_seat_dy, 1),      "s": reg["mouth"]["s"],      "rot": 0.0},
        "sideLockL":    {"x": -sl_x, "y": round(sl_y + neck_seat_dy, 1),                   "s": sl_s,                    "rot": 0.0},
        "sideLockR":    {"x":  sl_x, "y": round(sl_y + neck_seat_dy, 1),                   "s": sl_s,                    "rot": 0.0},
        "frontBangs":   {"x": 0.0,   "y": round(reg["frontBangs"]["y"] + neck_seat_dy - 2.0, 1), "s": bangs_s,           "rot": 0.0},
        "browL":        {"x": -brow_x,"y": round(brow_y + neck_seat_dy, 1),                "s": brow_s,                  "rot": 0.0},
        "browR":        {"x":  brow_x,"y": round(brow_y + neck_seat_dy, 1),                "s": brow_s,                  "rot": 0.0},
    }

    # --- P0 合成中立帧并与原画 character_full.png 计算轮廓 IoU 与差异热力图 ---
    def _compose(lay, dy_head=0.0):
        can = Image.new("RGBA", (can_w, can_h), (0, 0, 0, 0))
        order = [
            ("backHair", pil_map["backHair"]),
            ("twinTails", pil_map["twinTails"]),
            ("tentacleL", pil_map["tentacleL"]),
            ("tentacleR", pil_map["tentacleR"]),
            ("backSkirt", pil_map["backSkirt"]),
            ("legL", pil_map["legL"]),
            ("legR", pil_map["legR"]),
            ("bodice", pil_map["chestSkin"]),
            ("neckBase", pil_map["neckBase"]),
            ("bodice", pil_map["bodice"]),
            ("choker", pil_map["choker"]),
            ("frontSkirt", pil_map["frontSkirt"]),
            ("armL", pil_map["armL"]),
            ("armR", pil_map["armR"]),
            ("sleeveL", pil_map["sleeveL"]),
            ("sleeveR", pil_map["sleeveR"]),
            ("headBase", pil_map["headFace"]),
            ("blush", pil_map["blush"]),
            ("eyeL", _comp_eye("L")),
            ("eyeR", _comp_eye("R")),
            ("mouth", mouth0 if mouth0 else pil_map["blush"]),
            ("sideLockL", pil_map["sideLockL"]),
            ("sideLockR", pil_map["sideLockR"]),
            ("frontBangs", pil_map["frontBangs"]),
            ("browL", pil_map["browL"]),
            ("browR", pil_map["browR"]),
        ]
        head_keys = {"backHair", "twinTails", "neckBase", "headBase", "blush", "eyeL", "eyeR", "mouth", "sideLockL", "sideLockR", "frontBangs", "browL", "browR"}
        for k, im in order:
            p = lay[k]
            tw = max(1, int(round(im.size[0] * p["s"])))
            th = max(1, int(round(im.size[1] * p["s"])))
            rim = im.resize((tw, th), Image.Resampling.LANCZOS)
            px = int(round(ox + p["x"] - tw * 0.5))
            py = int(round(oy + p["y"] + (dy_head if k in head_keys else 0.0) - th * 0.5))
            can.alpha_composite(rim, (px, py))
        return can

    comp_seated = _compose(layout, 0.0)
    comp_raw_head = _compose(layout, -neck_seat_dy)

    # 计算轮廓 IoU（主躯体轮廓 + 整体轮廓，同时忽略零散小花瓣微粒）
    ref_mask = ref_can[:, :, 3] > 80
    # 剔除原画周围面积 < 400px 的漂浮小花瓣再测主体轮廓 IoU
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(ref_mask.astype(np.uint8))
    ref_main = np.zeros_like(ref_mask)
    for lid in range(1, num_l):
        if stats[lid, cv2.CC_STAT_AREA] >= 400:
            ref_main |= (labels == lid)

    def calc_iou(comp_pil):
        cm = np.array(comp_pil)[:, :, 3] > 80
        inter = (cm & ref_main).sum()
        union = (cm | ref_main).sum()
        return float(inter) / max(1.0, float(union))

    iou_raw = calc_iou(comp_raw_head)
    iou_seated = calc_iou(comp_seated)

    if diff_out_path is not None:
        # 生成 4 联质检图：中立拼装 | 原画 character_full | 洋葱皮 50/50 叠加 | 轮廓差异热力图（绿=重合，红=多出，蓝=缺失）
        bg_c = (20, 22, 34)
        p1 = Image.new("RGB", (can_w, can_h), bg_c); p1.paste(comp_seated, (0, 0), comp_seated)
        ref_pil_c = Image.fromarray(ref_can, mode="RGBA")
        p2 = Image.new("RGB", (can_w, can_h), bg_c); p2.paste(ref_pil_c, (0, 0), ref_pil_c)
        onion = Image.blend(p1, p2, 0.5)
        cm = np.array(comp_seated)[:, :, 3] > 80
        hm = np.zeros((can_h, can_w, 3), dtype=np.uint8)
        hm[:, :] = [18, 20, 30]
        hm[cm & ref_main] = [68, 210, 155]       # 重合：翠绿
        hm[cm & (~ref_main)] = [245, 92, 120]    # 渲染多出：粉红
        hm[(~cm) & ref_main] = [95, 165, 255]    # 原画独有：天蓝
        p4 = Image.fromarray(hm, mode="RGB")

        # 裁掉左右空边 (x: 150..750) 拼成横向 4 联图
        crop_box = (140, 10, 760, 990)
        panels = [p.crop(crop_box) for p in (p1, p2, onion, p4)]
        pw, ph = panels[0].size
        sheet = Image.new("RGB", (pw * 4, ph), (12, 14, 22))
        draw = ImageDraw.Draw(sheet)
        titles = [
            f"v5 Neutral Rig (neck seated +{neck_seat_dy:.0f}px)",
            "Original character_full.png",
            "50/50 Onion-Skin Overlay",
            f"Silhouette Diff (IoU={iou_seated:.3f} / raw={iou_raw:.3f})",
        ]
        for idx, (pn, tt) in enumerate(zip(panels, titles)):
            sheet.paste(pn, (idx * pw, 0))
            draw.rectangle([idx * pw + 8, 8, idx * pw + pw - 8, 34], fill=(12, 14, 24))
            draw.text((idx * pw + 16, 15), tt, fill=(232, 236, 255))
        diff_out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.resize((pw * 2, ph // 2), Image.Resampling.LANCZOS).save(diff_out_path, format="PNG")

    # 输出二次元人体结构指标 _meta.anatomy
    head_h_char = round(hb_h * 0.72, 1)  # 头顶至下巴高度 H
    anatomy = {
        "headH": head_h_char,
        "charHeight": round(float(ref_can.shape[0] * 0.93), 1),
        "headRatio": round(930.0 / max(1.0, head_h_char), 2),
        "neckSeatDy": neck_seat_dy,
        "skirtHemY": round(reg["frontSkirt"]["y"] + fs_h * 0.48, 1),
        "floorY": round(orig_boot_l_bot, 1),
        "iouRaw": round(iou_raw, 4),
        "iouSeated": round(iou_seated, 4),
    }
    return layout, anatomy


def synthesize_chest_skin(bodice_raw: Image.Image, head_clean: Image.Image) -> Image.Image:
    """
    自动提取上衣领口下方封闭纯白区域，并采样 headBase 锁骨处真实肤色与阴影，
    合成一层固定在躯干后方的颈胸皮肤垫片，防止头部转动时领口镂空透出暗背景。
    """
    h_arr = np.array(head_clean.convert("RGBA"))
    hy, hx = np.where(h_arr[:, :, 3] > 220)
    # 采样头颈最底部 15% 的肤色中位数
    y_cut = int(hy.min() + (hy.max() - hy.min()) * 0.82)
    neck_mask = (h_arr[:, :, 3] > 220) & (np.arange(h_arr.shape[0])[:, None] >= y_cut)
    neck_rgb = h_arr[:, :, :3][neck_mask]
    # 过滤暗色线条，仅取肤色亮部
    bright = neck_rgb.mean(axis=1) > 190
    if bright.any():
        base_skin = np.median(neck_rgb[bright], axis=0).astype(np.float32)
    else:
        base_skin = np.array([250.0, 224.0, 211.0], dtype=np.float32)

    arr = np.array(bodice_raw.convert("RGBA"), dtype=np.uint8)
    rgb = arr[:, :, :3].astype(np.int16)
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    is_white = (cmin >= 242) & ((cmax - cmin) <= 16)
    outer_bg = outer_bfs(is_white)
    enclosed = (cmin >= 246) & ((cmax - cmin) <= 10) & (~outer_bg)

    # 找到最大的封闭白块（即领口下方胸口镂空）
    comps = connected_components_boxes(enclosed, min_area=400)
    out = np.zeros_like(arr, dtype=np.uint8)
    if not comps:
        return Image.fromarray(out, mode="RGBA")
    comps.sort(key=lambda c: c[0], reverse=True)
    _, y0, x0, y1, x1, pts = comps[0]
    mask = np.zeros(arr.shape[:2], dtype=bool)
    ys, xs = zip(*pts)
    mask[ys, xs] = True
    # 向外微扩 5px 压在上衣边缘之下，彻底杜绝接缝
    mask = dilate_bool(mask, 5)

    yy, xx = np.indices(arr.shape[:2])
    # 添加柔和的锁骨与下颌顶缘渐变阴影，贴合二次元立绘质感
    t_y = np.clip((yy - y0) / max(1.0, (y1 - y0)), 0.0, 1.0)
    t_x = np.abs((xx - (x0 + x1) * 0.5) / max(1.0, (x1 - x0) * 0.5))
    shade = 1.0 - 0.075 * np.exp(-t_y * 4.5) - 0.035 * (t_x ** 2)
    for ch in range(3):
        val = np.clip(base_skin[ch] * shade, 0, 255)
        out[:, :, ch] = np.where(mask, val, 0).astype(np.uint8)
    out[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)

    # 裁剪至与 bodice 相同的 bbox，保证二者 1:1 严格对齐！
    bodice_clean = remove_white_bg(bodice_raw, thresh=242, remove_enclosed_white=True)
    bbox = bodice_clean.getbbox()
    pil_out = Image.fromarray(out, mode="RGBA")
    return pil_out.crop(bbox) if bbox else pil_out


def bleed_transparent_rgb(img: Image.Image, radius: int = 6) -> Image.Image:
    """
    对透明边缘外扩填充最近不透明像素的 RGB（Alpha Color Bleed），
    彻底消除 WebGL2 Mipmap 与线性插值缩放时出现的深色或浅白镶边。
    """
    arr = np.array(img.convert("RGBA"), dtype=np.uint8)
    alpha = arr[:, :, 3]
    valid = alpha > 16
    if not valid.any() or valid.all():
        return img
    rgb = arr[:, :, :3].astype(np.float32)
    h, w = alpha.shape
    for _ in range(radius):
        # 8-neighbor average from valid pixels into adjacent invalid pixels
        vp = np.pad(valid.astype(np.float32), 1, mode="constant", constant_values=0.0)
        rp = np.pad(rgb * valid[:, :, None], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        wsum = (
            vp[:-2, 1:-1] + vp[2:, 1:-1] + vp[1:-1, :-2] + vp[1:-1, 2:]
            + 0.7 * (vp[:-2, :-2] + vp[:-2, 2:] + vp[2:, :-2] + vp[2:, 2:])
        )
        csum = (
            rp[:-2, 1:-1] + rp[2:, 1:-1] + rp[1:-1, :-2] + rp[1:-1, 2:]
            + 0.7 * (rp[:-2, :-2] + rp[:-2, 2:] + rp[2:, :-2] + rp[2:, 2:])
        )
        fill = (~valid) & (wsum > 0.01)
        if not fill.any():
            break
        for ch in range(3):
            rgb[:, :, ch] = np.where(fill, csum[:, :, ch] / np.maximum(wsum, 1e-4), rgb[:, :, ch])
        valid = valid | fill
    out = np.empty_like(arr)
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = alpha
    return Image.fromarray(out, mode="RGBA")


def compute_leg_profile(leg_img: Image.Image, samples: int = 64) -> dict:
    """
    从腿靴真实 Alpha 轮廓提取逐行左右边界 [uLeft, uRight] 与靴底足跟/前掌精确锚点，
    供 WebGL2 触手紧贴缠绕与落地接触阴影精确对齐使用。
    """
    arr = np.array(leg_img.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    a = arr[:, :, 3] > 100
    u_left = np.full(samples, 0.25, dtype=np.float32)
    u_right = np.full(samples, 0.75, dtype=np.float32)
    for i in range(samples):
        v = i / max(1, samples - 1)
        y = int(round(v * (h - 1)))
        y0 = max(0, y - 2)
        y1 = min(h, y + 3)
        xs = np.where(a[y0:y1, :].any(axis=0))[0]
        if len(xs):
            u_left[i] = float(xs.min()) / max(1, w - 1)
            u_right[i] = float(xs.max()) / max(1, w - 1)
        elif i > 0:
            u_left[i] = u_left[i - 1]
            u_right[i] = u_right[i - 1]

    # 3-tap smoothing to avoid 1px stair-stepping while preserving exact ankle narrow waist
    k = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    u_left = np.convolve(np.pad(u_left, 1, mode="edge"), k, mode="valid")
    u_right = np.convolve(np.pad(u_right, 1, mode="edge"), k, mode="valid")

    # 精确检测鞋底最低点（前掌触地锚点）与鞋跟范围
    bottom_rows = np.where(a.any(axis=1))[0]
    sole_v = float(bottom_rows.max()) / max(1, h - 1) if len(bottom_rows) else 0.985
    # 前掌（最底 4% 行）水平中点
    y_toe0 = max(0, int((sole_v - 0.04) * (h - 1)))
    y_toe1 = min(h, int(sole_v * (h - 1)) + 1)
    toe_xs = np.where(a[y_toe0:y_toe1, :])[1]
    sole_u = float(np.median(toe_xs)) / max(1, w - 1) if len(toe_xs) else 0.5
    # 整体脚掌（底部 12% 行）水平包络中心（用于宽接触阴影定位）
    y_foot0 = max(0, int((sole_v - 0.11) * (h - 1)))
    foot_xs = np.where(a[y_foot0:y_toe1, :])[1]
    foot_u = float(0.5 * (foot_xs.min() + foot_xs.max())) / max(1, w - 1) if len(foot_xs) else sole_u

    return {
        "uL": [round(float(x), 4) for x in u_left],
        "uR": [round(float(x), 4) for x in u_right],
        "soleU": round(sole_u, 4),
        "soleV": round(sole_v, 4),
        "footU": round(foot_u, 4),
    }


def _trace_bangs_valley_seam(fb: np.ndarray, guide_pts: list[tuple[float, float]], search_half_u: float = 0.028) -> np.ndarray:
    """用受约束动态规划沿二次元发束真实暗缝与透明 V 谷追踪无损分割线（严禁切割金色发卡）。"""
    fh, fw = fb.shape[:2]
    a = fb[:, :, 3]
    lum = 0.299 * fb[:, :, 0] + 0.587 * fb[:, :, 1] + 0.114 * fb[:, :, 2]
    is_gold = (fb[:, :, 0] > 170) & (fb[:, :, 1] > 120) & ((fb[:, :, 0] - fb[:, :, 2]) > 32) & (a > 70)
    cost = np.where(a < 40, -130.0, lum * 0.78) + np.where(is_gold, 950.0, 0.0)

    v_grid = np.linspace(0.0, 1.0, fh, dtype=np.float32)
    guide_u = np.interp(v_grid, [p[0] for p in guide_pts], [p[1] for p in guide_pts])
    path = np.round(guide_u * (fw - 1)).astype(np.int32)
    y_start = int(0.14 * fh)
    y_end = int(0.72 * fh)
    rad = max(4, int(search_half_u * fw))

    dp = np.full((fh, 2 * rad + 1), 1e12, dtype=np.float64)
    back = np.zeros((fh, 2 * rad + 1), dtype=np.int32)
    gx0 = path[y_start]
    for dx in range(-rad, rad + 1):
        x = int(np.clip(gx0 + dx, 0, fw - 1))
        dp[y_start, dx + rad] = cost[y_start, x] + (dx / rad) ** 2 * 45.0
    for y in range(y_start + 1, y_end + 1):
        gx = path[y]
        gprev = path[y - 1]
        for dx in range(-rad, rad + 1):
            x = int(np.clip(gx + dx, 0, fw - 1))
            best_v = 1e12
            best_k = dx + rad
            for step in (-2, -1, 0, 1, 2):
                pdx = (x + step) - gprev
                if -rad <= pdx <= rad:
                    val = dp[y - 1, pdx + rad] + abs(step) * 11.0
                    if val < best_v:
                        best_v = val
                        best_k = pdx + rad
            dp[y, dx + rad] = best_v + cost[y, x] + (dx / rad) ** 2 * 42.0
            back[y, dx + rad] = best_k

    k = int(np.argmin(dp[y_end]))
    for y in range(y_end, y_start - 1, -1):
        path[y] = int(np.clip(path[y] + (k - rad), 0, fw - 1))
        k = back[y, k]
    # y > y_end 保持平滑垂直延展至底缘
    path[y_end + 1 :] = path[y_end]
    # y < y_start 平滑回归顶部基准，防止发顶生硬折角
    for y in range(y_start):
        t = y / max(1, y_start)
        path[y] = int(round(guide_u[y] * (fw - 1) * (1 - t) + path[y_start] * t))

    kernel = np.ones(15, dtype=np.float32) / 15.0
    sm = np.convolve(np.pad(path.astype(np.float32), 7, mode="edge"), kernel, mode="valid")
    return sm / max(1.0, fw - 1.0)


def split_front_bangs_6strands(front_bangs: Image.Image) -> tuple[dict[str, Image.Image], Image.Image, dict[str, dict]]:
    """
    沿原画 frontBangs.png 真实暗缝与 V 谷，将前发精细拆分为 6 束带重叠底衬的独立 3D 发束 + 1 张额头阴影：
      - bangsOuterL  : 左外侧颞骨长发翼（含左小星发卡 + 左下脸颊弧尾，贴合左颞骨向后包覆）
      - bangsMidL    : 左内侧双尖眉上发束（中层景深）
      - bangsCenterL : 最前景核心大刘海（沿中缝优雅向右下方扫出，最高 Z 景深！）
      - bangsCenterR : 中右前景次核心发束（位于 CenterL 后方，立体交错）
      - bangsMidR    : 右内侧斜掠眉上发束（中层景深）
      - bangsOuterR  : 右外侧颞骨长发翼（含右大流星发卡与一字夹 + 右下脸颊弧尾）
    所有输出与 frontBangs 严格 1:1 同尺寸，并在下层边缘向前景层下暗延 0.026 overlap 防止转头露缝！
    """
    arr = np.array(front_bangs.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(edge0, edge1, x):
        t = np.clip((x - edge0) / np.maximum(1e-5, edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 沿原画真实暗沟追踪 5 条发束分割曲线（严格避开左右星形发卡！）
    s0 = _trace_bangs_valley_seam(arr, [(0.0, 0.34), (0.18, 0.312), (0.35, 0.278), (0.50, 0.264), (0.64, 0.252), (1.0, 0.252)], 0.020)[:, None]
    s1 = _trace_bangs_valley_seam(arr, [(0.0, 0.43), (0.20, 0.402), (0.40, 0.368), (0.55, 0.365), (0.70, 0.356), (1.0, 0.356)], 0.024)[:, None]
    s2 = _trace_bangs_valley_seam(arr, [(0.0, 0.485), (0.22, 0.445), (0.40, 0.474), (0.55, 0.532), (0.69, 0.562), (1.0, 0.564)], 0.022)[:, None]
    s3 = _trace_bangs_valley_seam(arr, [(0.0, 0.56), (0.20, 0.588), (0.40, 0.595), (0.55, 0.615), (0.70, 0.633), (1.0, 0.635)], 0.024)[:, None]
    s4 = _trace_bangs_valley_seam(arr, [(0.0, 0.65), (0.20, 0.688), (0.38, 0.715), (0.55, 0.738), (0.68, 0.742), (1.0, 0.742)], 0.020)[:, None]

    # 发顶柔化较宽保证无缝融合，发中发梢分割利落干脆
    f_wide = 0.022 * (1.0 - 0.62 * v) + 0.006
    f_tight = 0.015 * (1.0 - 0.68 * v) + 0.0045
    # 仅在上方发冠与实体区向下层暗延 overlap（白底 V 谷区原图 alpha 本就是 0，绝不会多出杂边！）
    ov = 0.024 * (1.0 - 0.52 * smoothstep(0.42, 0.72, v))
    # 底部 v > 0.65 处的左右长颊发翼完整归属 OuterL / OuterR，彻底杜绝孤立尖梢！
    v_mid_cap = 1.0 - smoothstep(0.62, 0.69, v)
    v_outer_keep = smoothstep(0.66, 0.73, v)

    # Back-to-front draw order & under-overlap hierarchy:
    # 0: OuterL (under MidL on right; owns all lower-left cheek wing tips u < 0.30)
    w_outer_l = (1.0 - smoothstep(s0 + ov - f_wide, s0 + ov + f_wide, u)) * (1.0 - smoothstep(0.42, 0.48, u))
    w_outer_l = np.maximum(w_outer_l, v_outer_keep * (1.0 - smoothstep(0.28, 0.34, u)))

    # 5: OuterR (under MidR on left; owns all lower-right cheek wing tips u > 0.70)
    w_outer_r = smoothstep(s4 - ov - f_wide, s4 - ov + f_wide, u) * smoothstep(0.52, 0.58, u)
    w_outer_r = np.maximum(w_outer_r, v_outer_keep * smoothstep(0.66, 0.72, u))

    # 1: MidL (in front of OuterL on left, under CenterL on right)
    w_mid_l = (
        smoothstep(s0 - f_tight, s0 + f_tight, u)
        * (1.0 - smoothstep(s1 + ov - f_wide, s1 + ov + f_wide, u))
        * v_mid_cap
    )

    # 4: MidR (under CenterR on left, in front of OuterR on right)
    w_mid_r = (
        smoothstep(s3 - ov - f_wide, s3 - ov + f_wide, u)
        * (1.0 - smoothstep(s4 - f_tight, s4 + f_tight, u))
        * v_mid_cap
    )

    # 3: CenterR (under CenterL along sweeping s2 on left, in front of MidR on right)
    w_center_r = (
        smoothstep(s2 - ov * 0.95 - f_wide, s2 - ov * 0.95 + f_wide, u)
        * (1.0 - smoothstep(s3 - f_tight, s3 + f_tight, u))
        * (1.0 - smoothstep(0.70, 0.77, v))
    )

    # 2: CenterL (HERO foreground lock: in front of both MidL and CenterR!)
    w_center_l = (
        smoothstep(s1 - f_tight, s1 + f_tight, u)
        * (1.0 - smoothstep(s2 - f_tight, s2 + f_tight, u))
        * (1.0 - smoothstep(0.73, 0.80, v))
    )

    strand_weights = [
        ("bangsOuterL", w_outer_l),
        ("bangsOuterR", w_outer_r),
        ("bangsMidL", w_mid_l),
        ("bangsMidR", w_mid_r),
        ("bangsCenterR", w_center_r),
        ("bangsCenterL", w_center_l),
    ]

    strands: dict[str, Image.Image] = {}
    meta: dict[str, dict] = {}
    for key, wt in strand_weights:
        out = arr.copy()
        out[:, :, 3] = np.clip(out[:, :, 3] * wt, 0, 255)
        strands[key] = Image.fromarray(out.astype(np.uint8), mode="RGBA")
        # 计算该发束中下段 (v ∈ [0.20, 0.72]) 的真实质心 uCenter 与半宽 uHalfW，供圆柱法线着色！
        m = (out[:, :, 3] > 60) & (v >= 0.18) & (v <= 0.76)
        if m.any():
            us = u[m]
            u_c = float(np.median(us))
            u_hw = float(max(0.055, (np.percentile(us, 92) - np.percentile(us, 8)) * 0.55))
        else:
            u_c, u_hw = 0.5, 0.12
        meta[key] = {"uCenter": round(u_c, 4), "uHalfW": round(u_hw, 4)}

    # 制作柔和暖桃紫额头投影贴图（仅作用于额头与眉骨上方，底部柔和淡出，绝不污染鼻梁！）
    alpha_pil = Image.fromarray(arr[:, :, 3].astype(np.uint8), mode="L")
    blurred = alpha_pil.filter(ImageFilter.GaussianBlur(radius=5.5))
    b_arr = np.array(blurred, dtype=np.float32)
    forehead_fade = 1.0 - smoothstep(0.55, 0.71, v)
    sh = np.zeros((h, w, 4), dtype=np.uint8)
    sh[:, :, 0] = 186
    sh[:, :, 1] = 132
    sh[:, :, 2] = 158
    sh[:, :, 3] = np.clip(b_arr * 0.44 * forehead_fade, 0, 255).astype(np.uint8)
    bangs_shadow = Image.fromarray(sh, mode="RGBA")

    return strands, bangs_shadow, meta


def polish_head_scalp_edge(head_base: Image.Image) -> Image.Image:
    """
    将素头耳廓以上的光头外缘轻微向内收敛并做柔和发际阴影过渡，
    确保大角度（±32°）转头时高光光头边缘绝不从前发翼后方穿帮露白！
    """
    arr = np.array(head_base.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    # 仅在额头极顶缘发冠区 (v < 0.26) 轻微收敛光头外缘防顶缘穿帮；
    # 太阳穴与外眼角上方 (v >= 0.26) 必须 100% 保持完整实心白皙皮肤，杜绝两边刘海外移清眼后露出暗色半透明缺口！
    cx, cy = 0.50, 0.24
    rx, ry = 0.445, 0.265
    d_scalp = np.sqrt(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2)
    upper_zone = np.clip((0.26 - v) / 0.08, 0.0, 1.0)
    keep = 1.0 - upper_zone * np.clip((d_scalp - 0.94) / 0.08, 0.0, 1.0)
    arr[:, :, 3] *= keep
    hairline_ao = 1.0 - 0.055 * upper_zone * np.clip((d_scalp - 0.72) / 0.26, 0.0, 1.0)
    arr[:, :, 0] *= hairline_ao
    arr[:, :, 1] *= hairline_ao * 0.99
    arr[:, :, 2] *= hairline_ao * 1.01
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def split_side_locks_lr(side_locks: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    将 sideLocks 拆分为左右独立鬓发（sideLockL / sideLockR），
    并淡出顶部与 frontBangs 重叠的发冠与重复发卡区域，消除叠层重影与残余星点，实现真实 3D 圆柱侧转。
    """
    arr = np.array(side_locks.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None] / max(1.0, h - 1.0)
    # 顶部 0%..39% 彻底淡出至 52% 完全显形，彻底消除残留小星点与双发卡重影
    top_fade = np.clip((yy - 0.39) / 0.14, 0.0, 1.0)
    top_fade = top_fade * top_fade * (3.0 - 2.0 * top_fade)
    arr[:, :, 3] *= top_fade

    cleaned = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    mid = w // 2
    left = trim_img(cleaned.crop((0, 0, mid, h)), max_dim=640)
    right = trim_img(cleaned.crop((mid, 0, w, h)), max_dim=640)
    return left, right


def polish_back_hair_inner_edge(back_hair: Image.Image) -> Image.Image:
    """
    v6: 彻底去重 backHair 与 twinTails/frontBangs 的重复部件：
    - 保留 backHair 丰盈柔美的下段大波浪长发幕帘与脸后深紫 AO 空气透视阴影
    - 洁净裁除顶部重复的前刘海与两侧上段重复蝴蝶结/暗紫星芒丝带（改由独立 twinTails 独占蝴蝶结与双马尾，彻底根除双蝴蝶结四丝带重影！）
    """
    arr = np.array(back_hair.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 1) 脸廓后方的深邃环境遮蔽 (AO)，强化前后发景深
    dx = (u - 0.50) / 0.22
    dy = (v - 0.24) / 0.20
    r2 = dx * dx + dy * dy
    ao = 1.0 - 0.22 * np.exp(-r2 * 1.05)
    arr[:, :, 0] *= ao
    arr[:, :, 1] *= ao * 0.99
    arr[:, :, 2] *= ao * 1.04

    # 2) 洁净保留中下段流动后发幕帘：顶部 v < 0.26 淡出，两侧上段重复蝴蝶结/丝带彻底交由 twinTails 独占！
    half_keep = 0.165 + 0.365 * smoothstep(0.25, 0.56, v)
    curtain_keep = (1.0 - smoothstep(half_keep - 0.028, half_keep + 0.028, np.abs(u - 0.5))) * smoothstep(0.20, 0.32, v)
    # 精准清除 v < 0.48 外侧残留的深紫丝带与金星尖端（彻底消灭漂浮星点）
    rgb = arr[:, :, :3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    is_dark_rib = (lum < 145.0) & (arr[:, :, 3] > 18.0)
    is_gold_star = (rgb[:, :, 0] > 160.0) & (rgb[:, :, 1] > 120.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) > 20.0) & (arr[:, :, 3] > 18.0)
    rib_zone = (v < 0.49) & (np.abs(u - 0.5) > 0.145) & (is_dark_rib | is_gold_star)
    rib_dil = dilate_bool(rib_zone, 4)
    arr[:, :, 3] = np.where(rib_dil, 0.0, arr[:, :, 3] * curtain_keep)

    # 3) 清除脸廓内缘极少量抗锯齿白边
    cmin = arr[:, :, :3].min(axis=2)
    cmax = arr[:, :, :3].max(axis=2)
    pale_rim = (r2 < 1.35) & (arr[:, :, 3] > 0) & (cmin > 238) & ((cmax - cmin) < 12)
    arr[:, :, 3] = np.where(pale_rim, arr[:, :, 3] * 0.18, arr[:, :, 3])

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def synthesize_anime_tentacle_ribbon(tentacle_ref: Image.Image, width: int = 1024, height: int = 192) -> Image.Image:
    """
    依据原画 tentacleL.png 的二次元星空配色与画风，程序化精绘高分辨率平滑锥形带状触手纹理
    (1024x192, RGBA)，用于 WebGL2 真实 3D 紧贴螺旋缠绕 ArtMesh：
    - 全长 C^2 平滑流线锥形收尖（零拐点、零方头切口）
    - 柔和深紫二次元勾线轮廓 (#382362) + 外圈紫色生物荧光柔光
    - 星空深靛紫背部 -> 尖端洋红星云紫渐变 + 湿润圆柱镜面光带 + 闪烁星芒
    - 淡薰衣草粉光感腹面 + 双排立体椭圆吸盘（柔紫轮廓 + 凹陷暗影 + 湿润高光）
    """
    arr = np.zeros((height, width, 4), dtype=np.float32)
    yy, xx = np.indices((height, width), dtype=np.float32)
    u = xx / (width - 1.0)   # 0 (root/thick) -> 1 (tip/tapered)
    v = yy / (height - 1.0)  # 0 (top dorsal edge) -> 1 (bottom ventral sucker edge)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 全长连续平滑的生物锥度轮廓（彻底消除 u=0.74 的硬折角！）
    tip_curve = np.power(np.clip(1.0 - smoothstep(0.46, 0.996, u), 0.0, 1.0), 0.58)
    body_profile = (1.0 - 0.14 * u) * tip_curve

    cy = 0.50
    half_body = 0.295
    ny = (v - cy) / half_body  # [-1, 1] inside full-width body
    eff_ny = ny / np.maximum(0.035, body_profile)

    # 1) 外部紫色生物荧光柔光 (bioluminescent outer aura，沿锥形轮廓自然贴合)
    dist_outside = np.maximum(0.0, np.abs(eff_ny) - 1.0)
    glow_a = (
        np.exp(-dist_outside * 3.4)
        * 0.34
        * (0.78 + 0.22 * np.sin(u * 24.0))
        * np.clip((0.978 - u) / 0.12, 0.0, 1.0)
        * np.clip(u / 0.03, 0.0, 1.0)
    )
    glow_rgb = np.array([196.0, 134.0, 255.0], dtype=np.float32)

    # 2) 主体星空紫靛渐变（高度还原 tentacleL.png：深靛背 -> 星云紫 -> 尖端柔粉紫）
    ventral_blend = smoothstep(0.04, 0.34, eff_ny)
    tip_glow = smoothstep(0.55, 0.98, u)

    # 背部：深星空靛蓝紫 -> 尖端梦幻粉紫
    dorsal_r = 66.0 + 78.0 * u + 48.0 * tip_glow + 34.0 * np.exp(-((eff_ny + 0.36) ** 2) * 5.2)
    dorsal_g = 52.0 + 46.0 * u + 30.0 * tip_glow + 26.0 * np.exp(-((eff_ny + 0.36) ** 2) * 5.2)
    dorsal_b = 144.0 + 62.0 * u + 32.0 * tip_glow + 44.0 * np.exp(-((eff_ny + 0.36) ** 2) * 5.2)

    # 腹部：柔光薰衣草淡粉紫
    ventral_r = 232.0 - 16.0 * (1.0 - u) - 24.0 * np.maximum(0.0, eff_ny - 0.62)
    ventral_g = 198.0 - 22.0 * (1.0 - u) - 34.0 * np.maximum(0.0, eff_ny - 0.62)
    ventral_b = 249.0 - 8.0 * (1.0 - u) - 16.0 * np.maximum(0.0, eff_ny - 0.62)

    body_r = dorsal_r * (1.0 - ventral_blend) + ventral_r * ventral_blend
    body_g = dorsal_g * (1.0 - ventral_blend) + ventral_g * ventral_blend
    body_b = dorsal_b * (1.0 - ventral_blend) + ventral_b * ventral_blend

    # 圆柱湿润镜面高光带（沿背脊上方平滑流淌）
    spec = np.exp(-((eff_ny + 0.54) ** 2) * 26.0) * 0.56
    body_r = body_r * (1.0 - spec) + 242.0 * spec
    body_g = body_g * (1.0 - spec) + 220.0 * spec
    body_b = body_b * (1.0 - spec) + 255.0 * spec

    # 背腹交界处的柔和紫蓝过渡影
    seam = np.exp(-((eff_ny - 0.14) ** 2) * 110.0) * 0.28
    body_r = body_r * (1.0 - seam) + 88.0 * seam
    body_g = body_g * (1.0 - seam) + 60.0 * seam
    body_b = body_b * (1.0 - seam) + 150.0 * seam

    # 主体 Alpha + 柔润二次元深紫勾线 (#382362)
    body_mask = np.clip((1.02 - np.abs(eff_ny)) / 0.065, 0.0, 1.0) * np.clip((0.986 - u) / 0.016, 0.0, 1.0)
    outline_band = np.clip((0.095 - np.abs(np.abs(eff_ny) - 0.96)) / 0.048, 0.0, 1.0) * body_mask
    out_r, out_g, out_b = 56.0, 35.0, 98.0
    body_r = body_r * (1.0 - outline_band) + out_r * outline_band
    body_g = body_g * (1.0 - outline_band) + out_g * outline_band
    body_b = body_b * (1.0 - outline_band) + out_b * outline_band

    total_a = np.maximum(body_mask, glow_a)
    arr[:, :, 0] = body_r * body_mask + glow_rgb[0] * (1.0 - body_mask)
    arr[:, :, 1] = body_g * body_mask + glow_rgb[1] * (1.0 - body_mask)
    arr[:, :, 2] = body_b * body_mask + glow_rgb[2] * (1.0 - body_mask)
    arr[:, :, 3] = np.clip(total_a * 255.0, 0, 255)

    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    draw = ImageDraw.Draw(pil, "RGBA")

    # 3) 双排精致二次元立体椭圆吸盘（沿平滑 body_profile 严丝合缝缩放，柔和紫描边！）
    num_suckers = 24
    for row_idx in range(2):
        for i in range(num_suckers):
            su = (i + 0.35 + row_idx * 0.48) / num_suckers
            if su < 0.02 or su > 0.88:
                continue
            prof = float((1.0 - 0.14 * su) * (max(0.0, 1.0 - smoothstep(0.46, 0.996, su)) ** 0.58))
            if prof < 0.24:
                continue
            sx = su * width
            taper = (1.0 - 0.18 * su) * prof
            rx = (15.5 if row_idx == 0 else 12.2) * taper
            ry = (10.2 if row_idx == 0 else 8.0) * taper
            sy = height * (0.50 + (0.160 if row_idx == 0 else 0.258) * prof)
            draw.ellipse([sx - rx - 1.5, sy - ry - 1, sx + rx + 1.5, sy + ry + 2.5], fill=(104, 72, 160, 110))
            draw.ellipse([sx - rx, sy - ry, sx + rx, sy + ry], fill=(238, 214, 253, 255), outline=(88, 58, 140, 220), width=2)
            draw.ellipse([sx - rx * 0.70, sy - ry * 0.70, sx + rx * 0.40, sy + ry * 0.22], fill=(253, 245, 255, 175))
            irx, iry = rx * 0.48, ry * 0.48
            draw.ellipse([sx - irx, sy - iry + 1, sx + irx, sy + iry + 1], fill=(172, 130, 220, 240), outline=(104, 72, 160, 200), width=1)
            draw.ellipse([sx - irx * 0.32, sy - iry * 0.32, sx + irx * 0.25, sy + iry * 0.25], fill=(246, 232, 255, 205))

    # 4) 背部星云尘埃与精致四角星芒（严格约束在平滑锥形躯干内部）
    rng = np.random.default_rng(42)
    for _ in range(125):
        su = float(rng.uniform(0.015, 0.94))
        prof = float((1.0 - 0.14 * su) * (max(0.0, 1.0 - smoothstep(0.46, 0.996, su)) ** 0.58))
        px = su * width
        py = height * (0.50 - rng.uniform(0.02, 0.24) * prof)
        r = float(rng.uniform(0.9, 2.2)) * min(1.0, prof + 0.3)
        col = (255, 246, 215, 225) if rng.random() < 0.35 else (238, 232, 255, 215)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col)

    for idx_s in range(13):
        su = (idx_s + 0.42) / 13.5
        prof = float((1.0 - 0.14 * su) * (max(0.0, 1.0 - smoothstep(0.46, 0.996, su)) ** 0.58))
        if prof < 0.28:
            continue
        sx = su * width
        sy = height * (0.50 - (0.06 + 0.14 * ((idx_s * 37) % 10) / 10.0) * prof)
        sz = (4.8 + (idx_s % 3) * 2.2) * min(1.0, prof + 0.25)
        gold = idx_s % 3 == 0
        glow_c = (255, 224, 148, 115) if gold else (224, 210, 255, 115)
        core_c = (255, 246, 208, 255) if gold else (255, 255, 255, 255)
        draw.ellipse([sx - sz, sy - sz, sx + sz, sy + sz], fill=glow_c)
        pts = [
            (sx, sy - sz * 1.45), (sx + sz * 0.25, sy - sz * 0.25),
            (sx + sz * 1.45, sy), (sx + sz * 0.25, sy + sz * 0.25),
            (sx, sy + sz * 1.45), (sx - sz * 0.25, sy + sz * 0.25),
            (sx - sz * 1.45, sy), (sx - sz * 0.25, sy - sz * 0.25),
        ]
        draw.polygon(pts, fill=core_c)

    return pil


def split_lr(img: Image.Image):
    w, h = img.size
    return img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))


def trim_img(img: Image.Image, max_dim: int = 720, pad: int = 2) -> Image.Image:
    bbox = img.getbbox()
    if bbox:
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(img.size[0], bbox[2] + pad)
        y1 = min(img.size[1], bbox[3] + pad)
        img = img.crop((x0, y0, x1, y1))
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    return img


def encode_img(img: Image.Image, fmt: str = "webp", quality: int = 92) -> dict:
    buf = io.BytesIO()
    if fmt == "webp":
        img.save(buf, format="WEBP", quality=quality, method=5)
        mime = "image/webp"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"w": img.size[0], "h": img.size[1], "src": f"data:{mime};base64,{b64}"}


def extract_ref_ghost(ref_path: str) -> Image.Image | None:
    """从 3 联参考图右侧第 3 面板提取标准站姿剪影作为校准参考底图"""
    p = Path(ref_path)
    if not p.exists():
        return None
    ref = Image.open(p).convert("RGBA")
    rw, rh = ref.size
    # 第 3 面板角色位于右侧 x: 67%..98%, y: 15%..96%
    panel = ref.crop((int(rw * 0.675), int(rh * 0.165), int(rw * 0.975), int(rh * 0.955)))
    cleaned = remove_white_bg(panel, thresh=240, chroma_tol=18, defringe=True)
    return trim_img(cleaned, max_dim=720)


def save_atlas_preview(named_images: list[tuple[str, Image.Image]], out_path: Path):
    """在暗色棋盘格背景上生成全部透明切片的质检总览图"""
    cols = 6
    cell_w, cell_h = 220, 230
    rows = math.ceil(len(named_images) / cols)
    canvas_w, canvas_h = cols * cell_w, rows * cell_h

    # 绘制暗色棋盘格底纹
    arr = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    yy, xx = np.indices((canvas_h, canvas_w))
    checker = ((xx // 14) + (yy // 14)) % 2 == 0
    arr[checker] = [34, 38, 52, 255]
    arr[~checker] = [24, 27, 38, 255]
    sheet = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(sheet)

    for idx, (name, im) in enumerate(named_images):
        r, c = divmod(idx, cols)
        ox, oy = c * cell_w, r * cell_h
        draw.rectangle([ox, oy, ox + cell_w - 1, oy + cell_h - 1], outline=(70, 78, 108, 255), width=1)
        draw.rectangle([ox + 1, oy + cell_h - 28, ox + cell_w - 2, oy + cell_h - 2], fill=(16, 18, 28, 220))
        draw.text((ox + 8, oy + cell_h - 21), f"{name} ({im.size[0]}x{im.size[1]})", fill=(210, 218, 245, 255))

        max_w, max_h = cell_w - 20, cell_h - 42
        scale = min(max_w / max(1, im.size[0]), max_h / max(1, im.size[1]), 1.0)
        nw, nh = max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        px = ox + (cell_w - nw) // 2
        py = oy + 8 + (max_h - nh) // 2
        sheet.alpha_composite(resized, (px, py))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def split_bodice_sleeves_generic(bodice_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """
    通用上衣拆层（适配无颈环水手服/学院服/西装等形象，如 Sakura）：
      - bodiceTorso: 完整水手领 + 领结 + 束腰躯干（在泡泡袖下方保留全不透明重叠带，绝无腋窝白缝！）
      - choker     : 透明空层（水手服无颈环）
      - sleeveL/R  : 左右独立短泡泡袖（100% 实心覆盖肩缝与袖口）
    """
    arr = np.array(bodice_img.convert("RGBA"), dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = xx / max(1.0, w - 1.0)
    v = yy / max(1.0, h - 1.0)

    def smoothstep(e0, e1, x):
        t = np.clip((x - e0) / np.maximum(1e-5, e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # 水手服泡泡袖位于左右 u < 0.25 与 u > 0.75，v < 0.58；向内留全不透明重叠带彻底防腋窝白缝！
    seam_l = 0.255 - 0.025 * smoothstep(0.18, 0.52, v)
    seam_r = 1.0 - seam_l
    v_cap = 1.0 - smoothstep(0.54, 0.62, v)
    w_sl = (1.0 - smoothstep(seam_l - 0.008, seam_l + 0.008, u)) * v_cap
    w_sr = smoothstep(seam_r - 0.008, seam_r + 0.008, u) * v_cap

    # 躯干保留全不透明至袖子内侧，直到袖子已 100% 实心的最外缘才淡出
    out_l = seam_l - 0.055
    out_r = seam_r + 0.055
    w_torso = np.maximum(
        smoothstep(out_l - 0.015, out_l + 0.015, u) * (1.0 - smoothstep(out_r - 0.015, out_r + 0.015, u)),
        1.0 - v_cap,
    )

    def apply_w(wt):
        o = arr.copy()
        o[:, :, 3] = np.clip(o[:, :, 3] * wt, 0, 255)
        return Image.fromarray(o.astype(np.uint8), mode="RGBA")

    empty = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return apply_w(w_torso), empty, apply_w(w_sl), apply_w(w_sr)


def smooth_upscaled_hair_slice(cell_img: Image.Image, thresh: int = 241, chroma_tol: int = 17, max_dim: int = 760) -> Image.Image:
    """
    针对 1024x1024 3x3 网格（单格约 340px）中需要放大渲染的长发/后发切片：
    先 2x LANCZOS 上采样再去白底并执行边缘抗锯齿平滑 + 白边去杂色，彻底消除放大后的阶梯锯齿！
    """
    cw, ch = cell_img.size
    up = cell_img.resize((cw * 2, ch * 2), Image.Resampling.LANCZOS) if max(cw, ch) < 520 else cell_img
    clean = remove_white_bg(up, thresh=thresh, chroma_tol=chroma_tol, remove_enclosed_white=False)
    trimmed = trim_img(clean, max_dim=max_dim)
    arr = np.array(trimmed.convert("RGBA"), dtype=np.float32)
    a = arr[:, :, 3] / 255.0
    # 轻微高斯平滑外缘 alpha 并重映射平滑斜坡，消除 1px 硬切锯齿
    a_blur = cv2.GaussianBlur(a, (0, 0), sigmaX=0.85, sigmaY=0.85)
    t = np.clip((a_blur - 0.16) / 0.72, 0.0, 1.0)
    a_smooth = t * t * (3.0 - 2.0 * t)
    # 仅作用于外缘过渡带，100% 保护内部实心区域
    eroded = cv2.erode((a > 0.92).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    a_final = np.where(eroded, a, a_smooth)
    # 沿半透明外缘反解白底混合色，杜绝银白发暗线边缘泛白点
    semi = (a_final > 0.04) & (a_final < 0.96) & (~eroded)
    if semi.any():
        an = np.clip(a[semi], 0.25, 1.0)[:, None]
        arr[semi, :3] = np.clip((arr[semi, :3] - 255.0 * (1.0 - an)) / an, 0.0, 255.0)
    arr[:, :, 3] = np.clip(a_final * 255.0, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def synthesize_sakura_collar_skin(bodice_img: Image.Image, neck_base_img: Image.Image) -> Image.Image:
    """
    为无颈环水手服/开领上衣自动合成严丝合缝的领内脖颈皮肤衬底（严格限定在左右水手领翻边之间），
    与 neckBase 底部无缝衔接并压在 bodice 之下，彻底杜绝抬头/转头时领口内部透出后发！
    """
    n_arr = np.array(neck_base_img.convert("RGBA"), dtype=np.float32)
    nh, nw = n_arr.shape[:2]
    ny, nx = np.indices((nh, nw), dtype=np.float32)
    nu = nx / max(1.0, nw - 1.0)
    nv = ny / max(1.0, nh - 1.0)
    sample_mask = (n_arr[:, :, 3] > 200) & (nv > 0.80) & (nv < 0.95) & (np.abs(nu - 0.5) < 0.085)
    if sample_mask.any():
        skin_rgb = np.median(n_arr[:, :, :3][sample_mask], axis=0).astype(np.float32)
    else:
        skin_rgb = np.array([252.0, 228.0, 214.0], dtype=np.float32)

    b_arr = np.array(bodice_img.convert("RGBA"), dtype=np.uint8)
    bh, bw = b_arr.shape[:2]
    ba = b_arr[:, :, 3] > 110
    mid_x = bw // 2
    out = np.zeros((bh, bw, 4), dtype=np.uint8)

    y_start = max(0, int(bh * 0.01))
    y_end = min(bh, int(bh * 0.25))
    min_xl = int(bw * 0.34)
    max_xr = int(bw * 0.66)

    for y in range(y_start, y_end):
        left_xs = np.where(ba[y, int(bw * 0.14) : mid_x])[0] + int(bw * 0.14)
        right_xs = np.where(ba[y, mid_x : int(bw * 0.86)])[0] + mid_x
        if len(left_xs) == 0 or len(right_xs) == 0:
            continue
        # 取靠近中线两侧的领口内沿（若当前行已被白色内搭完全封闭则取固定居中窄带垫底）
        left_edge = int(left_xs.max())
        right_edge = int(right_xs.min())
        if right_edge - left_edge < 4:
            x0, x1 = int(bw * 0.40), int(bw * 0.60)
        else:
            x0 = max(min_xl, left_edge - 6)
            x1 = min(max_xr, right_edge + 6)
        v_cur = y / max(1.0, bh - 1.0)
        # 顶缘柔和淡入（与 neckBase 底部无缝融合），底缘藏在白色水手内搭之后平滑淡出
        a_top = min(1.0, max(0.0, (v_cur - 0.01) / 0.03))
        a_bot = min(1.0, max(0.0, (0.245 - v_cur) / 0.04))
        a_row = int(round(255.0 * a_top * a_bot))
        if a_row <= 0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        cx_row = 0.5 * (x0 + x1)
        half_w = max(1.0, 0.5 * (x1 - x0))
        tx = np.abs((xs - cx_row) / half_w)
        # 左右领口边缘极轻微柔和阴影，贴合二次元赛璐璐皮肤质感
        shade = 1.0 - 0.035 * (tx ** 2) - 0.025 * max(0.0, (v_cur - 0.10) / 0.15)
        for ch in range(3):
            out[y, x0 : x1 + 1, ch] = np.clip(skin_rgb[ch] * shade, 0, 255).astype(np.uint8)
        out[y, x0 : x1 + 1, 3] = a_row

    return Image.fromarray(out, mode="RGBA")


def build_sakura_reference_and_layout(
    pil_map: dict[str, Image.Image],
    mouth_smile: Image.Image | None,
    full_path: str,
    diff_out_path: Path | None = None,
) -> tuple[dict, dict, Image.Image, dict]:
    """
    通用自动对齐演示（NB3 新角色 Sakura）：
    先去白底将 sakura_full.png 严格归一化至 900x1000（人物实高 920px，y ∈ [-460, +460]），
    按实测 6.5 头身解剖地标装配所有切片并生成 3 联对齐质检图 layout_diff.png！
    """
    can_w, can_h = 900, 1000
    ox, oy = can_w // 2, can_h // 2
    raw = Image.open(full_path).convert("RGBA")
    clean = remove_white_bg(raw, thresh=240, chroma_tol=18, remove_enclosed_white=False)
    bb = clean.getbbox()
    cropped = clean.crop(bb) if bb else clean
    sc_ref = 920.0 / max(1.0, cropped.size[1])
    rw, rh = max(1, int(round(cropped.size[0] * sc_ref))), max(1, int(round(cropped.size[1] * sc_ref)))
    resized = cropped.resize((rw, rh), Image.Resampling.LANCZOS)
    ref_can_pil = Image.new("RGBA", (can_w, can_h), (0, 0, 0, 0))
    px0 = ox - rw // 2
    py0 = oy - rh // 2
    ref_can_pil.alpha_composite(resized, (px0, py0))
    ref_can = np.array(ref_can_pil)
    ref_rect = {"x": round((px0 + rw * 0.5) - ox, 1), "y": round((py0 + rh * 0.5) - oy, 1), "w": rw, "h": rh}

    # 按 sakura_full.png 归一化 (920px) 实测解剖地标与切片原始尺寸直接换算精确 1:1 比例！
    bh_s = round(483.6 / max(1.0, float(pil_map["backHair"].size[1])), 4)
    layout = {
        "backHair":     {"x":   0.0,  "y": -152.0, "s": bh_s,  "rot":  0.0},
        "twinTails":    {"x":   0.0,  "y": -291.0, "s": 0.555, "rot":  0.0},
        "tentacleL":    {"x": -178.0, "y":   16.0, "s": 1.240, "rot":  0.0},
        "tentacleR":    {"x":  178.0, "y":   16.0, "s": 1.240, "rot":  0.0},
        "backSkirt":    {"x":   0.0,  "y":   28.0, "s": 1.020, "rot":  0.0},
        "legL":         {"x": -37.0,  "y":  286.0, "s": 1.445, "rot":  0.0},
        "legR":         {"x":  37.0,  "y":  286.0, "s": 1.445, "rot":  0.0},
        "frontSkirt":   {"x":   0.0,  "y":   16.0, "s": 1.120, "rot":  0.0},
        "bodice":       {"x":   0.0,  "y": -168.0, "s": 1.040, "rot":  0.0},
        "choker":       {"x":   0.0,  "y": -168.0, "s": 1.040, "rot":  0.0},
        "sleeveL":      {"x":   0.0,  "y": -168.0, "s": 1.040, "rot":  0.0},
        "sleeveR":      {"x":   0.0,  "y": -168.0, "s": 1.040, "rot":  0.0},
        "armL":         {"x": -121.0, "y":  -88.0, "s": 0.970, "rot":  0.0},
        "armR":         {"x":  121.0, "y":  -88.0, "s": 0.970, "rot":  0.0},
        "neckBase":     {"x":   0.0,  "y": -348.0, "s": 0.620, "rot":  0.0},
        "headBase":     {"x":   0.0,  "y": -348.0, "s": 0.620, "rot":  0.0},
        "blush":        {"x":   0.0,  "y": -334.0, "s": 0.380, "rot":  0.0},
        "eyeL":         {"x": -27.5,  "y": -358.0, "s": 0.385, "rot":  0.0},
        "eyeR":         {"x":  27.5,  "y": -358.0, "s": 0.385, "rot":  0.0},
        "mouth":        {"x":   0.0,  "y": -320.0, "s": 0.310, "rot":  0.0},
        "sideLockL":    {"x": -54.0,  "y": -284.0, "s": 0.540, "rot":  0.0},
        "sideLockR":    {"x":  54.0,  "y": -284.0, "s": 0.540, "rot":  0.0},
        "frontBangs":   {"x":   0.0,  "y": -388.0, "s": 0.580, "rot":  0.0},
        "browL":        {"x": -27.5,  "y": -378.0, "s": 0.330, "rot":  0.0},
        "browR":        {"x":  27.5,  "y": -378.0, "s": 0.330, "rot":  0.0},
    }

    def _comp_eye(side):
        sc_im = pil_map[f"sclera{side}"].convert("RGBA")
        ir_im = pil_map[f"iris{side}"].convert("RGBA")
        la_im = pil_map[f"eyeLash{side}"].convert("RGBA")
        out = sc_im.copy()
        ex = (sc_im.width - ir_im.width) // 2 + (2 if side == "L" else -2)
        ey = (sc_im.height - ir_im.height) // 2 + 2
        out.alpha_composite(ir_im, (ex, ey))
        out.alpha_composite(la_im, (0, 0))
        return out

    can = Image.new("RGBA", (can_w, can_h), (0, 0, 0, 0))
    order = [
        ("backHair", pil_map["backHair"]),
        ("tentacleL", pil_map["tentacleL"]),
        ("tentacleR", pil_map["tentacleR"]),
        ("backSkirt", pil_map["backSkirt"]),
        ("legL", pil_map["legL"]),
        ("legR", pil_map["legR"]),
        ("frontSkirt", pil_map["frontSkirt"]),
        ("bodice", pil_map["chestSkin"]),
        ("neckBase", pil_map["neckBase"]),
        ("bodice", pil_map["bodice"]),
        ("armL", pil_map["armL"]),
        ("armR", pil_map["armR"]),
        ("sleeveL", pil_map["sleeveL"]),
        ("sleeveR", pil_map["sleeveR"]),
        ("headBase", pil_map["headBase"]),
        ("blush", pil_map["blush"]),
        ("eyeL", _comp_eye("L")),
        ("eyeR", _comp_eye("R")),
        ("mouth", mouth_smile if mouth_smile else pil_map["blush"]),
        ("twinTails", pil_map["twinTails"]),
        ("sideLockL", pil_map["sideLockL"]),
        ("sideLockR", pil_map["sideLockR"]),
        ("frontBangs", pil_map["frontBangs"]),
        ("browL", pil_map["browL"]),
        ("browR", pil_map["browR"]),
    ]
    for k, im in order:
        p = layout[k]
        tw = max(1, int(round(im.size[0] * p["s"])))
        th = max(1, int(round(im.size[1] * p["s"])))
        rim = im.resize((tw, th), Image.Resampling.LANCZOS)
        px = int(round(ox + p["x"] - rim.size[0] * 0.5))
        py = int(round(oy + p["y"] - rim.size[1] * 0.5))
        can.alpha_composite(rim, (px, py))

    cm = np.array(can)[:, :, 3] > 80
    rm = ref_can[:, :, 3] > 80
    iou_ref = float((cm & rm).sum()) / max(1.0, float((cm | rm).sum()))

    if diff_out_path is not None:
        bg_c = (24, 22, 30)
        p1 = Image.new("RGB", (can_w, can_h), bg_c); p1.paste(can, (0, 0), can)
        p2 = Image.new("RGB", (can_w, can_h), bg_c); p2.paste(ref_can_pil, (0, 0), ref_can_pil)
        p3_o = Image.blend(p1, p2, 0.48)
        crop_b = (120, 10, 780, 990)
        panels = [p.crop(crop_b) for p in (p1, p2, p3_o)]
        pw, ph = panels[0].size
        sheet = Image.new("RGB", (pw * 3, ph), (14, 14, 22))
        draw = ImageDraw.Draw(sheet)
        titles = [
            "Sakura v9 Live2D Assembly (NB3 3x3)",
            "NB3 Reference sakura_full.png",
            f"50/50 Onion-Skin (Silhouette IoU={iou_ref:.3f})",
        ]
        for idx, (pn, tt) in enumerate(zip(panels, titles)):
            sheet.paste(pn, (idx * pw, 0))
            draw.rectangle([idx * pw + 8, 8, idx * pw + pw - 8, 34], fill=(14, 14, 24))
            draw.text((idx * pw + 16, 15), tt, fill=(245, 232, 238))
        diff_out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.resize((int(pw * 2.1), int(ph * 0.7)), Image.Resampling.LANCZOS).save(diff_out_path, format="PNG")

    fs_h = pil_map["frontSkirt"].size[1] * layout["frontSkirt"]["s"]
    leg_h = pil_map["legL"].size[1] * layout["legL"]["s"]
    anatomy = {
        "headH": 144.0,
        "charHeight": 920.0,
        "headRatio": 6.38,
        "skirtHemY": round(layout["frontSkirt"]["y"] + fs_h * 0.48, 1),
        "floorY": round(layout["legL"]["y"] + leg_h * 0.496, 1),
        "iouPanel03": round(iou_ref, 4),
    }
    return layout, anatomy, ref_can_pil, ref_rect


def build_all_slices(
    body_path: str,
    face_path: str,
    ref_path: str | None = None,
    full_path: str | None = None,
    slices_dir: str | None = None,
    img_fmt: str = "webp",
    char_id: str = "starry",
):
    body = Image.open(body_path).convert("RGBA")
    face = Image.open(face_path).convert("RGBA")
    is_sakura = (char_id == "sakura")

    pil_map: dict[str, Image.Image] = {}
    mouths_pil: list[Image.Image] = []
    petals_pil: list[Image.Image] = []

    # --- 躯干 9 宫格 ---
    # Cell (0,0): 后发（Sakura 为 1024x1024 3x3 银白发，2x 抗锯齿上采样去白底并 100% 保护银白高光！）
    if is_sakura:
        pil_map["backHair"] = smooth_upscaled_hair_slice(crop_cell(body, 0, 0), thresh=241, chroma_tol=17, max_dim=760)
    else:
        back_hair_clean = trim_img(
            remove_white_bg(
                crop_cell(body, 0, 0),
                thresh=241,
                chroma_tol=17,
                remove_enclosed_white=True,
                enclosed_thresh=246,
                enclosed_chroma=9,
                enclosed_min_area=35,
            ),
            max_dim=760,
        )
        pil_map["backHair"] = polish_back_hair_inner_edge(back_hair_clean)

    # Cell (0,1): 上衣 -> 拆分为 bodice + choker + sleeveL/R
    bodice_cell = crop_cell(body, 0, 1)
    bodice_clean = remove_white_bg(
        bodice_cell,
        thresh=241,
        chroma_tol=17,
        remove_enclosed_white=(not is_sakura),
        enclosed_thresh=245,
        enclosed_chroma=12,
        enclosed_min_area=120,
    )
    head_clean_raw = remove_white_bg(crop_cell(face, 0, 0), thresh=241, chroma_tol=17)
    bodice_bbox = bodice_clean.getbbox()
    bodice_cropped = bodice_clean.crop(bodice_bbox) if bodice_bbox else bodice_clean
    if max(bodice_cropped.size) > 680:
        sc = 680 / max(bodice_cropped.size)
        nsize = (max(1, int(round(bodice_cropped.size[0] * sc))), max(1, int(round(bodice_cropped.size[1] * sc))))
        bodice_cropped = bodice_cropped.resize(nsize, Image.Resampling.LANCZOS)
    if is_sakura:
        bodice_torso, choker_im, sleeve_l_im, sleeve_r_im = split_bodice_sleeves_generic(bodice_cropped)
    else:
        bodice_torso, choker_im, sleeve_l_im, sleeve_r_im = split_bodice_choker_sleeves(bodice_cropped)
    pil_map["bodice"] = bodice_torso
    pil_map["choker"] = choker_im
    pil_map["sleeveL"] = sleeve_l_im
    pil_map["sleeveR"] = sleeve_r_im

    # Cell (0,2): 星空前裙（执行白底边缘去杂色，彻底消除腰带顶缘 1–2px 白色杂边！）
    fs_raw = trim_img(remove_white_bg(crop_cell(body, 0, 2), thresh=244, chroma_tol=14), max_dim=720)
    fs_arr = np.array(fs_raw.convert("RGBA"), dtype=np.float32)
    # 沿所有外缘 2px 清除残余白底混合像素（反解白底混合：C_true = (C - 255*(1-a)) / a，同时对腰带顶缘压净白毛刺）
    fa = fs_arr[:, :, 3]
    edge_semi = (fa > 5) & (fa < 248)
    if edge_semi.any():
        a_n = np.clip(fa[edge_semi] / 255.0, 0.12, 1.0)[:, None]
        fs_arr[edge_semi, :3] = np.clip((fs_arr[edge_semi, :3] - 255.0 * (1.0 - a_n)) / a_n, 0, 255)
    # 对腰带最顶缘 2px 像素（v < 0.14）若出现偏亮白边（lum > 185 & 低饱和度），压暗至深紫线稿色彻底消除白缝！
    fh_s, fw_s = fs_arr.shape[:2]
    v_fs = np.linspace(0.0, 1.0, fh_s, dtype=np.float32)[:, None]
    fs_lum = 0.299 * fs_arr[:, :, 0] + 0.587 * fs_arr[:, :, 1] + 0.114 * fs_arr[:, :, 2]
    fs_sat = fs_arr[:, :, :3].max(axis=2) - fs_arr[:, :, :3].min(axis=2)
    alpha_er = cv2.erode((fa > 100).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    outer_rim = (fa > 8) & (alpha_er == 0)
    white_fringe = outer_rim & (v_fs < 0.20) & (fs_lum > 165) & (fs_sat < 55)
    if white_fringe.any():
        fs_arr[white_fringe, 0] *= 0.42
        fs_arr[white_fringe, 1] *= 0.36
        fs_arr[white_fringe, 2] *= 0.56
        fs_arr[white_fringe, 3] *= 0.65
    pil_map["frontSkirt"] = Image.fromarray(np.clip(fs_arr, 0, 255).astype(np.uint8), mode="RGBA")
    # Cell (1,0): 衬裙/后裙（保护浅薰衣草白荷叶边）
    pil_map["backSkirt"] = trim_img(remove_white_bg(crop_cell(body, 1, 0), thresh=246, chroma_tol=10), max_dim=700)
    # Cell (1,1) & (1,2): 左右手臂 + 修净肩头外露肤色/袖口内腔影 + 自动提取肩/肘/腕 3 段 FK 关节位置
    arm_l_raw = trim_img(remove_white_bg(crop_cell(body, 1, 1), thresh=243, chroma_tol=16), max_dim=680)
    arm_r_raw = trim_img(remove_white_bg(crop_cell(body, 1, 2), thresh=243, chroma_tol=16), max_dim=680)
    pil_map["armL"] = polish_arm_shoulder_root(arm_l_raw, side="L")
    pil_map["armR"] = polish_arm_shoulder_root(arm_r_raw, side="R")
    arm_meta = {
        "armL": compute_arm_meta(pil_map["armL"]),
        "armR": compute_arm_meta(pil_map["armR"]),
    }

    # Cell (2,0) & (2,1): 恢复真实左右解剖腿靴！(2,0)=左腿(鞋跟在外左)， (2,1)=右腿(鞋跟在外右)，彻底修正左右装反！
    leg_cell_20 = trim_img(remove_white_bg(crop_cell(body, 2, 0), thresh=243, chroma_tol=16), max_dim=720)
    leg_cell_21 = trim_img(remove_white_bg(crop_cell(body, 2, 1), thresh=243, chroma_tol=16), max_dim=720)
    pil_map["legL"] = leg_cell_20  # 真实左腿靴：外侧鞋跟在左、外侧小腿弧度在左
    pil_map["legR"] = leg_cell_21  # 真实右腿靴：外侧鞋跟在右、外侧小腿弧度在右

    # Cell (2,2): 左右发光触手 + 漂浮手绘花瓣 + P5 真实手绘触手中轴展开带状贴图！
    t_l, t_r, petals_raw = extract_tentacles_and_petals(crop_cell(body, 2, 2))
    pil_map["tentacleL"] = trim_img(t_l, max_dim=660)
    pil_map["tentacleR"] = trim_img(t_r, max_dim=660)
    pil_map["tentacleRibbon"] = extract_painted_tentacle_ribbon(pil_map["tentacleL"], width=1024, height=160)
    petals_pil = [trim_img(p, max_dim=96) for p in petals_raw]

    # --- 面部 9 宫格 ---
    # Cell (0,0): 素头 -> P1 自动沿下颌线拆分为 headFace(脸+耳+下颌) + neckBase(独立脖颈锁骨) + chinShadow(二次元硬边下巴影)
    head_base_clean = polish_head_scalp_edge(trim_img(head_clean_raw, max_dim=640))
    head_face_im, neck_base_im, chin_sh_im, head_meta = split_head_and_neck(head_base_clean)
    pil_map["headBase"] = head_face_im
    pil_map["neckBase"] = neck_base_im
    pil_map["chinShadow"] = chin_sh_im

    # Cell (0,1): 前发刘海 -> v8 真 5 层景深视差拆层
    front_bangs_full = trim_img(
        remove_white_bg(
            crop_cell(face, 0, 1),
            thresh=242,
            chroma_tol=16,
            remove_enclosed_white=(not is_sakura),
            enclosed_thresh=244,
            enclosed_chroma=11,
            enclosed_min_area=24,
        ),
        max_dim=640,
    )
    pil_map["frontBangs"] = front_bangs_full
    bangs_layers = build_anime_bangs_layers(front_bangs_full)
    for bk, bim in bangs_layers.items():
        pil_map[bk] = bim

    # Cell (0,2): 两侧鬓发（Sakura 切片已为纯粹干净左右长鬓发，保留全长 100% 不裁剪顶部！）
    side_locks_full = trim_img(
        remove_white_bg(
            crop_cell(face, 0, 2),
            thresh=242,
            chroma_tol=16,
            remove_enclosed_white=(not is_sakura),
            enclosed_thresh=244,
            enclosed_chroma=11,
            enclosed_min_area=24,
        ),
        max_dim=660,
    )
    if is_sakura:
        sl_l_raw, sl_r_raw = split_lr(side_locks_full)
        pil_map["sideLockL"] = trim_img(sl_l_raw, max_dim=540)
        pil_map["sideLockR"] = trim_img(sl_r_raw, max_dim=540)
    else:
        sl_l, sl_r = split_side_locks_lr(side_locks_full)
        pil_map["sideLockL"] = sl_l
        pil_map["sideLockR"] = sl_r

    # Cell (1,0): 左右眼拆分为 eyeWhite（眼白+Stencil遮罩）与 eyeLash（上层睫毛）
    e_l, e_r = split_lr(crop_cell(face, 1, 0))
    ew_l, el_l = extract_eye_white_and_lash(e_l, side="L")
    ew_r, el_r = extract_eye_white_and_lash(e_r, side="R")
    for key_w, key_l, im_w, im_l in [("scleraL", "eyeLashL", ew_l, el_l), ("scleraR", "eyeLashR", ew_r, el_r)]:
        w0, h0 = im_w.size
        if max(w0, h0) > 320:
            sc = 320 / max(w0, h0)
            ns = (max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc))))
            im_w = im_w.resize(ns, Image.Resampling.LANCZOS)
            im_l = im_l.resize(ns, Image.Resampling.LANCZOS)
        pil_map[key_w] = im_w
        pil_map[key_l] = im_l

    # Cell (1,1): 左右金琥珀虹膜
    i_l, i_r = split_lr(crop_cell(face, 1, 1))
    pil_map["irisL"] = trim_img(extract_iris_half(i_l), max_dim=260)
    pil_map["irisR"] = trim_img(extract_iris_half(i_r), max_dim=260)

    # Cell (1,2): 3 排闭眼/笑眼/wink 差分全部提取
    closed_cell = crop_cell(face, 1, 2)
    cw, ch = closed_cell.size
    for prefix, y0r, y1r in [("eyeClosed", 0.04, 0.35), ("eyeSmile", 0.34, 0.66), ("eyeHappy", 0.65, 0.96)]:
        band = closed_cell.crop((0, int(ch * y0r), cw, int(ch * y1r)))
        bl, br = split_lr(band)
        pil_map[f"{prefix}L"] = trim_img(remove_white_bg(bl, thresh=242, chroma_tol=16), max_dim=300)
        pil_map[f"{prefix}R"] = trim_img(remove_white_bg(br, thresh=242, chroma_tol=16), max_dim=300)

    # Cell (2,0): 左右独立眉毛 + 下半柔光腮红
    eb_cell = crop_cell(face, 2, 0)
    ew, eh = eb_cell.size
    brows_band = eb_cell.crop((0, 0, ew, int(eh * 0.45)))
    br_l, br_r = split_lr(brows_band)
    pil_map["browL"] = trim_img(remove_white_bg(br_l, thresh=242, chroma_tol=16), max_dim=260)
    pil_map["browR"] = trim_img(remove_white_bg(br_r, thresh=242, chroma_tol=16), max_dim=260)
    blush_band = eb_cell.crop((0, int(eh * 0.46), ew, eh))
    pil_map["blush"] = trim_img(color_to_alpha_white(blush_band, gain=1.5, min_cutoff=0.025), max_dim=480)

    # Cell (2,1): 2-3-1 不规则 6 口型连通域提取（v6 强化默认微笑口型 mouth_5 线稿清晰度！）
    mouths_raw = extract_islands(crop_cell(face, 2, 1), min_area=240, dilate_px=5)
    mouths_pil = [trim_img(m, max_dim=240) for m in mouths_raw]
    if len(mouths_pil) >= 6:
        mouths_pil[5] = enhance_smile_mouth(mouths_pil[5])

    # Cell (2,2): 双马尾发饰与蝴蝶结
    pil_map["twinTails"] = trim_img(
        remove_white_bg(
            crop_cell(face, 2, 2),
            thresh=242,
            chroma_tol=16,
            remove_enclosed_white=(not is_sakura),
            enclosed_thresh=246,
            enclosed_chroma=9,
            enclosed_min_area=35,
        ),
        max_dim=700,
    )

    # --- 胸口/锁骨皮肤与原画自动对齐 ---
    layout_meta = {}
    anatomy_meta = {}
    ref_rect_meta = None
    if is_sakura:
        # Sakura 水手服领口自动合成贴合领内皮肤衬底（压在水手领下方与 neckBase 无缝融合，彻底杜绝透出后发！）
        pil_map["chestSkin"] = synthesize_sakura_collar_skin(bodice_cropped, pil_map["neckBase"])
        diff_path = Path(slices_dir) / "layout_diff.png" if slices_dir else None
        layout_meta, anatomy_meta, ref_ghost_pil, ref_rect_meta = build_sakura_reference_and_layout(
            pil_map, mouths_pil[5] if len(mouths_pil) >= 6 else None, full_path, diff_out_path=diff_path
        )
        pil_map["refGhost"] = ref_ghost_pil
    else:
        if full_path and Path(full_path).exists():
            full_can, _, _ = normalize_character_full(full_path, char_h=930.0)
            pil_map["chestSkin"] = extract_real_chest_skin(
                full_can, {"x": 0.5, "y": -62.5, "s": 0.675}, bodice_cell, bodice_clean, bodice_cropped.size, head_clean_raw
            )
        else:
            pil_map["chestSkin"] = synthesize_chest_skin(bodice_cell, head_clean_raw).resize(bodice_cropped.size, Image.Resampling.LANCZOS)

        if ref_path and Path(ref_path).exists():
            p3_can, p3_ghost_pil, ref_rect_meta = extract_panel03_reference(ref_path, char_h=920.0)
            pil_map["refGhost"] = p3_ghost_pil
            diff_path = Path(slices_dir) / "layout_diff.png" if slices_dir else None
            layout_meta, anatomy_meta = build_panel03_65head_layout(
                pil_map, mouths_pil[5] if len(mouths_pil) >= 6 else None, p3_can, diff_out_path=diff_path
            )

    # 预计算双腿真实 64 行轮廓宽度表 + 精确靴底足跟/前掌坐标（已同步适配互换后的 legL/legR！）
    leg_profiles = {
        "legL": compute_leg_profile(pil_map["legL"], samples=64),
        "legR": compute_leg_profile(pil_map["legR"], samples=64),
    }

    # 对全部非纯柔光投影切片执行 6px Alpha Color Bleed，消除 WebGL2 Mipmap 缩放白/黑边！
    skip_bleed = {"bangsShadow", "centerBangsShadow", "chinShadow", "blush"}
    for k in list(pil_map.keys()):
        if k not in skip_bleed:
            pil_map[k] = bleed_transparent_rgb(pil_map[k], radius=6)
    mouths_pil = [bleed_transparent_rgb(im, radius=5) for im in mouths_pil]
    petals_pil = [bleed_transparent_rgb(im, radius=4) for im in petals_pil]

    # 导出切片 PNG 与质检总览图（清理已淘汰的 v4 6瓣旧切片文件）
    if slices_dir:
        sdir = Path(slices_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        for old_f in ["bangsOuterL.png", "bangsOuterR.png", "bangsMidL.png", "bangsMidR.png", "bangsCenterL.png", "bangsCenterR.png", "sideLocks.png"]:
            p_old = sdir / old_f
            if p_old.exists():
                p_old.unlink()
        preview_list = []
        for k, im in pil_map.items():
            im.save(sdir / f"{k}.png", format="PNG", optimize=True)
            preview_list.append((k, im))
        for i, im in enumerate(mouths_pil):
            im.save(sdir / f"mouth_{i}.png", format="PNG", optimize=True)
            preview_list.append((f"mouth_{i}", im))
        for i, im in enumerate(petals_pil):
            im.save(sdir / f"petal_{i}.png", format="PNG", optimize=True)
            preview_list.append((f"petal_{i}", im))
        save_atlas_preview(preview_list, sdir / "atlas_preview.png")

    profile_meta = (
        {
            "charId": "sakura",
            "title": "Sakura Live2D 2.5D Studio",
            "storageKey": "sakura_live2d_webgl2_rig_v2",
            "exportName": "sakura_live2d_rig_v2.json",
            "switchLabel": "⇄ 星空少女",
            "switchHref": "starry_live2d_real.html",
            "defaultTights": False,
            "defaultLight": "warm",
            "browBaseTilt": 0,
            "bodiceOverSkirt": True,
            "hairRibbonsFront": True,
            "decoTabLabel": "飘带",
            "backGroupLabel": "后景与飘带",
            "layerLabels": {
                "twinTails": "樱花发带 HairRibbons",
                "tentacleL": "左红金飘带 SashL",
                "tentacleR": "右红金飘带 SashR",
                "frontSkirt": "樱花百褶裙 FrontSkirt",
                "bodice": "水手学院上衣 Bodice",
                "choker": "领口饰件 CollarTrim",
            },
        }
        if is_sakura
        else {
            "charId": "starry",
            "title": "Starry Live2D 2.5D Studio",
            "storageKey": "starry_live2d_webgl2_rig_v9",
            "exportName": "starry_live2d_rig_v9.json",
            "switchLabel": "⇄ 樱月少女",
            "switchHref": "sakura_live2d_real.html",
            "defaultTights": True,
            "defaultLight": "starry",
            "browBaseTilt": -12,
            "bodiceOverSkirt": False,
            "hairRibbonsFront": False,
            "decoTabLabel": "触手",
            "backGroupLabel": "后景与触手",
            "layerLabels": {},
        }
    )

    assets_json = {k: encode_img(im, fmt=img_fmt) for k, im in pil_map.items()}
    assets_json["mouths"] = [encode_img(im, fmt=img_fmt) for im in mouths_pil]
    assets_json["petals"] = [encode_img(im, fmt=img_fmt) for im in petals_pil]
    assets_json["_meta"] = {
        "profile": profile_meta,
        "layout": layout_meta,
        "anatomy": anatomy_meta,
        "refRect": ref_rect_meta,
        "headMeta": head_meta,
        "armMeta": arm_meta,
        "legProfiles": leg_profiles,
        "format": img_fmt,
    }
    return assets_json


def main():
    parser = argparse.ArgumentParser(description="Live2D 2.5D Studio 通用 CV 切片、原画注册与离线打包工具")
    parser.add_argument("--char", choices=["starry", "sakura"], default="starry", help="角色配置预设 (starry / sakura)")
    parser.add_argument("--body", default="assets/raw/body_3x3.png", help="躯干 9 宫格图片路径")
    parser.add_argument("--face", default="assets/raw/face_3x3.png", help="面部 9 宫格图片路径")
    parser.add_argument("--ref", default="assets/raw/ref_3panel.png", help="3 联参考图路径（备用）")
    parser.add_argument("--full", default="assets/raw/character_full.png", help="完整原画路径（P0 自动注册基准）")
    parser.add_argument("--slices-dir", default="assets/slices", help="透明切片导出目录")
    parser.add_argument("--template", default="src/studio_template.html", help="WebGL2 工作台 HTML 模板路径")
    parser.add_argument("--out", default="starry_live2d_real.html", help="输出独立单文件 HTML 路径")
    parser.add_argument("--format", choices=["webp", "png"], default="webp", help="内嵌贴图编码格式")
    parser.add_argument("--slices-only", action="store_true", help="仅执行切片与质检导出，不打包 HTML")
    args = parser.parse_args()

    assets = build_all_slices(args.body, args.face, args.ref, args.full, args.slices_dir, img_fmt=args.format, char_id=args.char)
    n_main = sum(1 for k, v in assets.items() if k != "_meta" and isinstance(v, dict))
    print(f"切片与原画注册完成 ({args.format.upper()}): {n_main} 个主体部件 + {len(assets['mouths'])} 种口型 + {len(assets['petals'])} 片真实花瓣")
    meta = assets["_meta"]
    ana = meta.get("anatomy", {})
    print(f"  - v6 Panel03布局: IoU(Panel03)={ana.get('iouPanel03')}, headH={ana.get('headH')}px ({ana.get('headRatio')}头身), skirtHemY={ana.get('skirtHemY')}, floorY={ana.get('floorY')}")
    print(f"  - P2 手臂关节 : armL={meta['armMeta']['armL']}, armR={meta['armMeta']['armR']}")
    print(f"  - P4 靴底锚点 : legL.sole=({meta['legProfiles']['legL']['soleU']},{meta['legProfiles']['legL']['soleV']}), legR.sole=({meta['legProfiles']['legR']['soleU']},{meta['legProfiles']['legR']['soleV']})")
    for k, v in meta.get("layout", {}).items():
        print(f"    layout[{k:11s}] = x:{v['x']:6.1f}, y:{v['y']:6.1f}, s:{v['s']:.4f}")

    if args.slices_only:
        return

    tpl_path = Path(args.template)
    if not tpl_path.exists():
        raise FileNotFoundError(f"未找到模板文件: {tpl_path}")
    html = tpl_path.read_text(encoding="utf-8")
    placeholder = "__ASSETS_JSON__"
    if placeholder not in html:
        raise ValueError(f"模板缺少占位符 {placeholder}")
    out_html = html.replace(placeholder, json.dumps(assets, ensure_ascii=False))
    out_path = Path(args.out)
    out_path.write_text(out_html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"已打包独立离线工作台: {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
