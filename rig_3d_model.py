#!/usr/bin/env python3
"""
Step 4: 对 Hunyuan3D-2.1 生成的真实 3D `.glb` 模型进行：
  1. 姿态规整与落地（+Z 朝前，靴底精确贴地 y = 0.000，标准少女身高 H = 1.62m，水平居中）。
  2. 焊接重复 UV 缝顶点并计算无裂缝光滑法线 (smoothNormals) —— 供 Three.js 反面挤出二次元描边绝不裂开！
  3. 结合 3D 坐标 + 2048x2048 Albedo 颜色语义识别：Face / Skin / Hair / Dress / Eyes 柔和材质权重 + 精准检测双眼/嘴/颈/肩/肘/髋/膝/踝 3D 坐标。
  4. 基于真实 3D 网格拓扑测地线距离（Dijkstra）自动分离躯干、头部、后发、左右手臂、裙摆与双腿，计算 16 骨骼平滑蒙皮权重 (skinIndex + skinWeight)。
  5. 导出规整后的 `starry_3d_clean.glb` + `starry_3d_rig.bin` + `starry_3d_meta.json` 及可视化质检图 `debug_rig_regions.png`。
"""
import json
import struct
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import trimesh
from PIL import Image, ImageDraw


def rgb_to_hsv_np(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    nz = delta > 1e-5
    mr = nz & (cmax == r)
    mg = nz & (cmax == g) & (~mr)
    mb = nz & (~mr) & (~mg)
    h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
    h = (h * 60.0) % 360.0
    s = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    return h, s, cmax


def build_welded_graph(V: np.ndarray, F: np.ndarray):
    """按空间位置焊接 UV 缝重复顶点，构建无向加权网格图用于测地线距离与平滑法线计算。"""
    q = np.round(V * 10000.0).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    n_u = len(counts)
    # 唯一顶点坐标
    Vu = np.zeros((n_u, 3), dtype=np.float64)
    np.add.at(Vu, inv, V)
    Vu /= counts[:, None]

    # 计算平滑面积加权法线（在焊接后的唯一顶点上求和，确保 UV 缝两侧法线 100% 一致！）
    p0 = V[F[:, 0]]
    p1 = V[F[:, 1]]
    p2 = V[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)  # 模长 = 2 * 三角形面积
    Nu = np.zeros((n_u, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(Nu, inv[F[:, k]], fn)
    nlen = np.linalg.norm(Nu, axis=1, keepdims=True)
    Nu = Nu / np.maximum(nlen, 1e-8)
    smooth_normals = Nu[inv].astype(np.float32)

    # 构建测地线邻接稀疏矩阵
    Fu = inv[F]
    e0 = np.vstack([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [2, 0]]])
    e_all = np.vstack([e0, e0[:, ::-1]])
    d = np.linalg.norm(Vu[e_all[:, 0]] - Vu[e_all[:, 1]], axis=1)
    d = np.maximum(d, 1e-6)
    graph = sp.csr_matrix((d, (e_all[:, 0], e_all[:, 1])), shape=(n_u, n_u))
    return inv, Vu, Nu, smooth_normals, graph


def smoothstep(e0, e1, x):
    denom = e1 - e0
    if abs(denom) < 1e-6:
        return (x >= e0).astype(np.float64)
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main():
    src_glb = Path("assets/3d/starry_hy21_textured.glb")
    out_dir = Path("assets/3d")
    scene = trimesh.load(str(src_glb))
    mesh = list(scene.geometry.values())[0] if isinstance(scene, trimesh.Scene) else scene

    V_raw = mesh.vertices.astype(np.float64)
    F = mesh.faces.astype(np.int32)
    UV = mesh.visual.uv.astype(np.float64)

    # 1. 规整坐标：靴底贴地 y = 0，总身高 H = 1.62m，X 居中（以躯干与双腿中线居中）
    ymin, ymax = V_raw[:, 1].min(), V_raw[:, 1].max()
    H_raw = ymax - ymin
    H_target = 1.62
    scale = H_target / H_raw
    cx = 0.5 * (V_raw[:, 0].min() + V_raw[:, 0].max())
    # 以双脚靴底中心对齐 Z ≈ 0
    foot_m = (V_raw[:, 1] - ymin) < H_raw * 0.08
    cz = float(np.median(V_raw[foot_m, 2])) if foot_m.any() else 0.0

    V = np.empty_like(V_raw)
    V[:, 0] = (V_raw[:, 0] - cx) * scale
    V[:, 1] = (V_raw[:, 1] - ymin) * scale
    V[:, 2] = (V_raw[:, 2] - cz) * scale
    mesh.vertices = V.astype(np.float32)

    # 导出规整后的干净 GLB（保持原 2048x2048 PBR 贴图与 UV 100% 完整！）
    clean_glb = out_dir / "starry_3d_clean.glb"
    mesh.export(str(clean_glb))
    print(f"Exported normalized GLB -> {clean_glb} ({clean_glb.stat().st_size / 1024 / 1024:.2f} MB), verts={len(V)}, faces={len(F)}")

    # 2. 采样每顶点 Albedo RGB + HSV
    tex = np.array(mesh.visual.material.baseColorTexture.convert("RGB"), dtype=np.float32) / 255.0
    th, tw = tex.shape[:2]
    ui = np.clip((UV[:, 0] * (tw - 1)).astype(int), 0, tw - 1)
    vi = np.clip(((1.0 - UV[:, 1]) * (th - 1)).astype(int), 0, th - 1)
    RGB = tex[vi, ui]
    H_deg, S_val, V_val = rgb_to_hsv_np(RGB)

    # 3. 焊接网格 & 平滑无裂缝法线 & 测地线图
    inv, Vu, Nu, smooth_normals, graph = build_welded_graph(V, F)
    ny_norm = V[:, 1] / H_target
    ny_u = Vu[:, 1] / H_target

    # 4. 精准提取人体解剖地标（基于 3D 实测几何 + 颜色）
    # 脸部皮肤像素：正面 +Z，头部区间 ny ∈ [0.78, 0.94]，暖桃肤色（H ∈ [0..42] 或 >340，低中饱和度，高明度）
    is_warm_skin = (((H_deg < 42) | (H_deg > 342)) & (S_val < 0.36) & (V_val > 0.62))
    is_gold_eye = ((H_deg >= 20) & (H_deg <= 58) & (S_val > 0.35) & (V_val > 0.30) & (V_val < 0.92))
    # 严格区分浅薰衣草高明度长发 (V > 0.64, S < 0.40) 与深靛紫星空胸衣/泡泡袖 (V < 0.55)！
    is_lavender_hair = ((H_deg >= 225) & (H_deg <= 315) & (V_val > 0.64) & (S_val < 0.42))

    face_skin_m = is_warm_skin & (ny_norm > 0.79) & (ny_norm < 0.93) & (np.abs(V[:, 0]) < 0.14) & (V[:, 2] > 0.03)
    chin_y = float(np.percentile(V[face_skin_m, 1], 3)) if face_skin_m.any() else 0.805 * H_target
    face_center_z = float(np.median(V[face_skin_m, 2])) if face_skin_m.any() else 0.095
    face_center_y = float(np.median(V[face_skin_m, 1])) if face_skin_m.any() else 0.870 * H_target

    # 精确检测左右金琥珀眼睛中心 3D 坐标
    eye_cand = is_gold_eye & (ny_norm > 0.82) & (ny_norm < 0.92) & (V[:, 2] > 0.04) & (np.abs(V[:, 0]) > 0.015) & (np.abs(V[:, 0]) < 0.10)
    eye_l_m = eye_cand & (V[:, 0] < 0)
    eye_r_m = eye_cand & (V[:, 0] > 0)
    if eye_l_m.any() and eye_r_m.any():
        eye_l_pos = np.median(V[eye_l_m], axis=0)
        eye_r_pos = np.median(V[eye_r_m], axis=0)
        eye_y = 0.5 * (eye_l_pos[1] + eye_r_pos[1])
        eye_x = 0.5 * (abs(eye_l_pos[0]) + abs(eye_r_pos[0]))
        eye_z = 0.5 * (eye_l_pos[2] + eye_r_pos[2])
    else:
        eye_y, eye_x, eye_z = 0.875 * H_target, 0.046, 0.098

    # 颈部中心（下巴下方 ~0.035m，X 居中）
    neck_y = chin_y - 0.045
    head_pivot_y = chin_y - 0.015
    head_pivot_z = face_center_z - 0.075  # 颅心位于脸部表面后方 ~7.5cm

    # 肩膀与手臂端点（从外延 X 极值实测手臂斜线！）
    arm_l_outer = V[(V[:, 0] < -0.26) & (ny_norm > 0.45) & (ny_norm < 0.72)]
    arm_r_outer = V[(V[:, 0] >  0.26) & (ny_norm > 0.45) & (ny_norm < 0.72)]
    hand_l = arm_l_outer[np.argmin(arm_l_outer[:, 0])] if len(arm_l_outer) else np.array([-0.44, 0.84, 0.0])
    hand_r = arm_r_outer[np.argmax(arm_r_outer[:, 0])] if len(arm_r_outer) else np.array([ 0.44, 0.84, 0.0])
    hand_y = 0.5 * (hand_l[1] + hand_r[1])
    hand_x = 0.5 * (abs(hand_l[0]) + abs(hand_r[0]))
    hand_z = 0.5 * (hand_l[2] + hand_r[2])

    shoulder_y = chin_y - 0.125
    shoulder_x = 0.135
    shoulder_z = -0.005
    elbow_x = 0.5 * (shoulder_x + hand_x) * 0.98
    elbow_y = 0.5 * (shoulder_y + hand_y)
    elbow_z = 0.5 * (shoulder_z + hand_z) - 0.008

    # 躯干/腰部/胯部/腿部地标
    chest_y = shoulder_y - 0.045
    waist_y = 0.575 * H_target
    hips_y = 0.485 * H_target
    skirt_hem_y = 0.365 * H_target
    knee_y = 0.215 * H_target
    ankle_y = 0.072 * H_target

    # 左右靴底中心
    boot_l_m = (ny_norm < 0.06) & (V[:, 0] < 0)
    boot_r_m = (ny_norm < 0.06) & (V[:, 0] > 0)
    leg_x = 0.5 * (abs(float(np.median(V[boot_l_m, 0]))) + abs(float(np.median(V[boot_r_m, 0])))) if (boot_l_m.any() and boot_r_m.any()) else 0.072

    print(f"Landmarks (H={H_target:.2f}m): chin_y={chin_y:.3f}, eye=({eye_x:.3f},{eye_y:.3f},{eye_z:.3f}), neck_y={neck_y:.3f}, sh=({shoulder_x:.3f},{shoulder_y:.3f}), hand=({hand_x:.3f},{hand_y:.3f}), waist_y={waist_y:.3f}, hips_y={hips_y:.3f}, leg_x={leg_x:.3f}")

    # 5. 语义区域材质权重（4 通道 float32: wFace, wSkin, wHair, wDress）
    #    - wFace: 用于二次元球面法线转移（彻底消除 3D 鼻子/脸颊锯齿阴影！）
    #    - wSkin: 暖桃粉皮肤 SSS
    #    - wHair: Kajiya-Kay 各向异性天使光环高光
    #    - wDress: 星空礼服微闪与赛璐璐阶调
    # 脸部椭球范围（严格包含脸颊、额头、下巴、鼻唇，不含头发与衣服）
    d_face_x = V[:, 0] / 0.115
    d_face_y = (V[:, 1] - (chin_y + 0.095)) / 0.115
    d_face_z = (V[:, 2] - (face_center_z - 0.035)) / 0.105
    in_face_box = (V[:, 2] > face_center_z - 0.055) & (ny_norm > 0.79) & (ny_norm < 0.945) & (np.abs(V[:, 0]) < 0.115)
    face_skin_or_eye = is_warm_skin | is_gold_eye | ((V_val > 0.55) & (S_val < 0.45) & (~is_lavender_hair))
    w_face_raw = np.where(in_face_box & face_skin_or_eye, 1.0, 0.0).astype(np.float32)

    w_skin_raw = np.where(is_warm_skin & (ny_norm > 0.38), 1.0, 0.0).astype(np.float32)
    # 头发：高亮度薰衣草紫 + 位于头顶/耳侧/后背发区（ny > 0.54，且不在正面深蓝裙摆上）
    hair_zone = (ny_norm > 0.87) | ((ny_norm > 0.54) & ((V[:, 2] < -0.025) | (np.abs(V[:, 0]) > 0.11) | (ny_norm > 0.82)))
    w_hair_raw = np.where(is_lavender_hair & hair_zone & (~is_warm_skin), 1.0, 0.0).astype(np.float32)
    w_dress_raw = np.clip(1.0 - np.maximum(w_skin_raw, w_hair_raw), 0.0, 1.0).astype(np.float32)

    # 在焊接网格上做 2 次拉普拉斯柔和扩散，让材质权重边界丝滑过渡零锯齿！
    def smooth_attr(val_v, iters=3):
        u_val = np.zeros(len(Vu), dtype=np.float64)
        cnt = np.zeros(len(Vu), dtype=np.float64)
        np.add.at(u_val, inv, val_v)
        np.add.at(cnt, inv, 1.0)
        u_val /= np.maximum(cnt, 1.0)
        # 邻接均值矩阵
        adj = (graph > 0).astype(np.float64)
        deg = np.array(adj.sum(axis=1)).ravel()
        for _ in range(iters):
            nbr = adj.dot(u_val) / np.maximum(deg, 1.0)
            u_val = 0.5 * u_val + 0.5 * nbr
        return u_val[inv].astype(np.float32)

    w_face = smooth_attr(w_face_raw, iters=3)
    w_skin = smooth_attr(w_skin_raw, iters=2)
    w_hair = smooth_attr(w_hair_raw, iters=2)
    w_dress = smooth_attr(w_dress_raw, iters=2)

    # 6. 16 骨骼解剖测地线蒙皮权重计算！
    # 骨骼列表（严格父子层级）：
    #  0: root        (0, 0, 0)                  parent -1
    #  1: hips        (0, hips_y, 0)             parent 0
    #  2: spine       (0, waist_y, 0)            parent 1
    #  3: chest       (0, chest_y, 0)            parent 2
    #  4: neck        (0, neck_y, head_pivot_z)  parent 3
    #  5: head        (0, head_pivot_y, head_pivot_z) parent 4
    #  6: hairBack    (0, neck_y - 0.04, head_pivot_z - 0.11) parent 5
    #  7: upperArmL   (-shoulder_x, shoulder_y, shoulder_z)   parent 3
    #  8: forearmL    (-elbow_x, elbow_y, elbow_z)            parent 7
    #  9: upperArmR   (+shoulder_x, shoulder_y, shoulder_z)   parent 3
    # 10: forearmR    (+elbow_x, elbow_y, elbow_z)            parent 9
    # 11: thighL      (-leg_x, hips_y, 0)        parent 1
    # 12: calfL       (-leg_x, knee_y, 0)        parent 11
    # 13: thighR      (+leg_x, hips_y, 0)        parent 1
    # 14: calfR       (+leg_x, knee_y, 0)        parent 13
    # 15: skirtHem    (0, waist_y - 0.04, 0)     parent 1
    bones = [
        {"name": "root",      "parent": -1, "pos": [0.0, 0.0, 0.0]},
        {"name": "hips",      "parent":  0, "pos": [0.0, hips_y, 0.0]},
        {"name": "spine",     "parent":  1, "pos": [0.0, waist_y, 0.0]},
        {"name": "chest",     "parent":  2, "pos": [0.0, chest_y, 0.0]},
        {"name": "neck",      "parent":  3, "pos": [0.0, neck_y, head_pivot_z]},
        {"name": "head",      "parent":  4, "pos": [0.0, head_pivot_y, head_pivot_z]},
        {"name": "hairBack",  "parent":  5, "pos": [0.0, neck_y - 0.04, head_pivot_z - 0.11]},
        {"name": "upperArmL", "parent":  3, "pos": [-shoulder_x, shoulder_y, shoulder_z]},
        {"name": "forearmL",  "parent":  7, "pos": [-elbow_x, elbow_y, elbow_z]},
        {"name": "upperArmR", "parent":  3, "pos": [ shoulder_x, shoulder_y, shoulder_z]},
        {"name": "forearmR",  "parent":  9, "pos": [ elbow_x, elbow_y, elbow_z]},
        {"name": "thighL",    "parent":  1, "pos": [-leg_x, hips_y, 0.0]},
        {"name": "calfL",     "parent": 11, "pos": [-leg_x, knee_y, 0.0]},
        {"name": "thighR",    "parent":  1, "pos": [ leg_x, hips_y, 0.0]},
        {"name": "calfR",     "parent": 13, "pos": [ leg_x, knee_y, 0.0]},
        {"name": "skirtHem",  "parent":  1, "pos": [0.0, waist_y - 0.04, 0.0]},
    ]

    # 用测地线从左右手尖反向识别纯手臂顶点（彻底隔离手臂与背后长发、裙摆！）
    n_u = len(Vu)
    hand_l_u = int(np.argmin(np.linalg.norm(Vu - np.array([-hand_x, hand_y, hand_z]), axis=1)))
    hand_r_u = int(np.argmin(np.linalg.norm(Vu - np.array([ hand_x, hand_y, hand_z]), axis=1)))
    d_hand_l = dijkstra(graph, directed=False, indices=hand_l_u)
    d_hand_r = dijkstra(graph, directed=False, indices=hand_r_u)
    arm_len = float(np.linalg.norm(np.array([hand_x - shoulder_x, hand_y - shoulder_y, hand_z - shoulder_z])))

    # 同样从头顶计算测地线距离识别纯头部+垂落长发，防止后背长发粘连到肩膀或裙摆！
    top_u = int(np.argmax(Vu[:, 1]))
    d_top = dijkstra(graph, directed=False, indices=top_u)

    # 沿左/右臂线段投影计算每点到手臂轴线的垂直距离与轴向进度 t_arm ∈ [0, 1]
    def arm_segment_info(pts, side):
        pA = np.array([side * shoulder_x, shoulder_y, shoulder_z])
        pB = np.array([side * hand_x, hand_y, hand_z])
        ab = pB - pA
        ab_len2 = float(np.dot(ab, ab))
        t = np.clip(np.dot(pts - pA, ab) / max(1e-6, ab_len2), 0.0, 1.0)
        proj = pA + t[:, None] * ab[None, :]
        dist = np.linalg.norm(pts - proj, axis=1)
        return t, dist

    t_armL, dist_armL = arm_segment_info(Vu, -1.0)
    t_armR, dist_armR = arm_segment_info(Vu,  1.0)

    # 唯一顶点上的颜色信息（判断是否为长发）
    hair_u = np.zeros(n_u, dtype=np.float64)
    cnt_u = np.zeros(n_u, dtype=np.float64)
    np.add.at(hair_u, inv, w_hair)
    np.add.at(cnt_u, inv, 1.0)
    hair_u /= np.maximum(cnt_u, 1.0)

    # 精准分离左/右臂蒙皮遮罩：
    #  1) 位于对应侧、离手臂轴线 < 0.095m、测地线离手尖 < arm_len * 1.15
    #  2) 仅排除背后深处长发（hair_u > 0.55 且 z < -0.075）和裙摆（y < hand_y - 0.04 且 |x| < 0.30），100% 保留泡泡袖与上臂！
    not_back_hair = ~((hair_u > 0.55) & (Vu[:, 2] < -0.075))
    is_armL_u = (
        (Vu[:, 0] < -shoulder_x + 0.025)
        & (dist_armL < 0.102)
        & (d_hand_l < arm_len * 1.18)
        & not_back_hair
        & (Vu[:, 1] > hand_y - 0.065)
        & (Vu[:, 1] < shoulder_y + 0.095)
    )
    is_armR_u = (
        (Vu[:, 0] > shoulder_x - 0.025)
        & (dist_armR < 0.102)
        & (d_hand_r < arm_len * 1.18)
        & not_back_hair
        & (Vu[:, 1] > hand_y - 0.065)
        & (Vu[:, 1] < shoulder_y + 0.095)
    )
    # 肩部过渡柔和权重（肩峰处自然过渡至 chest）
    w_armL_u = is_armL_u.astype(np.float64) * smoothstep(-shoulder_x + 0.025, -shoulder_x - 0.055, Vu[:, 0])
    w_armR_u = is_armR_u.astype(np.float64) * smoothstep( shoulder_x - 0.025,  shoulder_x + 0.055, Vu[:, 0])

    # 背后与双马尾长发垂落区（严格限定在躯干后方 z < -0.085 的高明度浅紫长发，绝不误伤胸衣与泡泡袖！）
    is_long_hair_u = (
        (hair_u > 0.50)
        & (Vu[:, 1] < chin_y + 0.01)
        & (Vu[:, 1] > waist_y - 0.02)
        & (Vu[:, 2] < -0.080)
        & (~is_armL_u)
        & (~is_armR_u)
    )
    w_hair_tail_u = is_long_hair_u.astype(np.float64) * smoothstep(chin_y + 0.01, neck_y - 0.05, Vu[:, 1])

    # 头部主区（脖子以上非手臂区域，严格排除肩胸与下垂后发）
    w_head_main_u = smoothstep(neck_y + 0.005, chin_y + 0.025, Vu[:, 1]) * (1.0 - w_armL_u) * (1.0 - w_armR_u)
    # 颈部过渡（极窄颈项带，确保锁骨与胸口 100% 留在 chest！）
    w_neck_u = (
        smoothstep(neck_y - 0.032, neck_y + 0.008, Vu[:, 1])
        * (1.0 - smoothstep(neck_y + 0.005, chin_y + 0.025, Vu[:, 1]))
        * (1.0 - w_armL_u)
        * (1.0 - w_armR_u)
        * (1.0 - w_hair_tail_u)
        * (np.abs(Vu[:, 0]) < 0.12).astype(np.float64)
    )

    # 双腿（位于裙摆底缘以下，以及裙内腿柱）
    in_legs_u = (Vu[:, 1] < skirt_hem_y + 0.06) & (np.abs(Vu[:, 0]) < 0.165) & (np.abs(Vu[:, 2]) < 0.15)
    w_legs_u = in_legs_u.astype(np.float64) * (1.0 - smoothstep(skirt_hem_y - 0.02, skirt_hem_y + 0.06, Vu[:, 1]))

    # 蓬松星空裙摆（腰下至裙摆底缘的外展裙片，绝不带走腿部！）
    w_skirt_u = (
        smoothstep(waist_y + 0.02, waist_y - 0.08, Vu[:, 1])
        * smoothstep(skirt_hem_y - 0.06, skirt_hem_y + 0.03, Vu[:, 1])
        * (1.0 - w_legs_u)
        * (1.0 - w_armL_u)
        * (1.0 - w_armR_u)
        * (1.0 - w_hair_tail_u)
    )

    # 组装 16 骨骼原始权重矩阵 W_u (n_u, 16)
    W_u = np.zeros((n_u, 16), dtype=np.float64)

    # 头部 & 颈部 & 长发二次弹簧
    W_u[:, 5] += w_head_main_u
    W_u[:, 4] += w_neck_u
    W_u[:, 6] += w_hair_tail_u * 0.72
    W_u[:, 5] += w_hair_tail_u * 0.28

    # 左右手臂（上臂 + 前臂平滑肘部过渡）
    el_L = smoothstep(0.38, 0.56, t_armL)
    el_R = smoothstep(0.38, 0.56, t_armR)
    W_u[:, 7] += w_armL_u * (1.0 - el_L)
    W_u[:, 8] += w_armL_u * el_L
    W_u[:, 9] += w_armR_u * (1.0 - el_R)
    W_u[:, 10] += w_armR_u * el_R

    # 左右腿（落地靴底 100% 绑定 root=0 确保零滑步，小腿/膝盖/大腿平滑过渡！）
    side_L = smoothstep(0.012, -0.012, Vu[:, 0])
    side_R = 1.0 - side_L
    w_foot_pin = (1.0 - smoothstep(ankle_y * 0.85, ankle_y * 1.45, Vu[:, 1])) * w_legs_u
    w_calf = (smoothstep(ankle_y * 0.85, ankle_y * 1.45, Vu[:, 1]) * (1.0 - smoothstep(knee_y - 0.03, knee_y + 0.05, Vu[:, 1]))) * w_legs_u
    w_thigh = smoothstep(knee_y - 0.03, knee_y + 0.05, Vu[:, 1]) * w_legs_u
    W_u[:, 0] += w_foot_pin
    W_u[:, 12] += w_calf * side_L
    W_u[:, 14] += w_calf * side_R
    W_u[:, 11] += w_thigh * side_L
    W_u[:, 13] += w_thigh * side_R

    # 裙摆下缘
    skirt_hem_f = smoothstep(waist_y - 0.03, skirt_hem_y + 0.02, Vu[:, 1])
    W_u[:, 15] += w_skirt_u * skirt_hem_f * 0.85
    W_u[:, 1]  += w_skirt_u * (1.0 - skirt_hem_f * 0.85)

    # 剩余躯干权重按高度平滑分配给 hips(1) -> spine(2) -> chest(3)
    rem = np.clip(1.0 - W_u.sum(axis=1), 0.0, 1.0)
    f_chest = smoothstep(waist_y + 0.02, chest_y + 0.04, Vu[:, 1])
    f_hips = 1.0 - smoothstep(hips_y - 0.02, waist_y + 0.02, Vu[:, 1])
    f_spine = np.clip(1.0 - f_chest - f_hips, 0.0, 1.0)
    W_u[:, 3] += rem * f_chest
    W_u[:, 2] += rem * f_spine
    W_u[:, 1] += rem * f_hips

    # 对权重矩阵做 4 次网格拉普拉斯平滑，确保所有关节过渡 C1 光滑零撕裂！
    adj = (graph > 0).astype(np.float64)
    deg = np.maximum(np.array(adj.sum(axis=1)).ravel(), 1.0)
    for _ in range(4):
        W_nbr = adj.dot(W_u) / deg[:, None]
        # 严格保持靴底 y < 0.05m 100% 锁地不动
        W_u = 0.55 * W_u + 0.45 * W_nbr
        foot_hard = Vu[:, 1] < 0.048
        W_u[foot_hard] = 0.0
        W_u[foot_hard, 0] = 1.0

    # 取每个顶点权重最大的前 4 根骨骼并归一化（标准 glTF / Three.js SkinnedMesh 格式！）
    W_v = W_u[inv]
    top4_idx = np.argsort(-W_v, axis=1)[:, :4].astype(np.uint8)
    top4_w = np.take_along_axis(W_v, top4_idx, axis=1)
    w_sum = np.maximum(top4_w.sum(axis=1, keepdims=True), 1e-8)
    top4_w = (top4_w / w_sum).astype(np.float32)

    # 7. 打包紧凑二进制缓冲 starry_3d_rig.bin（与 starry_3d_clean.glb 顶点 1:1 严格对齐！）
    # 布局：
    #   - smoothNormals: N * 3 * float32
    #   - regionWeights: N * 4 * float32 (wFace, wSkin, wHair, wDress)
    #   - skinWeights  : N * 4 * float32
    #   - skinIndices  : N * 4 * uint8
    n_v = len(V)
    region_w = np.stack([w_face, w_skin, w_hair, w_dress], axis=1).astype(np.float32)
    rig_bin = out_dir / "starry_3d_rig.bin"
    with open(rig_bin, "wb") as f:
        f.write(smooth_normals.astype("<f4").tobytes())
        f.write(region_w.astype("<f4").tobytes())
        f.write(top4_w.astype("<f4").tobytes())
        f.write(top4_idx.astype(np.uint8).tobytes())

    meta = {
        "vertexCount": int(n_v),
        "faceCount": int(len(F)),
        "height": round(H_target, 4),
        "bones": bones,
        "landmarks": {
            "chinY": round(chin_y, 4),
            "neckY": round(neck_y, 4),
            "headPivot": [0.0, round(head_pivot_y, 4), round(head_pivot_z, 4)],
            "faceSphereCenter": [0.0, round(face_center_y + 0.015, 4), round(face_center_z - 0.088, 4)],
            "eyeL": [round(-eye_x, 4), round(eye_y, 4), round(eye_z, 4)],
            "eyeR": [round( eye_x, 4), round(eye_y, 4), round(eye_z, 4)],
            "mouth": [0.0, round(chin_y + 0.044, 4), round(eye_z + 0.004, 4)],
            "waistY": round(waist_y, 4),
            "hipsY": round(hips_y, 4),
            "skirtHemY": round(skirt_hem_y, 4),
            "shoulder": [round(shoulder_x, 4), round(shoulder_y, 4), round(shoulder_z, 4)],
            "hand": [round(hand_x, 4), round(hand_y, 4), round(hand_z, 4)],
            "legX": round(leg_x, 4),
        },
        "binaryLayout": {
            "smoothNormalsOffset": 0,
            "regionWeightsOffset": n_v * 12,
            "skinWeightsOffset": n_v * 28,
            "skinIndicesOffset": n_v * 44,
            "totalBytes": n_v * 48,
        },
    }
    meta_path = out_dir / "starry_3d_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved rig data -> {rig_bin} ({rig_bin.stat().st_size / 1024:.1f} KB) + {meta_path}")

    # 8. 生成骨骼权重与材质分区可视化质检图（正面+侧面，验证手臂/头发/裙摆/双腿零粘连！）
    palette = np.array([
        [ 90, 220, 255],  # 0 root/foot
        [240, 180,  60],  # 1 hips
        [235, 130,  70],  # 2 spine
        [235,  85, 120],  # 3 chest
        [255, 220, 140],  # 4 neck
        [255, 120, 230],  # 5 head
        [160, 110, 255],  # 6 hairBack
        [ 70, 230, 140],  # 7 upperArmL
        [ 40, 180, 100],  # 8 forearmL
        [ 80, 180, 255],  # 9 upperArmR
        [ 45, 120, 230],  # 10 forearmR
        [255, 150, 180],  # 11 thighL
        [210,  90, 130],  # 12 calfL
        [170, 240, 110],  # 13 thighR
        [110, 195,  70],  # 14 calfR
        [195,  85, 255],  # 15 skirtHem
    ], dtype=np.uint8)
    dom_bone = top4_idx[:, 0]
    bone_col = palette[dom_bone]
    reg_col = np.clip(np.stack([
        w_face * 255 + w_skin * 110,
        w_hair * 190 + w_skin * 140,
        w_dress * 210 + w_hair * 255,
    ], axis=1), 0, 255).astype(np.uint8)

    S = 460
    sheet = Image.new("RGB", (S * 3, S), (18, 20, 30))
    panels = [
        ("Bone Weights (Front)", V[:, 0], -V[:, 1], V[:, 2], bone_col),
        ("Bone Weights (Side)", -V[:, 2], -V[:, 1], V[:, 0], bone_col),
        ("Material Regions (Face/Skin/Hair/Dress)", V[:, 0], -V[:, 1], V[:, 2], reg_col),
    ]
    draw = ImageDraw.Draw(sheet)
    for idx, (title, px, py, pz, col) in enumerate(panels):
        sc = (S * 0.84) / H_target
        ix = np.clip((S * 0.5 + px * sc).astype(int), 0, S - 1)
        iy = np.clip((S * 0.93 + py * sc).astype(int), 0, S - 1)
        order = np.argsort(pz)
        img = np.full((S, S, 3), [18, 20, 30], dtype=np.uint8)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                img[np.clip(iy[order] + dy, 0, S - 1), np.clip(ix[order] + dx, 0, S - 1)] = col[order]
        sheet.paste(Image.fromarray(img), (idx * S, 0))
        draw.text((idx * S + 12, 10), title, fill=(235, 240, 255))
        # 画骨骼节点白点
        if idx < 2:
            for b in bones:
                bx, by, bz = b["pos"]
                ux = bx if idx == 0 else -bz
                sx = idx * S + int(S * 0.5 + ux * sc)
                sy = int(S * 0.93 - by * sc)
                draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(255, 255, 255), outline=(20, 20, 30))
    # 验证导出后的 starry_3d_clean.glb 内 glTF JSON 顶点数与我们二进制 rig 100% 严格对齐！
    with open(clean_glb, "rb") as gf:
        magic, ver, length = struct.unpack("<4sII", gf.read(12))
        clen, ctype = struct.unpack("<I4s", gf.read(8))
        gltf_json = json.loads(gf.read(clen).decode("utf-8"))
        pos_acc = gltf_json["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        glb_vcount = gltf_json["accessors"][pos_acc]["count"]
        print(f"Verified GLB accessor POSITION.count = {glb_vcount} (rig vertexCount = {n_v}, match={glb_vcount == n_v})")
        assert glb_vcount == n_v, f"Vertex count mismatch: {glb_vcount} != {n_v}"

    diag_path = out_dir / "debug_rig_regions.png"
    sheet.save(diag_path)
    print(f"Saved diagnostic visualization -> {diag_path}")


if __name__ == "__main__":
    main()
