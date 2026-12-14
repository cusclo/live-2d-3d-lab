#!/usr/bin/env python3
"""
Route A 3D 资产构建管线：
1. 将 NB3 生成的 3D-ready 正面 A-Pose 图与 4 视图三视图裁切规整为标准输入。
2. 调用公开免费 Hunyuan3D-2.1 / Hunyuan3D-2mv / TripoSG 重建带 PBR 贴图的真实 3D `.glb` 网格。
3. 使用 trimesh 打印网格统计信息（顶点数、面数、贴图通道、包围盒）供后续自动绑骨与 Three.js 渲染。
"""
import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh
from gradio_client import Client, handle_file
from PIL import Image


def pad_to_square(im: Image.Image, target: int = 1024, margin: float = 0.06) -> Image.Image:
    im = im.convert("RGB")
    arr = np.array(im)
    # 找到非纯白包围盒
    mask = (arr.min(axis=2) < 245)
    ys, xs = np.where(mask)
    if len(ys) > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        im = im.crop((x0, y0, x1, y1))
    w, h = im.size
    inner = int(round(target * (1.0 - 2.0 * margin)))
    scale = inner / max(1, max(w, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (target, target), (255, 255, 255))
    can.paste(im_r, ((target - nw) // 2, (target - nh) // 2))
    return can


def prepare_views(front_src: Path, turnaround_src: Path, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    front_im = pad_to_square(Image.open(front_src), target=1024, margin=0.06)
    p_front = out_dir / "starry_front_3d.png"
    front_im.save(p_front)
    paths["front_hq"] = p_front

    sheet = Image.open(turnaround_src).convert("RGB")
    sw, sh = sheet.size
    col_w = sw / 4.0
    # 列顺序: 0=Front, 1=Right Profile (facing right -> character's right side? wait: facing right shows character's LEFT side!), 2=Back, 3=Left Profile (facing left shows character's RIGHT side!)
    # Hunyuan3D-2mv 约定：left = 角色左侧视角（人物朝左/右均会由模型对齐，标准 4 视按正/右/背/左分别导出）
    names = ["mv_front", "mv_profile_r", "mv_back", "mv_profile_l"]
    for idx, nm in enumerate(names):
        c0 = int(round(idx * col_w))
        c1 = int(round((idx + 1) * col_w))
        cell = sheet.crop((c0, 0, c1, sh))
        sq = pad_to_square(cell, target=768, margin=0.06)
        p = out_dir / f"{nm}.png"
        sq.save(p)
        paths[nm] = p
    print(f"Prepared 3D input views in {out_dir}: {list(paths.keys())}")
    return paths


def inspect_glb(glb_path: Path):
    scene = trimesh.load(str(glb_path))
    if isinstance(scene, trimesh.Scene):
        geoms = list(scene.geometry.values())
        print(f"GLB Scene: {glb_path.name} ({glb_path.stat().st_size / 1024 / 1024:.2f} MB), {len(geoms)} geometries")
        for k, g in scene.geometry.items():
            vis = getattr(g, "visual", None)
            has_uv = hasattr(vis, "uv") and vis.uv is not None
            mat = getattr(vis, "material", None)
            bmin, bmax = g.bounds
            print(f"  - {k}: verts={len(g.vertices)}, faces={len(g.faces)}, has_uv={has_uv}, mat={type(mat).__name__}, bounds={np.round(bmin,3)}..{np.round(bmax,3)}")
    else:
        print(f"GLB Mesh: {glb_path.name} ({glb_path.stat().st_size / 1024 / 1024:.2f} MB), verts={len(scene.vertices)}, faces={len(scene.faces)}")


def run_hunyuan_space(space_name: str, front_path: Path, paths: dict[str, Path], out_dir: Path, tag: str, use_mv: bool = False, steps: int = 30) -> Path | None:
    print(f"Trying {space_name} (/generation_all, use_mv={use_mv}, steps={steps})...")
    t0 = time.time()
    try:
        client = Client(space_name, verbose=False, httpx_kwargs={"timeout": 300.0})
        kw = dict(
            image=None if use_mv else handle_file(str(front_path)),
            mv_image_front=handle_file(str(paths["mv_front"])) if use_mv else None,
            mv_image_back=handle_file(str(paths["mv_back"])) if use_mv else None,
            mv_image_left=handle_file(str(paths["mv_profile_l"])) if use_mv else None,
            mv_image_right=handle_file(str(paths["mv_profile_r"])) if use_mv else None,
            steps=steps,
            guidance_scale=5.5,
            seed=42,
            octree_resolution=320,
            check_box_rembg=True,
            num_chunks=8000,
            randomize_seed=False,
            api_name="/generation_all",
        )
        if space_name != "tencent/Hunyuan3D-2.1":
            kw["caption"] = None
        res = client.predict(**kw)
        print(f"  {space_name} finished in {time.time() - t0:.1f}s! raw={res[0]} | {res[1]}")
        print(f"  mesh_stats: {res[3]}")
        white_src = res[0]["value"] if isinstance(res[0], dict) else res[0]
        tex_src = res[1]["value"] if isinstance(res[1], dict) else res[1]
        if white_src and Path(white_src).exists():
            shutil.copy2(white_src, out_dir / f"starry_{tag}_white{Path(white_src).suffix}")
        if tex_src and Path(tex_src).exists():
            dst = out_dir / f"starry_{tag}_textured{Path(tex_src).suffix}"
            shutil.copy2(tex_src, dst)
            if dst.suffix.lower() == ".glb":
                inspect_glb(dst)
            return dst
        return None
    except Exception as e:
        print(f"  {space_name} /generation_all failed ({time.time() - t0:.1f}s): {e}")
        traceback.print_exc(limit=4)
        # 如果纹理步超时或报错，尝试至少拉回高精度白模 /shape_generation
        try:
            print(f"  Fallback: trying {space_name} /shape_generation...")
            t1 = time.time()
            client = Client(space_name, verbose=False, httpx_kwargs={"timeout": 300.0})
            kw["api_name"] = "/shape_generation"
            res = client.predict(**kw)
            src = res[0]["value"] if isinstance(res[0], dict) else res[0]
            if src and Path(src).exists():
                dst = out_dir / f"starry_{tag}_shape{Path(src).suffix}"
                shutil.copy2(src, dst)
                print(f"  Saved shape-only mesh in {time.time() - t1:.1f}s -> {dst}")
                inspect_glb(dst)
                return dst
        except Exception as e2:
            print(f"  {space_name} /shape_generation also failed: {e2}")
        return None


def run_triposg(front_path: Path, out_dir: Path) -> Path | None:
    print("[3/3] Trying VAST-AI/TripoSG (/image_to_3d + /run_texture)...")
    t0 = time.time()
    try:
        client = Client("VAST-AI/TripoSG", verbose=False)
        seg = client.predict(image=handle_file(str(front_path)), api_name="/run_segmentation")
        seg_path = seg["path"] if isinstance(seg, dict) and seg.get("path") else str(front_path)
        mesh_glb = client.predict(
            image=handle_file(seg_path),
            seed=42,
            num_inference_steps=50,
            guidance_scale=7.0,
            simplify=True,
            target_face_num=80000,
            api_name="/image_to_3d",
        )
        m_path = mesh_glb["value"] if isinstance(mesh_glb, dict) else mesh_glb
        shutil.copy2(m_path, out_dir / "starry_triposg_white.glb")
        tex_glb = client.predict(
            image=handle_file(seg_path),
            mesh_path=handle_file(m_path),
            seed=42,
            api_name="/run_texture",
        )
        t_path = tex_glb["value"] if isinstance(tex_glb, dict) else tex_glb
        dst = out_dir / "starry_triposg_textured.glb"
        shutil.copy2(t_path, dst)
        print(f"  TripoSG finished in {time.time() - t0:.1f}s!")
        inspect_glb(dst)
        return dst
    except Exception as e:
        print(f"  TripoSG failed ({time.time() - t0:.1f}s): {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--turnaround", required=True)
    ap.add_argument("--out-dir", default="assets/3d")
    ap.add_argument("--mode", choices=["auto", "hy21", "hy2mv", "triposg", "both"], default="auto")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    paths = prepare_views(Path(args.front), Path(args.turnaround), out_dir)

    if args.mode in ("auto", "hy21", "both"):
        res = run_hunyuan_space("tencent/Hunyuan3D-2.1", paths["front_hq"], paths, out_dir, "hy21", use_mv=False, steps=30)
        if res and "textured" in res.name and args.mode in ("auto", "hy21"):
            print(f"SUCCESS: {res}")
            return
    if args.mode in ("auto", "hy2", "both"):
        res = run_hunyuan_space("tencent/Hunyuan3D-2", paths["front_hq"], paths, out_dir, "hy2", use_mv=False, steps=30)
        if res and "textured" in res.name and args.mode in ("auto", "hy2"):
            print(f"SUCCESS: {res}")
            return
    if args.mode in ("auto", "hy2mv", "both"):
        res = run_hunyuan_space("tencent/Hunyuan3D-2mv", paths["front_hq"], paths, out_dir, "hy2mv", use_mv=True, steps=15)
        if res:
            print(f"SUCCESS: {res}")
            return
    if args.mode in ("auto", "triposg"):
        res = run_triposg(paths["front_hq"], out_dir)
        if res:
            print(f"SUCCESS: {res}")
            return
    print("ALL remote 3D spaces failed.")
    sys.exit(1)


if __name__ == "__main__":
    main()
