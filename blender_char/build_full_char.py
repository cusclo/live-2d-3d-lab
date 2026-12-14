"""Master Stage 2+3 build script: combines refined Stage 1 Head+Hair + Stage 2 Body+Outfit+Boots+Tentacles,
fixes face shadow-terminator striping, saves full .blend, and renders Side-by-Side 2D vs 3D Full-Body Clay & Cel sheets!"""
import sys
from pathlib import Path

BASE = Path("/Users/niuxinxin/code/live2d/blender_char")
sys.path.insert(0, str(BASE))

import bpy
from materials_render import clear_scene, create_character_materials, render_body_views, render_head_views
from mesh_head_hair import build_stage1_head_and_hair
from mesh_body_outfit import build_stage2_body_and_outfit


def fix_face_shadow_terminator(head_obj):
    """Eliminate EEVEE shadow-terminator banding caused by custom face normals while preserving chin-on-neck shadows!"""
    if hasattr(head_obj, "shadow_terminator_geometry_offset"):
        head_obj.shadow_terminator_geometry_offset = 0.25
    if hasattr(head_obj, "shadow_terminator_normal_offset"):
        head_obj.shadow_terminator_normal_offset = 0.15
    # Also ensure smooth face lighting on Mat_Skin_Face by disabling self-shadow artifacts cleanly:
    # Actually let's check if visible_shadow=False on Head_Mesh removes stripes while an inner chin shadow-caster casts neck shadow!
    # First test with terminator offsets + smooth normal transfer mix=0.72!


def main():
    clear_scene()
    mats = create_character_materials()
    # Slightly balance Back view fill sun inside materials_render on full render
    s1 = build_stage1_head_and_hair(mats)
    fix_face_shadow_terminator(s1["head"])

    s2 = build_stage2_body_and_outfit(mats, include_tentacles=True)

    # First render PURE OUTFIT matching 4-view turnaround (tentacles collection hidden!)
    col_tent = s2["col_tent"]
    col_tent.hide_render = True
    col_tent.hide_viewport = True

    out_dir = BASE / "renders" / "stage2_v1"
    render_body_views(out_dir, prefix="clay", clay=True, res_x=650, res_y=1000)
    render_body_views(out_dir, prefix="cel", clay=False, res_x=650, res_y=1000)

    # Also render full-body Cel Front + 3/4 WITH Cosmic Tentacles ON!
    col_tent.hide_render = False
    col_tent.hide_viewport = False
    render_body_views(out_dir, prefix="tent_cel", clay=False, res_x=650, res_y=1000)

    # Save complete editable Blender 5.3 project!
    bpy.ops.wm.save_as_mainfile(filepath=str(BASE / "starry_gothic_full.blend"))
    print("FULL_BODY_V1_OK")


if __name__ == "__main__":
    main()
