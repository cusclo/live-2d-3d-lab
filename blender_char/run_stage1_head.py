"""Run Stage 1 inside Blender 5.3: build Head+Eyes+Hair, save .blend, render Clay + Cel comparison sheets."""
import sys
from pathlib import Path

BASE = Path("/Users/niuxinxin/code/live2d/blender_char")
sys.path.insert(0, str(BASE))

import bpy
from materials_render import clear_scene, create_character_materials, render_head_views
from mesh_head_hair import build_stage1_head_and_hair


def main():
    clear_scene()
    mats = create_character_materials()
    build_stage1_head_and_hair(mats)

    out_dir = BASE / "renders" / "stage1_v1"
    # 1. Clay white-model multi-view renders (like @akakuma0219 Stage 1!)
    render_head_views(out_dir, prefix="clay", clay=True, res=560)
    # 2. Full Cel-Shaded + Freestyle anime ink renders!
    render_head_views(out_dir, prefix="cel", clay=False, res=560)

    bpy.ops.wm.save_as_mainfile(filepath=str(BASE / "starry_stage1_head.blend"))
    print("STAGE1_HEAD_COMPLETE")


if __name__ == "__main__":
    main()
