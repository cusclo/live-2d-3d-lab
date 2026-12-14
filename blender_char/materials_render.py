"""Hybrid Anime NPR/PBR LookDev materials, variable-weight Freestyle LineArt,
glTF material spec export, and 2D-vs-3D comparison renderer for Blender 5.3."""
import math
from pathlib import Path
import bpy
from mathutils import Vector, Euler

TEX_DIR = Path("/Users/niuxinxin/code/live2d/blender_char/textures")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def srgb_to_linear(c):
    def conv(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    if len(c) == 4:
        return (conv(c[0]), conv(c[1]), conv(c[2]), c[3])
    return (conv(c[0]), conv(c[1]), conv(c[2]), 1.0)


def _configure_alpha_settings(mat, alpha_mode="OPAQUE", alpha_cutoff=0.45):
    """Configure Blender 5.3 EEVEE transparency mode cleanly."""
    if alpha_mode == "CLIP":
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "CLIP"
            except Exception:
                pass
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = alpha_cutoff
    elif alpha_mode == "BLEND":
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
    else:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "OPAQUE"
            except Exception:
                pass


def make_anime_cel_mat(
    name,
    lit_srgb,
    shadow_srgb,
    rim_srgb=None,
    rim_strength=0.18,
    ramp_pos=0.42,
    ramp_soft=0.06,
    image_path=None,
    shadow_tint_srgb=(0.80, 0.74, 0.88),
    sss_band_srgb=None,
    sss_strength=0.0,
    spec_mode=None,
    spec_srgb=(1.0, 0.98, 1.0),
    spec_strength=0.0,
    spec_roughness=0.25,
    velvet_srgb=None,
    velvet_strength=0.0,
    hair_halo=False,
    cheek_blush=False,
    analytic_face=False,
    alpha_mode="OPAQUE",
    alpha_val=1.0,
    use_tex_alpha=False,
    alpha_cutoff=0.45,
    emission_strength=1.0,
):
    """Build hybrid Anime NPR + micro-material PBR EEVEE shader (ShaderToRGB -> Multi-Tone Ramp
    + optional Subsurface Terminator Band + Specular/Anisotropic/Velvet Lobe + Fresnel Rim -> Emission).
    Uses View Transform = Standard for luminous, true-to-2D anime color fidelity.
    """
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    _configure_alpha_settings(mat, alpha_mode=alpha_mode, alpha_cutoff=alpha_cutoff)

    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1150, 0)

    # --- 1. Lighting Sensor ---
    # For anime faces (analytic_face=True or cheek_blush=True), use smooth analytic dot(Normal, KeyLightDir)
    # -> silky Genshin/anime cel shading with ZERO EEVEE shadow-terminator horizontal stripes!
    if analytic_face or cheek_blush:
        geom_n = nt.nodes.new("ShaderNodeNewGeometry")
        geom_n.location = (-860, 260)
        dot_n = nt.nodes.new("ShaderNodeVectorMath")
        dot_n.operation = "DOT_PRODUCT"
        dot_n.location = (-640, 260)
        # Matches KeySun direction (from front-top-left: (-0.40, -0.74, 0.54))
        dot_n.inputs[1].default_value = (-0.36, -0.78, 0.51)
        nt.links.new(geom_n.outputs["Normal"], dot_n.inputs[0])

        map_n = nt.nodes.new("ShaderNodeMapRange")
        map_n.location = (-440, 260)
        map_n.clamp = True
        map_n.inputs["From Min"].default_value = -0.35
        map_n.inputs["From Max"].default_value = 0.85
        nt.links.new(dot_n.outputs["Value"], map_n.inputs["Value"])

        # Blend tiny subtle AO (12%) so eye sockets & under-chin retain soft porcelain depth
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.045
        ao.location = (-640, 60)

        ao_lift = nt.nodes.new("ShaderNodeMapRange")
        ao_lift.clamp = True
        ao_lift.inputs["From Min"].default_value = 0.0
        ao_lift.inputs["From Max"].default_value = 1.0
        ao_lift.inputs["To Min"].default_value = 0.86
        ao_lift.inputs["To Max"].default_value = 1.0
        ao_lift.location = (-440, 60)
        nt.links.new(ao.outputs["AO"], ao_lift.inputs["Value"])

        lit_mul = nt.nodes.new("ShaderNodeMath")
        lit_mul.operation = "MULTIPLY"
        lit_mul.location = (-260, 220)
        nt.links.new(map_n.outputs["Result"], lit_mul.inputs[0])
        nt.links.new(ao_lift.outputs["Result"], lit_mul.inputs[1])
        light_val_socket = lit_mul.outputs["Value"]
    else:
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.location = (-860, 240)
        diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        s2r.location = (-640, 240)
        nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])

        bw = nt.nodes.new("ShaderNodeRGBToBW")
        bw.location = (-440, 240)
        nt.links.new(s2r.outputs["Color"], bw.inputs["Color"])
        light_val_socket = bw.outputs["Val"]

    # Crisp 2-tone cel ramp (0 = shadow, 1 = lit)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-80, 260)
    ramp.color_ramp.interpolation = "LINEAR"
    ramp.color_ramp.elements[0].position = max(0.01, ramp_pos - ramp_soft)
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = min(0.99, ramp_pos + ramp_soft)
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(light_val_socket, ramp.inputs["Fac"])

    # --- 2. Albedo & Shadow Sockets (Image Texture or Solid Anime Palette) ---
    tex_alpha_socket = None
    if image_path is not None and Path(image_path).exists():
        tex_img = nt.nodes.new("ShaderNodeTexImage")
        tex_img.location = (-520, -180)
        img = bpy.data.images.load(str(image_path), check_existing=True)
        # Reload in case textures.py just updated image on disk!
        try:
            img.reload()
        except Exception:
            pass
        tex_img.image = img
        lit_socket = tex_img.outputs["Color"]
        if use_tex_alpha:
            tex_alpha_socket = tex_img.outputs["Alpha"]

        # Shadow color = texture multiplied by warm/cool hue-shifted anime shadow tint (never muddy grey!)
        sh_mul = nt.nodes.new("ShaderNodeMix")
        sh_mul.data_type = "RGBA"
        sh_mul.blend_type = "MULTIPLY"
        sh_mul.location = (-180, -240)
        sh_mul.inputs["Factor"].default_value = 1.0
        sh_mul.inputs["B"].default_value = srgb_to_linear(shadow_tint_srgb)
        nt.links.new(lit_socket, sh_mul.inputs["A"])
        shadow_socket = sh_mul.outputs["Result"]
    else:
        lit_col = nt.nodes.new("ShaderNodeRGB")
        lit_col.location = (-280, -100)
        lit_col.outputs["Color"].default_value = srgb_to_linear(lit_srgb)
        lit_socket = lit_col.outputs["Color"]

        sh_col = nt.nodes.new("ShaderNodeRGB")
        sh_col.location = (-280, -280)
        sh_col.outputs["Color"].default_value = srgb_to_linear(shadow_srgb)
        shadow_socket = sh_col.outputs["Color"]

    # Legacy fallback procedural cheek blush ONLY if cheek_blush=True AND no skin texture is provided
    if cheek_blush and image_path is None:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
        abs_x = nt.nodes.new("ShaderNodeMath")
        abs_x.operation = "ABSOLUTE"
        nt.links.new(sep.outputs["X"], abs_x.inputs[0])
        dx = nt.nodes.new("ShaderNodeMath")
        dx.operation = "SUBTRACT"
        dx.inputs[1].default_value = 0.048
        nt.links.new(abs_x.outputs["Value"], dx.inputs[0])
        dx_s = nt.nodes.new("ShaderNodeMath")
        dx_s.operation = "DIVIDE"
        dx_s.inputs[1].default_value = 0.024
        nt.links.new(dx.outputs["Value"], dx_s.inputs[0])
        dx2 = nt.nodes.new("ShaderNodeMath")
        dx2.operation = "MULTIPLY"
        nt.links.new(dx_s.outputs["Value"], dx2.inputs[0])
        nt.links.new(dx_s.outputs["Value"], dx2.inputs[1])
        dz = nt.nodes.new("ShaderNodeMath")
        dz.operation = "SUBTRACT"
        dz.inputs[1].default_value = 1.384
        nt.links.new(sep.outputs["Z"], dz.inputs[0])
        dz_s = nt.nodes.new("ShaderNodeMath")
        dz_s.operation = "DIVIDE"
        dz_s.inputs[1].default_value = 0.014
        nt.links.new(dz.outputs["Value"], dz_s.inputs[0])
        dz2 = nt.nodes.new("ShaderNodeMath")
        dz2.operation = "MULTIPLY"
        nt.links.new(dz_s.outputs["Value"], dz2.inputs[0])
        nt.links.new(dz_s.outputs["Value"], dz2.inputs[1])
        dist2 = nt.nodes.new("ShaderNodeMath")
        dist2.operation = "ADD"
        nt.links.new(dx2.outputs["Value"], dist2.inputs[0])
        nt.links.new(dz2.outputs["Value"], dist2.inputs[1])
        inv_b = nt.nodes.new("ShaderNodeMath")
        inv_b.operation = "SUBTRACT"
        inv_b.use_clamp = True
        inv_b.inputs[0].default_value = 1.0
        nt.links.new(dist2.outputs["Value"], inv_b.inputs[1])
        front_m = nt.nodes.new("ShaderNodeMath")
        front_m.operation = "LESS_THAN"
        front_m.inputs[1].default_value = -0.055
        nt.links.new(sep.outputs["Y"], front_m.inputs[0])
        blush_fac = nt.nodes.new("ShaderNodeMath")
        blush_fac.operation = "MULTIPLY"
        nt.links.new(inv_b.outputs["Value"], blush_fac.inputs[0])
        nt.links.new(front_m.outputs["Value"], blush_fac.inputs[1])
        blush_str = nt.nodes.new("ShaderNodeMath")
        blush_str.operation = "MULTIPLY"
        blush_str.inputs[1].default_value = 0.36
        nt.links.new(blush_fac.outputs["Value"], blush_str.inputs[0])
        blush_mix = nt.nodes.new("ShaderNodeMix")
        blush_mix.data_type = "RGBA"
        blush_mix.inputs["B"].default_value = srgb_to_linear((0.99, 0.70, 0.68))
        nt.links.new(blush_str.outputs["Value"], blush_mix.inputs["Factor"])
        nt.links.new(lit_socket, blush_mix.inputs["A"])
        lit_socket = blush_mix.outputs["Result"]

    # --- 3. Mix Shadow -> Lit via Cel Ramp ---
    cel_mix = nt.nodes.new("ShaderNodeMix")
    cel_mix.data_type = "RGBA"
    cel_mix.location = (200, 60)
    nt.links.new(ramp.outputs["Color"], cel_mix.inputs["Factor"])
    nt.links.new(shadow_socket, cel_mix.inputs["A"])
    nt.links.new(lit_socket, cel_mix.inputs["B"])
    curr_col = cel_mix.outputs["Result"]

    # --- 4. Subsurface Scattering Terminator Glow Band (warm peach-coral on skin, luminous lilac on hair!) ---
    if sss_band_srgb is not None and sss_strength > 0.0:
        # Bell curve right around the cel shadow terminator (ramp_pos)
        sss_ramp = nt.nodes.new("ShaderNodeValToRGB")
        sss_ramp.location = (-80, 40)
        sss_ramp.color_ramp.interpolation = "B_SPLINE"
        sss_ramp.color_ramp.elements[0].position = max(0.01, ramp_pos - 0.14)
        sss_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        e_peak = sss_ramp.color_ramp.elements.new(max(0.02, min(0.98, ramp_pos)))
        e_peak.color = (1.0, 1.0, 1.0, 1.0)
        sss_ramp.color_ramp.elements[2].position = min(0.99, ramp_pos + 0.14)
        sss_ramp.color_ramp.elements[2].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(light_val_socket, sss_ramp.inputs["Fac"])

        sss_w = nt.nodes.new("ShaderNodeMath")
        sss_w.operation = "MULTIPLY"
        sss_w.inputs[1].default_value = sss_strength
        nt.links.new(sss_ramp.outputs["Color"], sss_w.inputs[0])

        sss_mix = nt.nodes.new("ShaderNodeMix")
        sss_mix.data_type = "RGBA"
        sss_mix.inputs["B"].default_value = srgb_to_linear(sss_band_srgb)
        nt.links.new(sss_w.outputs["Value"], sss_mix.inputs["Factor"])
        nt.links.new(curr_col, sss_mix.inputs["A"])
        curr_col = sss_mix.outputs["Result"]

    # --- 5. Micro-Material Specular / Anisotropic-Like Hair / Metallic Gold / Glossy Leather / Satin Lobe ---
    if spec_mode is not None and spec_strength > 0.0:
        gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
        gloss.location = (-640, -480)
        gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        gloss.inputs["Roughness"].default_value = spec_roughness

        gs2r = nt.nodes.new("ShaderNodeShaderToRGB")
        gs2r.location = (-440, -480)
        nt.links.new(gloss.outputs["BSDF"], gs2r.inputs["Shader"])

        gbw = nt.nodes.new("ShaderNodeRGBToBW")
        gbw.location = (-260, -480)
        nt.links.new(gs2r.outputs["Color"], gbw.inputs["Color"])

        spec_ramp = nt.nodes.new("ShaderNodeValToRGB")
        spec_ramp.location = (-60, -480)
        if spec_mode == "gold":
            # Razor-crisp metallic glint + broad warm champagne reflection
            spec_ramp.color_ramp.elements[0].position = 0.28
            spec_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            e_m = spec_ramp.color_ramp.elements.new(0.46)
            e_m.color = (0.45, 0.45, 0.45, 1.0)
            spec_ramp.color_ramp.elements[2].position = 0.62
            spec_ramp.color_ramp.elements[2].color = (1.0, 1.0, 1.0, 1.0)
        elif spec_mode == "leather":
            # Supple semi-gloss calfskin anime leather highlight (never harsh vinyl!)
            spec_ramp.color_ramp.elements[0].position = 0.28
            spec_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            spec_ramp.color_ramp.elements[1].position = 0.50
            spec_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        elif spec_mode == "hair":
            # Crisp focused silky view-dependent hair highlight (preserves vivid pastel lavender crown!)
            spec_ramp.color_ramp.elements[0].position = 0.40
            spec_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            spec_ramp.color_ramp.elements[1].position = 0.58
            spec_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        else:
            # Soft silky satin highlight (bows, ribbons, galaxy skirt, lips)
            spec_ramp.color_ramp.elements[0].position = 0.30
            spec_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            spec_ramp.color_ramp.elements[1].position = 0.66
            spec_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(gbw.outputs["Val"], spec_ramp.inputs["Fac"])

        # Gate specular gently by lit mask so shadows stay clean
        spec_gate = nt.nodes.new("ShaderNodeMath")
        spec_gate.operation = "MULTIPLY"
        nt.links.new(spec_ramp.outputs["Color"], spec_gate.inputs[0])
        nt.links.new(ramp.outputs["Color"], spec_gate.inputs[1])

        spec_w = nt.nodes.new("ShaderNodeMath")
        spec_w.operation = "MULTIPLY"
        spec_w.inputs[1].default_value = spec_strength
        nt.links.new(spec_gate.outputs["Value"], spec_w.inputs[0])

        spec_mix = nt.nodes.new("ShaderNodeMix")
        spec_mix.data_type = "RGBA"
        spec_mix.inputs["B"].default_value = srgb_to_linear(spec_srgb)
        nt.links.new(spec_w.outputs["Value"], spec_mix.inputs["Factor"])
        nt.links.new(curr_col, spec_mix.inputs["A"])
        curr_col = spec_mix.outputs["Result"]

    # --- 5b. UV-Locked Dynamic Anime Hair Angel-Ring Sheen (tracks rigged head/hair pose 100%!) ---
    if hair_halo:
        tc_h = nt.nodes.new("ShaderNodeTexCoord")
        tc_h.location = (-860, -760)
        sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_uv.location = (-660, -760)
        nt.links.new(tc_h.outputs["UV"], sep_uv.inputs["Vector"])

        # Organic jagged anime zigzag wave along strand width U (v_center = 0.29 + 0.035*sin(18*u) + 0.018*cos(37*u))
        u_mul1 = nt.nodes.new("ShaderNodeMath")
        u_mul1.operation = "MULTIPLY"
        u_mul1.inputs[1].default_value = 18.85  # 3 cycles across strand
        nt.links.new(sep_uv.outputs["X"], u_mul1.inputs[0])

        sin_u1 = nt.nodes.new("ShaderNodeMath")
        sin_u1.operation = "SINE"
        nt.links.new(u_mul1.outputs["Value"], sin_u1.inputs[0])

        zig_a = nt.nodes.new("ShaderNodeMath")
        zig_a.operation = "MULTIPLY"
        zig_a.inputs[1].default_value = 0.036
        nt.links.new(sin_u1.outputs["Value"], zig_a.inputs[0])

        v_cent = nt.nodes.new("ShaderNodeMath")
        v_cent.operation = "ADD"
        v_cent.inputs[1].default_value = 0.29
        nt.links.new(zig_a.outputs["Value"], v_cent.inputs[0])

        dv_h = nt.nodes.new("ShaderNodeMath")
        dv_h.operation = "SUBTRACT"
        nt.links.new(sep_uv.outputs["Y"], dv_h.inputs[0])
        nt.links.new(v_cent.outputs["Value"], dv_h.inputs[1])

        abs_dv = nt.nodes.new("ShaderNodeMath")
        abs_dv.operation = "ABSOLUTE"
        nt.links.new(dv_h.outputs["Value"], abs_dv.inputs[0])

        uv_band = nt.nodes.new("ShaderNodeValToRGB")
        uv_band.color_ramp.elements[0].position = 0.011
        uv_band.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        uv_band.color_ramp.elements[1].position = 0.032
        uv_band.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(abs_dv.outputs["Value"], uv_band.inputs["Fac"])

        # Gate by view-facing normal + lit cel ramp so angel-ring shines ONLY on lit forward-facing curves!
        lw_h = nt.nodes.new("ShaderNodeLayerWeight")
        lw_h.inputs["Blend"].default_value = 0.45
        inv_face = nt.nodes.new("ShaderNodeMath")
        inv_face.operation = "SUBTRACT"
        inv_face.use_clamp = True
        inv_face.inputs[0].default_value = 1.0
        nt.links.new(lw_h.outputs["Facing"], inv_face.inputs[1])

        h_m1 = nt.nodes.new("ShaderNodeMath")
        h_m1.operation = "MULTIPLY"
        nt.links.new(uv_band.outputs["Color"], h_m1.inputs[0])
        nt.links.new(ramp.outputs["Color"], h_m1.inputs[1])

        h_m2 = nt.nodes.new("ShaderNodeMath")
        h_m2.operation = "MULTIPLY"
        nt.links.new(h_m1.outputs["Value"], h_m2.inputs[0])
        nt.links.new(inv_face.outputs["Value"], h_m2.inputs[1])

        h_w = nt.nodes.new("ShaderNodeMath")
        h_w.operation = "MULTIPLY"
        h_w.inputs[1].default_value = 0.38
        nt.links.new(h_m2.outputs["Value"], h_w.inputs[0])

        h_mix = nt.nodes.new("ShaderNodeMix")
        h_mix.data_type = "RGBA"
        h_mix.inputs["B"].default_value = srgb_to_linear((1.00, 0.975, 1.00))
        nt.links.new(h_w.outputs["Value"], h_mix.inputs["Factor"])
        nt.links.new(curr_col, h_mix.inputs["A"])
        curr_col = h_mix.outputs["Result"]

    # --- 6. Grazing-Angle Velvet Sheen (broad, soft velvet fuzz — ZERO tight latex highlight ball!) ---
    if velvet_srgb is not None and velvet_strength > 0.0:
        lw_v = nt.nodes.new("ShaderNodeLayerWeight")
        lw_v.inputs["Blend"].default_value = 0.32
        vel_r = nt.nodes.new("ShaderNodeValToRGB")
        vel_r.color_ramp.elements[0].position = 0.42
        vel_r.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        vel_r.color_ramp.elements[1].position = 0.92
        vel_r.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(lw_v.outputs["Facing"], vel_r.inputs["Fac"])

        vel_w = nt.nodes.new("ShaderNodeMath")
        vel_w.operation = "MULTIPLY"
        vel_w.inputs[1].default_value = velvet_strength
        nt.links.new(vel_r.outputs["Color"], vel_w.inputs[0])

        vel_mix = nt.nodes.new("ShaderNodeMix")
        vel_mix.data_type = "RGBA"
        vel_mix.inputs["B"].default_value = srgb_to_linear(velvet_srgb)
        nt.links.new(vel_w.outputs["Value"], vel_mix.inputs["Factor"])
        nt.links.new(curr_col, vel_mix.inputs["A"])
        curr_col = vel_mix.outputs["Result"]

    # --- 7. Crisp Anime Rim Light (Fresnel / LayerWeight facing edge) ---
    if rim_srgb is not None and rim_strength > 0.0:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.30
        rim_r = nt.nodes.new("ShaderNodeValToRGB")
        rim_r.color_ramp.elements[0].position = 0.66
        rim_r.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        rim_r.color_ramp.elements[1].position = 0.79
        rim_r.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(lw.outputs["Facing"], rim_r.inputs["Fac"])

        rim_mul = nt.nodes.new("ShaderNodeMath")
        rim_mul.operation = "MULTIPLY"
        nt.links.new(rim_r.outputs["Color"], rim_mul.inputs[0])
        nt.links.new(ramp.outputs["Color"], rim_mul.inputs[1])

        rim_w = nt.nodes.new("ShaderNodeMath")
        rim_w.operation = "MULTIPLY"
        rim_w.inputs[1].default_value = rim_strength
        nt.links.new(rim_mul.outputs["Value"], rim_w.inputs[0])

        rim_mix = nt.nodes.new("ShaderNodeMix")
        rim_mix.data_type = "RGBA"
        rim_mix.inputs["B"].default_value = srgb_to_linear(rim_srgb)
        nt.links.new(rim_w.outputs["Value"], rim_mix.inputs["Factor"])
        nt.links.new(curr_col, rim_mix.inputs["A"])
        curr_col = rim_mix.outputs["Result"]

    # --- 8. Final Emission Output + Optional Crisp Alpha Cutout / Sheer Blend ---
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.location = (740, 60)
    emit.inputs["Strength"].default_value = emission_strength
    nt.links.new(curr_col, emit.inputs["Color"])

    if tex_alpha_socket is not None:
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.location = (740, -120)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (960, 0)
        if alpha_mode == "CLIP":
            clip_m = nt.nodes.new("ShaderNodeMath")
            clip_m.operation = "GREATER_THAN"
            clip_m.inputs[1].default_value = alpha_cutoff
            clip_m.location = (740, 220)
            nt.links.new(tex_alpha_socket, clip_m.inputs[0])
            nt.links.new(clip_m.outputs["Value"], mix_sh.inputs["Fac"])
        else:
            nt.links.new(tex_alpha_socket, mix_sh.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    elif alpha_val < 0.99:
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.location = (740, -120)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (960, 0)
        mix_sh.inputs["Fac"].default_value = alpha_val
        nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    return mat


def make_eye_cornea_mat(name="Mat_Eye_Cornea"):
    """Crystal-clear glossy anime corneal highlight shell (never casts shadow over iris!)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    _configure_alpha_settings(mat, alpha_mode="BLEND")
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (120, 120)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.location = (120, -100)
    gloss.inputs["Color"].default_value = (1.0, 0.99, 0.98, 1.0)
    gloss.inputs["Roughness"].default_value = 0.06

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    lw.location = (-80, 200)

    f_scale = nt.nodes.new("ShaderNodeMath")
    f_scale.operation = "MULTIPLY"
    f_scale.inputs[1].default_value = 0.24
    nt.links.new(lw.outputs["Fresnel"], f_scale.inputs[0])

    mix_g = nt.nodes.new("ShaderNodeMixShader")
    mix_g.location = (360, 40)
    nt.links.new(f_scale.outputs["Value"], mix_g.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_g.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_g.inputs[2])

    # Shadow rays pass 100% transparent so cornea NEVER darkens the golden iris!
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (120, 280)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (520, 40)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_g.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_clay_mat(name="Clay_Studio"):
    """Crisp @akakuma0219-style light gray sculpture clay material with soft AO."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], bw.inputs["Color"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.14

    comb = nt.nodes.new("ShaderNodeMath")
    comb.operation = "MULTIPLY"
    nt.links.new(bw.outputs["Val"], comb.inputs[0])
    nt.links.new(ao.outputs["AO"], comb.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.06
    ramp.color_ramp.elements[0].color = srgb_to_linear((0.48, 0.49, 0.53))
    e_mid = ramp.color_ramp.elements.new(0.45)
    e_mid.color = srgb_to_linear((0.72, 0.73, 0.76))
    ramp.color_ramp.elements[2].position = 0.88
    ramp.color_ramp.elements[2].color = srgb_to_linear((0.89, 0.90, 0.92))
    nt.links.new(comb.outputs["Value"], ramp.inputs["Fac"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def create_character_materials():
    """Create the complete Starry Gothic Lavender hybrid NPR/PBR anime material library.
    Preserves ALL 23 legacy keys + adds 10 coordinated optional high-craft keys.
    """
    mats = {}

    # --- SKIN (warm peach subsurface-shifted shadow #EBB5A8 + coral-peach SSS band #F59B8C, ZERO dead grey!) ---
    mats["skin_face"] = make_anime_cel_mat(
        "Mat_Skin_Face",
        lit_srgb=(0.996, 0.945, 0.916),
        shadow_srgb=(0.922, 0.710, 0.659),
        rim_srgb=(1.00, 0.97, 0.95),
        rim_strength=0.14,
        ramp_pos=0.22,
        ramp_soft=0.065,
        image_path=TEX_DIR / "skin_shade_tex.png",
        shadow_tint_srgb=(0.928, 0.768, 0.738),
        sss_band_srgb=(0.965, 0.640, 0.585),
        sss_strength=0.26,
        analytic_face=True,
    )
    mats["skin_body"] = make_anime_cel_mat(
        "Mat_Skin_Body",
        lit_srgb=(0.994, 0.935, 0.900),
        shadow_srgb=(0.918, 0.708, 0.662),
        rim_srgb=(1.00, 0.96, 0.93),
        rim_strength=0.16,
        ramp_pos=0.30,
        ramp_soft=0.055,
        sss_band_srgb=(0.961, 0.608, 0.549),
        sss_strength=0.28,
    )
    mats["skin_ear"] = make_anime_cel_mat(
        "Mat_Skin_Ear",
        lit_srgb=(0.995, 0.896, 0.862),
        shadow_srgb=(0.915, 0.695, 0.658),
        rim_srgb=(1.00, 0.92, 0.90),
        rim_strength=0.22,
        ramp_pos=0.28,
        ramp_soft=0.07,
        sss_band_srgb=(0.968, 0.618, 0.575),
        sss_strength=0.36,
    )

    # --- HAIR (airy dreamy pastel lilac + silky fiber streaks + crisp angel-ring; hair_inner carries deep periwinkle!) ---
    mats["hair_main"] = make_anime_cel_mat(
        "Mat_Hair_Lavender",
        lit_srgb=(0.865, 0.825, 0.968),
        shadow_srgb=(0.665, 0.608, 0.860),
        rim_srgb=(0.985, 0.960, 1.00),
        rim_strength=0.28,
        ramp_pos=0.31,
        ramp_soft=0.055,
        image_path=TEX_DIR / "hair_strand_tex.png",
        shadow_tint_srgb=(0.765, 0.715, 0.915),
        sss_band_srgb=(0.900, 0.810, 0.975),
        sss_strength=0.14,
        spec_mode="hair",
        spec_srgb=(1.00, 0.980, 1.00),
        spec_strength=0.16,
        spec_roughness=0.24,
        hair_halo=True,
    )
    mats["hair_inner"] = make_anime_cel_mat(
        "Mat_Hair_Inner",
        lit_srgb=(0.695, 0.630, 0.865),
        shadow_srgb=(0.480, 0.415, 0.710),
        rim_srgb=(0.84, 0.78, 0.96),
        rim_strength=0.08,
        ramp_pos=0.38,
        ramp_soft=0.06,
        image_path=TEX_DIR / "hair_strand_tex.png",
        shadow_tint_srgb=(0.560, 0.495, 0.775),
    )

    # --- EYES, CORNEA & FACIAL FEATURES ---
    mats["eye_iris"] = make_anime_cel_mat(
        "Mat_Eye_Amber",
        lit_srgb=(1.0, 1.0, 1.0),
        shadow_srgb=(0.94, 0.90, 0.96),
        rim_srgb=None,
        ramp_pos=0.10,
        ramp_soft=0.05,
        image_path=TEX_DIR / "eye_amber.png",
        shadow_tint_srgb=(0.95, 0.92, 0.97),
        analytic_face=True,
    )
    mats["eye_cornea"] = make_eye_cornea_mat("Mat_Eye_Cornea")
    mats["eyelash"] = make_anime_cel_mat(
        "Mat_Eyelash",
        lit_srgb=(0.24, 0.135, 0.145),
        shadow_srgb=(0.17, 0.095, 0.110),
        rim_srgb=None,
        ramp_pos=0.50,
    )
    mats["eyebrow"] = make_anime_cel_mat(
        "Mat_Eyebrow",
        lit_srgb=(0.48, 0.37, 0.56),
        shadow_srgb=(0.38, 0.28, 0.46),
        rim_srgb=None,
        ramp_pos=0.50,
    )
    mats["mouth_line"] = make_anime_cel_mat(
        "Mat_Mouth_Line",
        lit_srgb=(0.58, 0.33, 0.34),
        shadow_srgb=(0.46, 0.25, 0.27),
        rim_srgb=None,
        ramp_pos=0.50,
    )
    mats["mouth_interior"] = make_anime_cel_mat(
        "Mat_Mouth_Interior",
        lit_srgb=(0.86, 0.47, 0.49),
        shadow_srgb=(0.64, 0.29, 0.34),
        rim_srgb=None,
        ramp_pos=0.45,
    )
    mats["lip_gloss"] = make_anime_cel_mat(
        "Mat_Lip_Gloss",
        lit_srgb=(0.965, 0.675, 0.680),
        shadow_srgb=(0.855, 0.535, 0.555),
        rim_srgb=(1.00, 0.90, 0.90),
        rim_strength=0.16,
        ramp_pos=0.30,
        spec_mode="satin",
        spec_srgb=(1.00, 0.96, 0.96),
        spec_strength=0.38,
        spec_roughness=0.18,
    )

    # --- RIBBONS & SATIN BOWS (striped satin texture + silky satin specular sheen!) ---
    mats["ribbon_navy"] = make_anime_cel_mat(
        "Mat_Ribbon_Navy",
        lit_srgb=(0.315, 0.280, 0.480),
        shadow_srgb=(0.195, 0.170, 0.335),
        rim_srgb=(0.74, 0.68, 0.94),
        rim_strength=0.28,
        ramp_pos=0.33,
        image_path=TEX_DIR / "ribbon_navy_stripe.png",
        shadow_tint_srgb=(0.66, 0.62, 0.84),
        spec_mode="satin",
        spec_srgb=(0.86, 0.82, 0.99),
        spec_strength=0.26,
        spec_roughness=0.32,
    )
    mats["bow_lavender"] = make_anime_cel_mat(
        "Mat_Bow_Lavender",
        lit_srgb=(0.620, 0.535, 0.840),
        shadow_srgb=(0.425, 0.350, 0.655),
        rim_srgb=(0.94, 0.88, 1.00),
        rim_strength=0.30,
        ramp_pos=0.32,
        image_path=TEX_DIR / "ribbon_stripe.png",
        shadow_tint_srgb=(0.70, 0.64, 0.86),
        spec_mode="satin",
        spec_srgb=(0.98, 0.95, 1.00),
        spec_strength=0.30,
        spec_roughness=0.30,
    )
    mats["ribbon_stripe"] = make_anime_cel_mat(
        "Mat_Ribbon_Stripe",
        lit_srgb=(0.620, 0.535, 0.840),
        shadow_srgb=(0.425, 0.350, 0.655),
        rim_srgb=(0.96, 0.90, 1.00),
        rim_strength=0.32,
        ramp_pos=0.32,
        image_path=TEX_DIR / "ribbon_stripe.png",
        shadow_tint_srgb=(0.70, 0.64, 0.86),
        spec_mode="satin",
        spec_srgb=(1.00, 0.96, 0.92),
        spec_strength=0.32,
        spec_roughness=0.28,
    )

    # --- METALLIC GOLD ORNAMENTS (crisp jewelry specular glint + rich bronze shadow!) ---
    mats["gold_accent"] = make_anime_cel_mat(
        "Mat_Gold_Star",
        lit_srgb=(0.985, 0.855, 0.465),
        shadow_srgb=(0.695, 0.490, 0.195),
        rim_srgb=(1.00, 0.98, 0.84),
        rim_strength=0.42,
        ramp_pos=0.30,
        ramp_soft=0.04,
        sss_band_srgb=(0.94, 0.69, 0.25),
        sss_strength=0.22,
        spec_mode="gold",
        spec_srgb=(1.00, 0.99, 0.88),
        spec_strength=0.72,
        spec_roughness=0.14,
    )

    # --- VELVET GOTHIC CORSET BODICE & PUFF SLEEVES (broad soft velvet Fresnel sheen, ZERO tight specular balls!) ---
    mats["indigo_bodice"] = make_anime_cel_mat(
        "Mat_Indigo_Bodice",
        lit_srgb=(0.30, 0.27, 0.48),
        shadow_srgb=(0.18, 0.16, 0.34),
        rim_srgb=(0.64, 0.58, 0.90),
        rim_strength=0.16,
        ramp_pos=0.33,
        image_path=TEX_DIR / "corset_bodice.png",
        shadow_tint_srgb=(0.66, 0.62, 0.84),
        velvet_srgb=(0.50, 0.44, 0.80),
        velvet_strength=0.22,
    )
    mats["indigo_solid"] = make_anime_cel_mat(
        "Mat_Indigo_Solid",
        lit_srgb=(0.305, 0.272, 0.500),
        shadow_srgb=(0.185, 0.162, 0.350),
        rim_srgb=(0.64, 0.58, 0.90),
        rim_strength=0.16,
        ramp_pos=0.33,
        velvet_srgb=(0.50, 0.44, 0.80),
        velvet_strength=0.24,
    )
    mats["corset_boning"] = make_anime_cel_mat(
        "Mat_Corset_Boning",
        lit_srgb=(0.385, 0.345, 0.610),
        shadow_srgb=(0.225, 0.195, 0.415),
        rim_srgb=(0.78, 0.72, 0.96),
        rim_strength=0.26,
        ramp_pos=0.32,
        spec_mode="satin",
        spec_srgb=(0.90, 0.86, 1.00),
        spec_strength=0.24,
        spec_roughness=0.30,
    )

    # --- PLEATED PLACKET, AIRY CHIFFON, PETTICOAT & CRISP EYELET LACE ---
    mats["placket_lavender"] = make_anime_cel_mat(
        "Mat_Placket_Lavender",
        lit_srgb=(0.810, 0.760, 0.940),
        shadow_srgb=(0.595, 0.535, 0.795),
        rim_srgb=(0.96, 0.93, 1.00),
        rim_strength=0.22,
        ramp_pos=0.33,
        spec_mode="satin",
        spec_srgb=(0.98, 0.96, 1.00),
        spec_strength=0.18,
        spec_roughness=0.36,
    )
    mats["chiffon_mid"] = make_anime_cel_mat(
        "Mat_Chiffon_Lavender",
        lit_srgb=(0.805, 0.758, 0.955),
        shadow_srgb=(0.605, 0.548, 0.825),
        rim_srgb=(0.98, 0.96, 1.00),
        rim_strength=0.40,
        ramp_pos=0.32,
        velvet_srgb=(0.94, 0.90, 1.00),
        velvet_strength=0.26,
        alpha_mode="BLEND",
        alpha_val=0.88,
    )
    mats["petticoat_pale"] = make_anime_cel_mat(
        "Mat_Petticoat_Pale",
        lit_srgb=(0.938, 0.905, 0.990),
        shadow_srgb=(0.760, 0.708, 0.905),
        rim_srgb=(1.00, 0.99, 1.00),
        rim_strength=0.18,
        ramp_pos=0.34,
    )
    mats["lace_trim"] = make_anime_cel_mat(
        "Mat_Lace_Trim",
        lit_srgb=(0.93, 0.89, 0.99),
        shadow_srgb=(0.74, 0.68, 0.88),
        rim_srgb=(1.00, 0.98, 1.00),
        rim_strength=0.20,
        ramp_pos=0.34,
        image_path=TEX_DIR / "lace_trim.png",
        shadow_tint_srgb=(0.78, 0.73, 0.91),
        alpha_mode="CLIP",
        use_tex_alpha=True,
        alpha_cutoff=0.45,
    )
    mats["lace_dark_trim"] = make_anime_cel_mat(
        "Mat_Lace_Dark_Trim",
        lit_srgb=(0.38, 0.33, 0.54),
        shadow_srgb=(0.24, 0.20, 0.38),
        rim_srgb=(0.76, 0.70, 0.94),
        rim_strength=0.24,
        ramp_pos=0.34,
        image_path=TEX_DIR / "lace_dark_trim.png",
        shadow_tint_srgb=(0.72, 0.67, 0.86),
        alpha_mode="CLIP",
        use_tex_alpha=True,
        alpha_cutoff=0.45,
    )
    mats["lace_dark"] = make_anime_cel_mat(
        "Mat_Lace_Dark",
        lit_srgb=(0.38, 0.33, 0.54),
        shadow_srgb=(0.24, 0.20, 0.38),
        rim_srgb=(0.76, 0.70, 0.94),
        rim_strength=0.22,
        ramp_pos=0.34,
        image_path=TEX_DIR / "lace_dark_trim.png",
        shadow_tint_srgb=(0.72, 0.67, 0.86),
        alpha_mode="CLIP",
        use_tex_alpha=True,
        alpha_cutoff=0.45,
    )

    # --- 2K GALAXY STARRY SKIRT (deep velvety starry satin-brocade, ZERO grazing glare streaks!) & SHEER TIGHTS ---
    mats["skirt_galaxy"] = make_anime_cel_mat(
        "Mat_Skirt_Galaxy",
        lit_srgb=(0.32, 0.28, 0.54),
        shadow_srgb=(0.20, 0.17, 0.38),
        rim_srgb=(0.56, 0.48, 0.84),
        rim_strength=0.07,
        ramp_pos=0.31,
        image_path=TEX_DIR / "skirt_galaxy.png",
        shadow_tint_srgb=(0.68, 0.63, 0.86),
        velvet_srgb=(0.42, 0.34, 0.72),
        velvet_strength=0.10,
    )
    mats["tights"] = make_anime_cel_mat(
        "Mat_Tights_Diamond",
        lit_srgb=(0.68, 0.58, 0.65),
        shadow_srgb=(0.48, 0.40, 0.49),
        rim_srgb=(0.90, 0.80, 0.88),
        rim_strength=0.20,
        ramp_pos=0.33,
        image_path=TEX_DIR / "tights_diamond.png",
        shadow_tint_srgb=(0.74, 0.67, 0.79),
        sss_band_srgb=(0.82, 0.66, 0.72),
        sss_strength=0.16,
    )

    # --- GLOSSY GOTHIC LEATHER BOOTS & REFINED DARK-WALNUT STACKED HEEL ---
    mats["boot_leather"] = make_anime_cel_mat(
        "Mat_Boot_Navy",
        lit_srgb=(0.330, 0.305, 0.515),
        shadow_srgb=(0.185, 0.168, 0.335),
        rim_srgb=(0.76, 0.72, 0.96),
        rim_strength=0.30,
        ramp_pos=0.32,
        spec_mode="leather",
        spec_srgb=(0.78, 0.75, 0.96),
        spec_strength=0.30,
        spec_roughness=0.24,
    )
    mats["boot_heel"] = make_anime_cel_mat(
        "Mat_Boot_Heel",
        lit_srgb=(0.435, 0.332, 0.268),
        shadow_srgb=(0.265, 0.195, 0.158),
        rim_srgb=(0.64, 0.54, 0.46),
        rim_strength=0.14,
        ramp_pos=0.34,
        spec_mode="satin",
        spec_srgb=(0.76, 0.68, 0.60),
        spec_strength=0.08,
        spec_roughness=0.46,
    )
    mats["boot_sole_dark"] = make_anime_cel_mat(
        "Mat_Boot_Sole_Dark",
        lit_srgb=(0.225, 0.195, 0.305),
        shadow_srgb=(0.125, 0.105, 0.195),
        rim_srgb=(0.54, 0.48, 0.68),
        rim_strength=0.14,
        ramp_pos=0.35,
    )

    # --- COSMIC NEBULA TENTACLES ---
    mats["tentacle_body"] = make_anime_cel_mat(
        "Mat_Tentacle_Cosmic",
        lit_srgb=(0.735, 0.605, 0.945),
        shadow_srgb=(0.465, 0.345, 0.745),
        rim_srgb=(0.98, 0.92, 1.00),
        rim_strength=0.42,
        ramp_pos=0.32,
        image_path=TEX_DIR / "tentacle_cosmic.png",
        shadow_tint_srgb=(0.68, 0.58, 0.88),
        spec_mode="leather",
        spec_srgb=(0.94, 0.88, 1.00),
        spec_strength=0.18,
        spec_roughness=0.32,
    )
    mats["tentacle_sucker"] = make_anime_cel_mat(
        "Mat_Tentacle_Sucker",
        lit_srgb=(0.930, 0.835, 0.995),
        shadow_srgb=(0.715, 0.595, 0.905),
        rim_srgb=(1.00, 0.96, 1.00),
        rim_strength=0.28,
        ramp_pos=0.34,
        spec_mode="satin",
        spec_srgb=(1.00, 0.96, 1.00),
        spec_strength=0.24,
        spec_roughness=0.28,
    )
    mats["tentacle_glow"] = make_anime_cel_mat(
        "Mat_Tentacle_Glow",
        lit_srgb=(1.00, 0.93, 0.68),
        shadow_srgb=(0.94, 0.80, 0.48),
        rim_srgb=(1.00, 0.99, 0.92),
        rim_strength=0.45,
        ramp_pos=0.18,
        emission_strength=1.18,
    )

    return mats


def get_gltf_material_spec():
    """Authoritative PBR/NPR material export specification for rig_and_export.py & starry_3d_studio.html.
    Maps Blender material name -> dict with base_srgb, tex_path, roughness, metallic, alpha_mode,
    alpha_cutoff, alpha_val, and shader_type.
    """
    return {
        "Mat_Skin_Face":        {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "skin_shade_tex.png",     "roughness": 0.78, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "skin_face"},
        "Mat_Skin_Body":        {"base_srgb": (0.994, 0.935, 0.900), "tex_path": None,                               "roughness": 0.78, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "skin"},
        "Mat_Skin_Ear":         {"base_srgb": (0.995, 0.896, 0.862), "tex_path": None,                               "roughness": 0.78, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "skin"},
        "Mat_Hair_Lavender":    {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "hair_strand_tex.png",    "roughness": 0.46, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "hair"},
        "Mat_Hair_Inner":       {"base_srgb": (0.780, 0.730, 0.900), "tex_path": TEX_DIR / "hair_strand_tex.png",    "roughness": 0.64, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "hair_inner"},
        "Mat_Eye_Amber":        {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "eye_amber.png",          "roughness": 0.08, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "eye"},
        "Mat_Eye_Cornea":       {"base_srgb": (1.000, 1.000, 1.000), "tex_path": None,                               "roughness": 0.05, "metallic": 0.00, "alpha_mode": "BLEND",  "alpha_val": 0.16, "shader_type": "cornea"},
        "Mat_Eyelash":          {"base_srgb": (0.240, 0.135, 0.145), "tex_path": None,                               "roughness": 0.85, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "flat"},
        "Mat_Eyebrow":          {"base_srgb": (0.480, 0.370, 0.560), "tex_path": None,                               "roughness": 0.85, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "flat"},
        "Mat_Mouth_Line":       {"base_srgb": (0.580, 0.330, 0.340), "tex_path": None,                               "roughness": 0.80, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "flat"},
        "Mat_Mouth_Interior":   {"base_srgb": (0.860, 0.470, 0.490), "tex_path": None,                               "roughness": 0.75, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "flat"},
        "Mat_Lip_Gloss":        {"base_srgb": (0.965, 0.675, 0.680), "tex_path": None,                               "roughness": 0.22, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Ribbon_Navy":      {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "ribbon_navy_stripe.png", "roughness": 0.34, "metallic": 0.04, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Bow_Lavender":     {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "ribbon_stripe.png",      "roughness": 0.34, "metallic": 0.06, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Ribbon_Stripe":    {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "ribbon_stripe.png",      "roughness": 0.34, "metallic": 0.06, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Gold_Star":        {"base_srgb": (0.985, 0.855, 0.465), "tex_path": None,                               "roughness": 0.24, "metallic": 0.88, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "gold"},
        "Mat_Indigo_Bodice":    {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "corset_bodice.png",      "roughness": 0.78, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "velvet"},
        "Mat_Indigo_Solid":     {"base_srgb": (0.305, 0.272, 0.500), "tex_path": None,                               "roughness": 0.80, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "velvet"},
        "Mat_Corset_Boning":    {"base_srgb": (0.385, 0.345, 0.610), "tex_path": None,                               "roughness": 0.38, "metallic": 0.04, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Placket_Lavender": {"base_srgb": (0.810, 0.760, 0.940), "tex_path": None,                               "roughness": 0.58, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Chiffon_Lavender": {"base_srgb": (0.805, 0.758, 0.955), "tex_path": None,                               "roughness": 0.55, "metallic": 0.00, "alpha_mode": "BLEND",  "alpha_val": 0.88, "shader_type": "chiffon"},
        "Mat_Petticoat_Pale":   {"base_srgb": (0.938, 0.905, 0.990), "tex_path": None,                               "roughness": 0.72, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Lace_Trim":        {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "lace_trim.png",          "roughness": 0.55, "metallic": 0.00, "alpha_mode": "CLIP",   "alpha_cutoff": 0.45, "alpha_val": 1.00, "shader_type": "lace"},
        "Mat_Lace_Dark_Trim":   {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "lace_dark_trim.png",     "roughness": 0.55, "metallic": 0.04, "alpha_mode": "CLIP",   "alpha_cutoff": 0.45, "alpha_val": 1.00, "shader_type": "lace"},
        "Mat_Lace_Dark":        {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "lace_dark_trim.png",     "roughness": 0.55, "metallic": 0.04, "alpha_mode": "CLIP",   "alpha_cutoff": 0.45, "alpha_val": 1.00, "shader_type": "lace"},
        "Mat_Skirt_Galaxy":     {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "skirt_galaxy.png",       "roughness": 0.72, "metallic": 0.02, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "velvet"},
        "Mat_Tights_Diamond":   {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "tights_diamond.png",     "roughness": 0.62, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "tights"},
        "Mat_Boot_Navy":        {"base_srgb": (0.330, 0.305, 0.515), "tex_path": None,                               "roughness": 0.26, "metallic": 0.05, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "leather"},
        "Mat_Boot_Heel":        {"base_srgb": (0.435, 0.332, 0.268), "tex_path": None,                               "roughness": 0.58, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Boot_Sole_Dark":   {"base_srgb": (0.225, 0.195, 0.305), "tex_path": None,                               "roughness": 0.75, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "flat"},
        "Mat_Tentacle_Cosmic":  {"base_srgb": (1.000, 1.000, 1.000), "tex_path": TEX_DIR / "tentacle_cosmic.png",    "roughness": 0.28, "metallic": 0.06, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "tentacle"},
        "Mat_Tentacle_Sucker":  {"base_srgb": (0.930, 0.835, 0.995), "tex_path": None,                               "roughness": 0.36, "metallic": 0.00, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "satin"},
        "Mat_Tentacle_Glow":    {"base_srgb": (1.000, 0.930, 0.680), "tex_path": None,                               "roughness": 0.20, "metallic": 0.20, "alpha_mode": "OPAQUE", "alpha_val": 1.00, "shader_type": "glow"},
    }


def _build_freestyle_filter_collections():
    """Populate unlinked Freestyle filter collections cleanly by mesh role so face/hair/outfit get
    tailored variable-weight anime ink without modifying the scene Outliner hierarchy!
    """
    names = ("_FS_FaceOutline", "_FS_HairOutline", "_FS_OutfitOutline")
    cols = {}
    for cname in names:
        c = bpy.data.collections.get(cname)
        if c is None:
            c = bpy.data.collections.new(cname)
        else:
            for o in list(c.objects):
                c.objects.unlink(o)
        c.use_fake_user = True
        cols[cname] = c

    # Meshes that should NEVER receive harsh black Freestyle strokes (transparent cornea, lashes/eyes/mouth/nose accents, floor/proxies)
    skip_prefixes = (
        "Eye_", "Eyelash_", "Eyelid_", "Eyebrow_", "Mouth_", "Nose_",
        "StudioFloor", "FaceNormalProxy",
    )
    face_prefixes = ("Head_Mesh", "Neck_Mesh", "Ear_")
    hair_prefixes = ("Hair_", "Bang_", "Side_", "TwinTail_", "HairBow_", "HairRibbon_", "Hairpin_")

    mesh_count = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        mesh_count += 1
        n = obj.name
        if any(n.startswith(p) for p in skip_prefixes):
            continue
        if any(n.startswith(p) for p in face_prefixes):
            cols["_FS_FaceOutline"].objects.link(obj)
        elif any(n.startswith(p) for p in hair_prefixes):
            cols["_FS_HairOutline"].objects.link(obj)
        else:
            cols["_FS_OutfitOutline"].objects.link(obj)

    return cols, mesh_count


def _add_calligraphy_taper(style, min_ratio=0.35, max_ratio=1.08):
    """Add delicate anime calligraphy along-stroke taper (fine tapered ends, crisp mid-stroke!)."""
    try:
        mod = style.thickness_modifiers.new("AnimeTaper", "ALONG_STROKE")
        mod.mapping = "CURVE"
        mod.blend = "MULTIPLY"
        mod.value_min = min_ratio
        mod.value_max = max_ratio
        c = mod.curve.curves[0]
        # Default curve has 2 points (0,0) and (1,1); reshape into smooth arch 0.38 -> 1.0 -> 0.38!
        c.points[0].location = (0.0, 0.35)
        c.points[1].location = (1.0, 0.35)
        c.points.new(0.22, 0.96)
        c.points.new(0.50, 1.00)
        c.points.new(0.78, 0.96)
        mod.curve.update()
    except Exception:
        pass


def setup_studio_lighting_and_render(
    res_x=900,
    res_y=900,
    freestyle_thickness=1.15,
    ink_color=(0.22, 0.15, 0.26),
    bg_color=(1.0, 1.0, 1.0),
):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    # Pure true-color anime view transform!
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Studio world: PURE WHITE to Camera Rays, soft cool-lavender low ambient to Diffuse/Glossy rays!
    world = bpy.data.worlds.get("AnimeStudioWorld") or bpy.data.worlds.new("AnimeStudioWorld")
    scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    lp = wnt.nodes.new("ShaderNodeLightPath")
    bg_cam = wnt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = srgb_to_linear(bg_color)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_lit = wnt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Color"].default_value = srgb_to_linear((0.30, 0.27, 0.40))
    bg_lit.inputs["Strength"].default_value = 0.24
    mix_w = wnt.nodes.new("ShaderNodeMixShader")
    wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    wnt.links.new(bg_lit.outputs["Background"], mix_w.inputs[1])
    wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    wnt.links.new(mix_w.outputs["Shader"], wout.inputs["Surface"])

    # Remove old lights
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    # 1. Key Sun light shining cleanly FROM front-top-left (-X, -Y, +Z) TOWARD character (+X, +Y, -Z)
    sun_data = bpy.data.lights.new("KeySun", type="SUN")
    sun_data.energy = 1.60
    sun_data.color = (1.00, 0.985, 0.97)
    sun_data.angle = math.radians(3.5)
    sun_data.use_shadow = True
    sun_obj = bpy.data.objects.new("KeySun", sun_data)
    scene.collection.objects.link(sun_obj)
    key_beam = Vector((0.38, 0.74, -0.55)).normalized()
    sun_obj.rotation_euler = key_beam.to_track_quat("-Z", "Y").to_euler()

    # 2. Back-Top Rim/Fill Sun (illuminates Back & Profile views with luminous 2-tone anime balance!)
    fill_data = bpy.data.lights.new("FillSun", type="SUN")
    fill_data.energy = 0.95
    fill_data.color = (0.93, 0.91, 1.00)
    fill_data.angle = math.radians(6.0)
    fill_data.use_shadow = False
    fill_obj = bpy.data.objects.new("FillSun", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_beam = Vector((-0.38, -0.78, -0.49)).normalized()
    fill_obj.rotation_euler = fill_beam.to_track_quat("-Z", "Y").to_euler()

    # 3. Overhead Front-Top Specular Halo Kicker (drives silky hair angel-ring & metallic gold / boot glints!)
    spec_data = bpy.data.lights.new("HairSpecSun", type="SUN")
    spec_data.energy = 0.55
    spec_data.color = (1.00, 0.97, 1.00)
    spec_data.angle = math.radians(8.0)
    spec_data.use_shadow = False
    spec_obj = bpy.data.objects.new("HairSpecSun", spec_data)
    scene.collection.objects.link(spec_obj)
    spec_beam = Vector((0.12, 0.42, -0.90)).normalized()
    spec_obj.rotation_euler = spec_beam.to_track_quat("-Z", "Y").to_euler()

    # --- Variable-Weight Delicate Anime Freestyle LineArt ---
    scene.render.use_freestyle = True
    scene.render.line_thickness_mode = "ABSOLUTE"
    scene.render.line_thickness = freestyle_thickness

    vl = scene.view_layers[0]
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    fs.crease_angle = math.radians(144.0)
    fs.use_culling = True
    fs.use_smoothness = True

    while len(fs.linesets) > 0:
        fs.linesets[0].collection = None
        fs.linesets.remove(fs.linesets[0])

    fs_cols, mesh_count = _build_freestyle_filter_collections()

    if mesh_count > 0:
        # LineSet 1: Ultra-delicate warm plum-brown contour ONLY for Face/Neck/Ears (zero cheek/nose creases!)
        if len(fs_cols["_FS_FaceOutline"].objects) > 0:
            ls_f = fs.linesets.new("Face_Delicate_Ink")
            ls_f.select_by_collection = True
            ls_f.collection = fs_cols["_FS_FaceOutline"]
            ls_f.collection_negation = "INCLUSIVE"
            ls_f.select_silhouette = True
            ls_f.select_contour = True
            ls_f.select_external_contour = True
            ls_f.select_border = False
            ls_f.select_crease = False
            ls_f.select_material_boundary = False
            ls_f.select_edge_mark = False
            ls_f.edge_type_combination = "OR"

            st_f = ls_f.linestyle
            # Crisp warm cocoa-plum ink on facial skin contour (15%+ clearer separation against white backdrops!)
            st_f.color = (
                min(1.0, ink_color[0] * 1.24 + 0.02),
                min(1.0, ink_color[1] * 0.96 + 0.015),
                min(1.0, ink_color[2] * 0.78 + 0.015),
            )
            st_f.alpha = 0.94
            st_f.thickness = max(0.68, freestyle_thickness * 0.72)
            st_f.caps = "ROUND"
            st_f.chaining = "PLAIN"
            st_f.use_same_object = True
            _add_calligraphy_taper(st_f, min_ratio=0.58, max_ratio=1.04)

        # LineSet 2: Silky medium-fine lavender-plum tapered ink for Hair Strands & Hair Bows
        if len(fs_cols["_FS_HairOutline"].objects) > 0:
            ls_h = fs.linesets.new("Hair_Silky_Ink")
            ls_h.select_by_collection = True
            ls_h.collection = fs_cols["_FS_HairOutline"]
            ls_h.collection_negation = "INCLUSIVE"
            ls_h.select_silhouette = True
            ls_h.select_contour = True
            ls_h.select_external_contour = True
            ls_h.select_border = True
            ls_h.select_crease = True
            ls_h.select_material_boundary = False
            ls_h.select_edge_mark = True
            ls_h.edge_type_combination = "OR"

            st_h = ls_h.linestyle
            st_h.color = (
                min(1.0, ink_color[0] * 1.25 + 0.04),
                min(1.0, ink_color[1] * 1.22 + 0.04),
                min(1.0, ink_color[2] * 1.38 + 0.05),
            )
            st_h.alpha = 0.88
            st_h.thickness = max(0.70, freestyle_thickness * 0.85)
            st_h.caps = "ROUND"
            st_h.chaining = "PLAIN"
            st_h.use_same_object = False
            _add_calligraphy_taper(st_h, min_ratio=0.36, max_ratio=1.06)

        # LineSet 3: Crisp firmer gothic plum-indigo contour for Body, Dress, Skirt, Boots & Tentacles
        if len(fs_cols["_FS_OutfitOutline"].objects) > 0:
            ls_o = fs.linesets.new("Outfit_Silhouette_Ink")
            ls_o.select_by_collection = True
            ls_o.collection = fs_cols["_FS_OutfitOutline"]
            ls_o.collection_negation = "INCLUSIVE"
            ls_o.select_silhouette = True
            ls_o.select_contour = True
            ls_o.select_external_contour = True
            ls_o.select_border = True
            ls_o.select_crease = True
            ls_o.select_material_boundary = True
            ls_o.select_edge_mark = True
            ls_o.edge_type_combination = "OR"

            st_o = ls_o.linestyle
            st_o.color = (ink_color[0], ink_color[1], ink_color[2])
            st_o.alpha = 0.90
            st_o.thickness = max(0.85, freestyle_thickness * 1.04)
            st_o.caps = "ROUND"
            st_o.chaining = "PLAIN"
            st_o.use_same_object = False
            _add_calligraphy_taper(st_o, min_ratio=0.55, max_ratio=1.06)
    else:
        # Fallback if called before meshes are created
        ls = fs.linesets.new("AnimeInkLines")
        ls.select_silhouette = True
        ls.select_border = True
        ls.select_crease = True
        ls.select_contour = True
        ls.select_external_contour = True
        ls.select_material_boundary = True
        ls.select_edge_mark = True
        ls.edge_type_combination = "OR"
        style = ls.linestyle
        style.color = (ink_color[0], ink_color[1], ink_color[2])
        style.alpha = 0.90
        style.thickness = freestyle_thickness
        style.caps = "ROUND"
        style.chaining = "PLAIN"
        style.use_same_object = False


def get_or_create_camera(name="RenderCam"):
    cam_obj = bpy.data.objects.get(name)
    if cam_obj is None:
        cam_data = bpy.data.cameras.new(name)
        cam_obj = bpy.data.objects.new(name, cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def point_camera(cam_obj, loc, target, ortho=True, ortho_scale=0.52, lens=85.0):
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()
    if ortho:
        cam_obj.data.type = "ORTHO"
        cam_obj.data.ortho_scale = ortho_scale
    else:
        cam_obj.data.type = "PERSP"
        cam_obj.data.lens = lens
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = 50.0


def apply_clay_override(enable=True):
    """Temporarily toggle Clay material override across scene view layer."""
    vl = bpy.context.scene.view_layers[0]
    if enable:
        vl.material_override = make_clay_mat()
    else:
        vl.material_override = None


def render_head_views(out_dir, prefix="head_v1", clay=False, res=640):
    """Render Front, Right Profile (facing right like ref_head_profile_r!), 3/4 Front, and Back."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_studio_lighting_and_render(
        res_x=res,
        res_y=res,
        freestyle_thickness=1.10 if not clay else 1.18,
        ink_color=(0.24, 0.16, 0.25) if not clay else (0.18, 0.18, 0.22),
    )
    apply_clay_override(clay)

    cam = get_or_create_camera()
    target = (0.0, 0.0, 1.40)
    dist = 2.6

    views = {
        "front": (0.0, -dist, 1.40),
        "profile_r": (-dist, 0.0, 1.40),
        "three_quarter": (-0.64, -1.06, 1.44),
        "back": (0.0, dist, 1.40),
    }
    paths = {}
    for vname, loc in views.items():
        point_camera(cam, loc, target, ortho=(vname != "three_quarter"), ortho_scale=0.52, lens=88.0)
        p = out_dir / f"{prefix}_{vname}.png"
        bpy.context.scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        paths[vname] = str(p)
    apply_clay_override(False)
    return paths


def render_body_views(out_dir, prefix="body_v1", clay=False, res_x=650, res_y=1000):
    """Render full-body Front, Right Profile, 3/4, Back matching ref_* framing (z in [-0.08, 1.72])."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_studio_lighting_and_render(
        res_x=res_x,
        res_y=res_y,
        freestyle_thickness=1.08 if not clay else 1.15,
        ink_color=(0.22, 0.15, 0.25) if not clay else (0.18, 0.18, 0.22),
    )
    apply_clay_override(clay)

    cam = get_or_create_camera()
    target = (0.0, 0.0, 0.82)
    dist = 4.0
    views = {
        "front": (0.0, -dist, 0.82),
        "profile_r": (-dist, 0.0, 0.82),
        "three_quarter": (-1.55, -2.55, 0.92),
        "back": (0.0, dist, 0.82),
    }
    paths = {}
    for vname, loc in views.items():
        point_camera(cam, loc, target, ortho=(vname != "three_quarter"), ortho_scale=1.80, lens=60.0)
        p = out_dir / f"{prefix}_{vname}.png"
        bpy.context.scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        paths[vname] = str(p)
    apply_clay_override(False)
    return paths
