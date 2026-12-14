# Starry Gothic Lavender — 3D Anime Research, Verified CC0 Asset Kit & Commercial Polish Playbook

## 1. Verified Open-Source CC0 Anime Base Mesh Asset & Grafting Kit

### Candidate Evaluation & License Audit
| Asset | Source | Size | Embedded License | Verdict |
|---|---|---|---|---|
| **`Sendagaya_Shino.vrm`** | `madjin/vrm-samples/vroid/beta/` (VRoid Studio Beta official sample) | 14.4 MB | **`CC0` (Public Domain, copyright waived, commercial & modification allowed)** — verified directly in binary GLB VRM0 metadata JSON | **SELECTED & DOWNLOADED** — complete unbroken bare anime female body + commercial-grade head/face/ears + sculpted 5-finger hands + 41 facial morphs |
| `Victoria_Rubin.vrm` / `Vita.vrm` / `HairSample_Female.vrm` | `madjin/vrm-samples/vroid/beta/` | 14.3–17.5 MB | `CC0` (verified in GLB header) | Same VRoid beta female base mesh; `Sendagaya_Shino` is smallest clean female asset |
| `Seed-san.vrm` | `vrm-c/vrm-specification/samples/Seed-san` | 10.9 MB | VRM Public License 1.0 (requires attribution to VirtualCast, Inc.) | Rejected: non-CC0 + mechanical `robo_arm` instead of human arms/hands |
| `AvatarSample_A/B/C` / `AvatarSample_D/E/F` | VRoid Studio Stable | 12–20 MB | Pixiv Sample Model Terms (NOT CC0; copyright retained) | Rejected: license restriction |

### Verified Local Files (`/Users/niuxinxin/code/live2d/blender_char/research/`)
- **Raw verified CC0 source**: `/Users/niuxinxin/code/live2d/blender_char/research/Sendagaya_Shino.vrm` (14.4 MB; symlink `Sendagaya_Shino.glb` for Blender glTF import)
- **Inspection JSON**: `/Users/niuxinxin/code/live2d/blender_char/research/sendagaya_shino_inspection.json`
- **Ready-to-graft Calibrated CC0 Kit**: `/Users/niuxinxin/code/live2d/blender_char/research/cc0_starry_graft_kit.blend` (548 KB!)
  - Pre-rotated to Starry's exact facing (`-Y` front, `+Z` up, `+X` character Left), quad-converted (`join_triangles`), seam-welded, and millimeter-calibrated to `ref_ruler_head.png` / `ref_ruler_body.png`:
  - **`CC0_Head_Welded`** (949 verts, 1,065 faces / 755 quads): continuous porcelain anime head + forehead + sculpted upturned nose + sculpted upper/lower lip bow + genuine concave eye sockets + sculpted anime ears (helix/antihelix/tragus) + seamless chin-to-neck transition (`Z = [1.2505, 1.5760]`, `Eye_L ≈ (0.0413, -0.0706, 1.4215)`, `Nose ≈ (0.0, -0.1084, 1.3837)`, `Mouth ≈ (0.0, -0.0756, 1.3607)`). **Already UV-mapped** to the agreed contract (`seam at back ±pi`, `u=0.5` center face, `v=(z-1.320)/0.260`).
  - **`CC0_Ear_L` / `CC0_Ear_R`** (84 verts, 90 faces each): standalone sculpted anime ears positioned at `|x| > 0.081, z=[1.365, 1.460]` — drop-in graftable even onto a procedural head.
  - **`CC0_Mouth_Interior`** (532 verts): calibrated 3D inner mouth cavity aligned behind `CC0_Head_Welded`'s lip opening.
  - **`CC0_Hand_Cal_L` / `CC0_Hand_Cal_R`** (830 verts, 733 faces each): sculpted 5-finger anime hands with palm pad, thumb webbing, knuckle contour, delicate relaxed finger curl, and fingernails; wrist origin normalized at `(0, 0, 0)`, length `13.2 cm` along `+X` (L) / `-X` (R).
  - **`CC0_Body_Calibrated`** (4,648 verts): full bare female anime body scaled to `Z = [0.000, 1.576]` (sculpted clavicles, bust, slender waist, deltoid/elbow/forearm taper, thighs/knees/calves/ankles).

### Graft vs. Procedural Engineering Verdict
1. **Hands (`CC0_Hand_Cal_L/R`) -> STRONGLY RECOMMEND GRAFTING** (`@outfit-artist`): Procedural lofted cylinder fingers cannot compete with 830-vert sculpted anime hands with thumb webbing, metacarpal contour, and fingernails. Wrist origin is `(0,0,0)`; place at A-pose wrist `(±0.296, -0.004, 0.868)` rotated `~-62°` around Y (for L, `+62°` for R) and tuck wrist cuff inside `WristMitt_L/R`. Keep `Hand_Palm_L/R` naming (or map cleanly in `rig_and_export.py` using bone-proximity skinning!).
2. **Ears (`CC0_Ear_L/R`) -> STRONGLY RECOMMEND GRAFTING** (`@head-artist`): Instant commercial anime ear anatomy (helix/antihelix/concha/tragus) at 84 verts each.
3. **Head (`CC0_Head_Welded` + `CC0_Mouth_Interior`) -> HIGH-IMPACT OPTION (Hybrid Superiority)** (`@head-artist`):
   - Grafting `CC0_Head_Welded` gives genuine concave 3D eye sockets, seamless chin-to-neck silhouette, sculpted nose & lip bow, zero banding, and works directly with `@shader-artist`'s `skin_shade_tex.png` UV contract (`u=0.5` front, `v=(z-1.320)/0.260`). Note: keep `eval_head_only(z, theta)` exported in `mesh_head_hair.py` for backwards compatibility, and place concave `Eye_L/R` discs slightly recessed inside the sockets (`y ≈ -0.072..-0.076`) with feathered upper/lower lashes framing the socket rim!
   - If keeping pure procedural `Head_Mesh` in Round 1, you **MUST** apply the root-cause `FaceNormalProxy` fix below (and optionally graft `CC0_Ear_L/R`) — then compare renders and switch to `CC0_Head_Welded` in Round 2 if procedural profile/sockets still trail `cc0_head_welded_subsurf_3q.png`!
4. **Torso/Legs (`CC0_Body_Calibrated`) -> REFERENCE OR SELECTIVE GRAFT** (`@outfit-artist`): Because our gothic outfit covers 80% of the torso/hips and `rig_and_export.py` binds to exact A-pose bone coordinates, keep A-pose procedural `Body_Torso`/`Arm_L/R`/`Leg_Tights_L/R` upgraded with anatomical clavicle/elbow/knee/calf cross-sections (or graft only the exposed upper-chest/clavicle & lower-leg contours aligned to A-pose).

### Drop-in Blender Python Loader Snippet (Blender 5.3)
```python
from pathlib import Path
import bpy

KIT_BLEND = Path("/Users/niuxinxin/code/live2d/blender_char/research/cc0_starry_graft_kit.blend")

def append_cc0_mesh(obj_name, target_name, col, mat=None):
    with bpy.data.libraries.load(str(KIT_BLEND), link=False) as (data_from, data_to):
        data_to.objects = [obj_name]
    obj = data_to.objects[0]
    obj.name = target_name
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return obj
```

---

## 2. Three Root-Cause Code Bugs Found in Current Pipeline

1. **P0 Face Horizontal Banding (`mesh_head_hair.py:178-192`)**:
   - `FaceNormalProxy` is a coarse `24x16` UV-sphere and `AnimeFaceNormals` (`DATA_TRANSFER`) uses `dt.loop_mapping = "NEAREST_POLYNOR"`, which copies the **flat polygon normal** of each of the 16 latitude rings onto the face! That directly created the dark horizontal cheek/nose/chin stripes in `stage1_v4_compare.png`.
   - **Fix**: Increase `FaceNormalProxy` to `u_segments=48, v_segments=32` (smooth shaded) AND switch `dt.loop_mapping = "POLYINTERP_NEAREST"` (or set exact analytical smooth ellipsoid corner normals via `mesh.normals_split_custom_set(...)`). Keep `mix_factor = 0.78–0.85` on cheeks/nose/forehead and fade weight to `0.0` around eyelids/lips so subtle lip & nose-tip relief remains crisp!
2. **P0 World-Space Blush & Hair Halo Drift (`materials_render.py:131-291`)**:
   - Both `cheek_blush` and `hair_halo` sample `ShaderNodeNewGeometry.Position` (World XYZ at hard-coded `z=1.384` and `z=1.520`), causing blush and the hair angel-ring to slide off her head whenever she tilts/nods in posed renders!
   - **Fix**: Drive blush/skin warmth from UV-mapped `skin_shade_tex.png` (`ShaderNodeTexCoord.UV`), and drive the hair angel-ring from strand `UV.y` (`v ≈ 0.22..0.38` band modulated by a soft view-normal/Kajiya-Kay specular term and strand `UV.x` jagged anime wave!) so it moves 100% locked with the rigged head and hair!
3. **P0 Jawline Outline Kink (`starry_3d_studio.html:384-406`)**:
   - Inverted hull pushes vertices along raw `objectNormal` with a uniform `uThickness = 0.0015` (1.5 mm) everywhere, causing cheek/jawline notches at sharp grazing angles and overly heavy lines in close-ups.
   - **Fix**: Compute **averaged smooth normals** (`aSmoothNormal` attribute averaging face normals across coincident vertices, or use custom transferred normals on `Head_Mesh`), apply **per-part thickness** (`0.00065–0.0008` on `Head_Mesh`/bangs, `0.0011` on hair/arms, `0.0014` on skirt/corset/boots, `0.0` on eyes/cornea/lashes/mouth/lace), and apply **distance-clamped screen-adaptive scaling** (`clamp(dist * 0.00055, minT, maxT)` inspired by MToon `ScreenCoordinates`!) plus slight Z-bias (`gl_Position.z += 0.00015 * gl_Position.w`) so outlines never z-fight over face details.

---

## 3. High-Craft 3D Anime Modeling & Shading Playbook

### Track A — Face, Eyes & Multi-Layer Hair (`@head-artist`)
- **Genshin / Good Smile Facial Plane Design**: Keep cheeks continuously convex in 3/4 view (the "anime cheek curve" has NO zygomatic hollowing); push the nose tip out cleanly by `12–15 mm` with a tiny soft underside plane (never a dark dot sticker!) and a soft philtrum dip above a delicate M-shaped upper lip bow.
- **3D Recessed Eyes**: Build a slight **concave iris dish** (`Eye_L/R`) behind a slightly convex transparent/specular **`Eye_Cornea_L/R`** shell (gives real jewel parallax when orbiting!). Frame with plush dark-plum feathered upper lashes (`Eyelash_Upper_L/R` with 2–3 outer wing spikes + outer taper) and a clean curved crease line floating `1.5 mm` above the upper lash.
- **Organic Multi-Tier Hair Sculpting**:
  - Use **3 hierarchical layers**: (1) Crown/scalp volume base + soft curved parting, (2) Primary wide ribbon clumps (`crescent` or `beveled M-diamond` cross-section with a central ridge and cupped underside so highlights catch cleanly), (3) Delicate wispy secondary strands & flyaways along forehead temples, cheekbones (tucked *outside* cheek outline by `3–5 mm` to avoid clipping!), and twin-tail tips.
  - Never terminate clumps with blunt cones — sweep tips into asymmetric thin curved S-tails (`tip_scale = 0.02`, subtle outward curl `twist_deg`) and vary strand lengths organically.
  - Apply subtle **Data Transfer normal blending** (`mix_factor = 0.30–0.45`) from a smooth crown ellipsoid onto upper bangs/crown hair so the anime angel-ring reads as one cohesive lustrous halo across adjacent clumps instead of broken stripes!

### Track B — Natural Anatomy, Gothic Drapery & Boots (`@outfit-artist`)
- **Anatomical Silhouettes**:
  - **Clavicles & Upper Chest**: Subtle paired collarbone ridges sloping gently outward/upward from the suprasternal notch (`z ≈ 1.238`) to the acromion (`x ≈ ±0.105, z ≈ 1.228`), with a soft hollow above/below — catches delicate warm cel highlights in Front & 3/4 views.
  - **Arms & Legs**: Replace uniform ellipses with subtle deltoid swell (`z ≈ 1.19`), slight inner elbow pinch, gentle upper forearm fuller curve tapering to an oval slender wrist (`ratio 1.25:1`), plus patella shelf + subtle outer gastrocnemius calf fullness + slender Achilles tendon taper above boots.
- **Organic Gothic Cloth Drapery (Anti-Lampshade Formula)**:
  - Replace single-frequency `A * sin(N * theta)` pleats with a **multi-harmonic asymmetric fold profile**:
    `r_fold(θ, v) = v^1.35 * (A1*sin(7θ + 0.4) + A2*sin(11θ - 1.1) + A3*sin(17θ + 2.3) + 0.35*A2*sin(23θ))`
    where `v=0` at waist (tight gather pinches) and `v=1` at hem (full billowing bell with gentle phase shift along `v` so folds twist naturally under gravity!).
  - Arch Tier 1 & Tier 2 cleanly higher at front center (`u ≈ 0.5`) to showcase Tier 3's starry constellation apron and gold swag chain (`ref_front.png`).
  - Give **Tier 4 petticoat** crisp ruffled wave density and **Tier 2 chiffon** slightly airy outward flare so all 4 tiers read with distinct silhouettes.
- **Victorian Heeled Boots**: Use a true feminine shoe last — `4.5 cm` sculpted block heel with concave arch waist under the instep (`z ≈ 0.018..0.045`), slight toe spring (`+4 mm` tip lift), raised stitched toe-cap seam, distinct sole welt, snug sculpted ankle cuff with rolled leather collar, separate padded tongue, 3D crossed cord laces (`catmull_rom_sample` tubes), tiny metallic eyelets, and a tied bow loop at top cuff.

### Track C — Painterly PBR+NPR Hybrid Textures & Blender LookDev (`@shader-artist`)
- **Zero Dead-Grey Shadows (The #1 Commercial Anime Rule)**:
  - Skin shadow MUST hue-shift **warmer & more saturated** (fair ivory `#FFF2EA` -> warm peach-rose `#EBB5A8`, NOT muddy brownish-grey!). Add a soft secondary **SSS warmth band** (`~0.04` wide saturated coral-peach `#F59B8C` right along the cel terminator between lit and shadow!).
  - Lavender hair shadow MUST shift **cooler & deeper violet-periwinkle** (`#CFC3F2` -> `#8C7BC4`, rim `#FFF8FF`).
  - Navy/indigo gothic velvet shadows shift toward **deep midnight royal blue-violet** (`#2C2658` -> `#171436`), while lit sheen gets a subtle soft lavender-blue Fresnel velvet fuzz!
- **Material Differentiation Matrix (Blender EEVEE + `get_gltf_material_spec()`)**:
  | Surface | Roughness | Metalness | Signature Optical Cue |
  |---|---|---|---|
  | Skin (`skin_face/body`) | `0.78` | `0.0` | Warm peach terminator band, rosy cheek/nose/ear/fingertip tint (`skin_shade_tex.png`), softest cel ramp |
  | Hair (`hair_main`) | `0.42` | `0.0` | Root→tip lavender→pearl→periwinkle streaks (`hair_strand_tex.png`) + jagged Kajiya-Kay angel-ring sheen + crisp rim |
  | Eye Iris / Cornea | `0.08` | `0.0` | 2K jewel iris (top lid cast shadow + radial fibers + glowing lower amber crescent + multi-point catchlights) + glossy `eye_cornea` highlight |
  | Gold Filigree / Charms | `0.24` | `0.88` | Crisp bright warm-gold GGX specular glint + sharp dark-bronze cel contrast |
  | Gothic Velvet Bodice | `0.68` | `0.0` | High Fresnel grazing sheen (`Sheen` / inverted rim lift) + 2K crisp gold princess scrollwork |
  | Satin Bows & Sash | `0.34` | `0.0` | Tight silk specular band + crisp piping edges (`ribbon_stripe.png`) |
  | Sheer Chiffon / Lace | `0.55` | `0.0` | `ALPHA_CLIP` (`alphaTest = 0.45`) eyelet/scallop alpha cutout (`lace_trim.png` / `lace_dark_trim.png`) — zero Z-sort bugs in WebGL2! |
  | Leather Boots | `0.26` | `0.05` | Tight glossy anisotropic-feel specular streak along instep/toe-cap + matte dark sole (`0.75`) |
  | Diamond Tights | `0.62` | `0.0` | Sheer warm-skin highlight centered on front shin/thigh (`u=0.5`) with razor-crisp dark-plum lattice |
- **Delicate Ink LineArt**: Tint outlines warm plum-brown `#3B2444` (never harsh pure black `#000000`!); keep facial/eye/nose lines ultra-thin or suppressed in Freestyle, and medium crisp on clothing silhouettes.

### Track D — Commercial Three.js WebGL2 MToon / Genshin Shader (`@studio-dev`)
- **Upgrade `MeshToonMaterial` via `onBeforeCompile` (MToon-inspired WebGL2 NPR)**:
  - Standard Three.js `MeshToonMaterial` multiplies `diffuseColor` by a monochrome `gradientMap`, producing dead grey shadows. Inject a **colored shadow-tint + warm terminator SSS band** right in `#include <lights_fragment_end>`:
    ```glsl
    // Compute directional cel factor from key light direction in view space:
    float ndl = dot(normalize(normal), normalize(uKeyLightViewDir));
    float cel = smoothstep(uShadeShift - uShadeFeather, uShadeShift + uShadeFeather, ndl);
    // Warm subsurface terminator strip on skin (peaks right at cel transition!)
    float sssBand = exp(-pow((ndl - uShadeShift) / 0.08, 2.0)) * uSssStrength;
    vec3 litCol = diffuseColor.rgb;
    vec3 shCol = diffuseColor.rgb * uShadowTint; // e.g. vec3(0.92, 0.72, 0.70) for skin!
    vec3 celOut = mix(shCol, litCol, cel) + uSssColor * sssBand;
    // Parametric MToon Rim Light (Fresnel^power * litMask):
    float fresnel = pow(clamp(1.0 - abs(dot(normalize(normal), normalize(vViewPosition))), 0.0, 1.0), uRimPower);
    float rimMask = smoothstep(0.35, 0.65, fresnel) * mix(1.0, cel, uRimLitMix);
    celOut += uRimColor * rimMask * uRimStrength;
    ```
  - **Material-Specific Micro-Specular**: Add a crisp Blinn-Phong/GGX highlight (`pow(max(dot(N, H), 0.0), shininess)`) stepped via `smoothstep` for **gold charms** (`shininess=48`, bright gold), **leather boots** (`shininess=36`, cool lavender-white), **satin bows** (`shininess=20`, soft silk), and **UV/view-locked hair angel-ring** (using `vUv.y` band + `smoothstep` Kajiya-Kay shift so it tracks head pose!).
  - **Clean Console & Shadows**: Replace deprecated `THREE.Clock` with `performance.now()` (or `THREE.Timer`) and `THREE.PCFSoftShadowMap` with `THREE.PCFShadowMap`; add a soft radial alpha gradient **contact shadow disc** under boots so the studio floor shadow looks silky-soft instead of pixelated!
  - **Pose 1 Right Arm Fix**: In Blender world coordinates, lifting `Arm_R` forward & upward to wave requires **positive `+ry`** (mirroring left arm's `-ry`) plus gentle elbow bend forward (`-Y`) and curled fingers — verify zero puff-sleeve pinch or torso intersection!
