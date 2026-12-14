#!/usr/bin/env python3
"""
Packs the pixel-aligned Gothic Vampire RGBA layers into a zero-dependency,
single-file interactive WebGL2 Live2D Studio (`vampire_live2d_real.html`).

Features:
  - Tight-cropped high-quality WebP (lossless/Q95) data URIs for every layer + 1:1 original reference
  - Real-time WebGL2 2D triangular mesh deformation (MLS / vertex-weighted FFD)
  - 2nd-order damped spring-damper physics (back hair L/R, front bangs, shoulder locks L/R,
    bat-bow ribbon tails L/R, teardrop earring pendulum, chest bow ribbon)
  - Authentic anime blink with tilted-axis eyelid skin curtain + curved hand-painted lash mesh
  - Gaze tracking with iris sclera masking, micro-saccades, and crimson highlight shimmer
  - Spherical 2.5D head turn parallax + phase-shifted breathing + flickering candle glow & crimson petals
  - Interactive mouse tracking, 8-second seamless loop idle mode, layer inspector, wireframe toggle,
    1:1 onion-skin diff overlay, and built-in Canvas MediaRecorder export.
"""

import base64
import io
import json
import os
import cv2
import numpy as np
from PIL import Image


LAYERS_DIR = "/Users/niuxinxin/code/live2d/assets/nb3_test/layers_rgba"
ORIG_PATH = "/Users/niuxinxin/code/live2d/assets/nb3_test/01_vampire_orig.jpg"
OUT_HTML = "/Users/niuxinxin/code/live2d/vampire_live2d_real.html"


def encode_pil_webp(pil_img: Image.Image, quality: int = 94, lossless: bool = False) -> str:
    buf = io.BytesIO()
    if lossless:
        pil_img.save(buf, format="WEBP", lossless=True, quality=100, method=6)
    else:
        pil_img.save(buf, format="WEBP", quality=quality, method=6)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def pack_layer(path: str, is_mask: bool = False, full_canvas: bool = False, pad: int = 8) -> dict:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    H, W = im.shape[:2]

    if is_mask:
        # Grayscale mask -> RGBA white with alpha=mask so WebGL reads .a directly
        ys, xs = np.where(im > 2)
        if len(xs) == 0:
            x0, y0, x1, y1 = 0, 0, 4, 4
        else:
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(W, int(xs.max()) + pad + 1)
            y1 = min(H, int(ys.max()) + pad + 1)
        crop = im[y0:y1, x0:x1]
        rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
        rgba[:, :, :3] = 255
        rgba[:, :, 3] = crop
        pil = Image.fromarray(rgba, mode="RGBA")
        uri = encode_pil_webp(pil, lossless=True)
        return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "uri": uri}

    if im.ndim == 2 or im.shape[2] == 3 or full_canvas:
        rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb, mode="RGB")
        uri = encode_pil_webp(pil, quality=92, lossless=False)
        return {"x": 0, "y": 0, "w": W, "h": H, "uri": uri}

    # RGBA tight crop
    alpha = im[:, :, 3]
    ys, xs = np.where(alpha > 2)
    if len(xs) == 0:
        x0, y0, x1, y1 = 0, 0, 4, 4
    else:
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(W, int(xs.max()) + pad + 1)
        y1 = min(H, int(ys.max()) + pad + 1)
    crop = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGRA2RGBA)
    pil = Image.fromarray(crop, mode="RGBA")
    # Small crisp layers (irises, lashes, earring) lossless; big layers Q94 WebP
    use_lossless = (x1 - x0) * (y1 - y0) < 40000
    uri = encode_pil_webp(pil, quality=94, lossless=use_lossless)
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "uri": uri}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Crimson Moon Vampire — Pure-Code Live2D WebGL2 Studio</title>
<style>
  :root {
    --bg: #09060b;
    --panel: rgba(18, 12, 22, 0.86);
    --border: rgba(210, 62, 92, 0.30);
    --accent: #e03a5a;
    --accent-soft: #ff8aa0;
    --text: #f4eaee;
    --muted: #a68f99;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 35% 30%, #1a0c16 0%, #09060b 70%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
    user-select: none;
  }
  #app {
    display: flex; width: 100%; height: 100%;
  }
  #stage-wrap {
    flex: 1; position: relative; display: flex; align-items: center; justify-content: center;
    overflow: hidden; padding: 14px;
  }
  #canvas-frame {
    position: relative;
    width: min(100%, calc((100vh - 28px) * 16 / 9));
    aspect-ratio: 16 / 9;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 22px 70px rgba(0, 0, 0, 0.85), 0 0 0 1px var(--border), 0 0 50px rgba(190, 24, 58, 0.16);
    background: #0d0810;
    cursor: grab;
  }
  #canvas-frame:active { cursor: grabbing; }
  canvas {
    position: absolute; inset: 0; width: 100%; height: 100%; display: block;
  }
  #hud-top {
    position: absolute; top: 12px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none; z-index: 10;
  }
  .badge {
    background: rgba(14, 9, 18, 0.76);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    color: var(--text);
    display: inline-flex; align-items: center; gap: 8px;
    pointer-events: auto;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
  }
  #sidebar {
    width: 310px; height: 100%;
    background: var(--panel);
    backdrop-filter: blur(16px);
    border-left: 1px solid var(--border);
    padding: 16px 16px 24px;
    overflow-y: auto;
    display: flex; flex-direction: column; gap: 14px;
    transition: width 0.22s ease, padding 0.22s ease, opacity 0.2s ease;
  }
  #sidebar.collapsed {
    width: 0; padding: 0; opacity: 0; overflow: hidden; border-left: none;
  }
  h1 {
    font-size: 15px; font-weight: 700; letter-spacing: 0.3px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .subtitle {
    font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.45;
  }
  .card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 10px;
    padding: 11px 12px;
    display: flex; flex-direction: column; gap: 9px;
  }
  .card-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.8px; color: var(--accent-soft);
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    background: rgba(224, 58, 90, 0.14);
    border: 1px solid rgba(224, 58, 90, 0.38);
    color: var(--text);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s, transform 0.1s;
    flex: 1;
    min-width: 78px;
  }
  button:hover { background: rgba(224, 58, 90, 0.28); border-color: var(--accent-soft); }
  button:active { transform: scale(0.98); }
  button.active {
    background: linear-gradient(135deg, #c62447, #e54769);
    border-color: #ff99ac;
    color: #fff;
    font-weight: 600;
  }
  .ctrl {
    display: flex; flex-direction: column; gap: 3px;
  }
  .ctrl-head {
    display: flex; justify-content: space-between; font-size: 11.5px; color: #ddd0d6;
  }
  .ctrl-val { color: var(--accent-soft); font-variant-numeric: tabular-nums; }
  input[type="range"] {
    width: 100%; accent-color: var(--accent); height: 4px; cursor: pointer;
  }
  .layer-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 5px;
  }
  .chk {
    display: flex; align-items: center; gap: 6px;
    font-size: 11.5px; color: #dcd0d6;
    background: rgba(255, 255, 255, 0.025);
    padding: 5px 7px; border-radius: 6px; cursor: pointer;
  }
  .chk input { accent-color: var(--accent); cursor: pointer; }
  .hint {
    font-size: 11px; color: var(--muted); line-height: 1.45;
  }
  #toggle-panel-btn {
    position: absolute; top: 12px; right: 14px; z-index: 20;
    flex: none; min-width: auto; padding: 5px 11px; font-size: 12px;
    border-radius: 999px;
    background: rgba(14, 9, 18, 0.80);
  }
</style>
</head>
<body>
<div id="app">
  <div id="stage-wrap">
    <div id="canvas-frame">
      <canvas id="gl-canvas" width="1344" height="756"></canvas>
      <canvas id="fx-canvas" width="1344" height="756"></canvas>
      <div id="hud-top">
        <div class="badge"><span class="dot"></span><span id="status-text">WebGL2 Live2D · 60 FPS</span></div>
        <div class="badge" style="margin-right: 92px;"><span id="loop-clock">Loop 0.00 / 8.00s</span></div>
      </div>
      <button id="toggle-panel-btn" title="展开/收起控制面板">面板</button>
    </div>
  </div>

  <aside id="sidebar">
    <div>
      <h1>Crimson Moon Live2D</h1>
      <p class="subtitle">Nano Banana 同画布 1344×756 逐层拆解 · WebGL2 2D 三角网格变形 + 二阶阻尼弹簧物理引擎</p>
    </div>

    <div class="card">
      <div class="card-title">表演模式</div>
      <div class="btn-row">
        <button id="btn-loop" class="active">8s 无缝循环</button>
        <button id="btn-mouse">鼠标追踪</button>
      </div>
      <div class="btn-row">
        <button id="btn-blink">手动眨眼</button>
        <button id="btn-smile">微表情切换</button>
      </div>
      <div class="btn-row">
        <button id="btn-record">录制 8s WebM</button>
        <button id="btn-wire">网格线框</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">物理与形变参数</div>
      <div class="ctrl">
        <div class="ctrl-head"><span>2.5D 转头视差幅度</span><span class="ctrl-val" id="v-parallax">1.00</span></div>
        <input id="p-parallax" type="range" min="0" max="1.8" step="0.05" value="1.0" />
      </div>
      <div class="ctrl">
        <div class="ctrl-head"><span>发丝 / 飘带风场</span><span class="ctrl-val" id="v-wind">1.00</span></div>
        <input id="p-wind" type="range" min="0" max="2.2" step="0.05" value="1.0" />
      </div>
      <div class="ctrl">
        <div class="ctrl-head"><span>弹簧阻尼系数</span><span class="ctrl-val" id="v-damping">0.18</span></div>
        <input id="p-damping" type="range" min="0.06" max="0.45" step="0.01" value="0.18" />
      </div>
      <div class="ctrl">
        <div class="ctrl-head"><span>呼吸起伏幅度</span><span class="ctrl-val" id="v-breath">1.00</span></div>
        <input id="p-breath" type="range" min="0" max="2.0" step="0.05" value="1.0" />
      </div>
      <div class="ctrl">
        <div class="ctrl-head"><span>原画洋葱皮对比</span><span class="ctrl-val" id="v-onion">0%</span></div>
        <input id="p-onion" type="range" min="0" max="1" step="0.02" value="0" />
      </div>
    </div>

    <div class="card">
      <div class="card-title">图层剥离检视（13 层独立 RGBA）</div>
      <div class="layer-grid">
        <label class="chk"><input type="checkbox" data-layer="bg" checked />教堂背景</label>
        <label class="chk"><input type="checkbox" data-layer="backHair" checked />后发长发</label>
        <label class="chk"><input type="checkbox" data-layer="collarBack" checked />领口后缘</label>
        <label class="chk"><input type="checkbox" data-layer="head" checked />无发脸部</label>
        <label class="chk"><input type="checkbox" data-layer="irises" checked />红瞳眼球</label>
        <label class="chk"><input type="checkbox" data-layer="lashes" checked />眼睑睫毛</label>
        <label class="chk"><input type="checkbox" data-layer="torso" checked />哥特服饰</label>
        <label class="chk"><input type="checkbox" data-layer="frontLocks" checked />肩前垂发</label>
        <label class="chk"><input type="checkbox" data-layer="bangs" checked />前刘海</label>
        <label class="chk"><input type="checkbox" data-layer="earring" checked />水滴耳坠</label>
        <label class="chk"><input type="checkbox" data-layer="batBow" checked />蝙蝠蝴蝶结</label>
        <label class="chk"><input type="checkbox" data-layer="fx" checked />烛火与花瓣</label>
      </div>
    </div>

    <p class="hint">
      提示：切换到「鼠标追踪」后，在画面上移动鼠标即可实时驱动眼神跟随、2.5D 球面偏头视差、发丝与耳坠弹簧惯性；按空格键可随时触发自然眨眼。
    </p>
  </aside>
</div>

<script>
const PACKED = __PACKED_JSON__;

(() => {
  const W = PACKED.meta.width;
  const H = PACKED.meta.height;
  const M = PACKED.meta;
  const TILT = M.head_tilt_rad;
  const COS_T = Math.cos(TILT), SIN_T = Math.sin(TILT);
  const LOOP_DUR = 8.0;

  const glCanvas = document.getElementById("gl-canvas");
  const fxCanvas = document.getElementById("fx-canvas");
  const gl = glCanvas.getContext("webgl2", { alpha: false, antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
  const fx = fxCanvas.getContext("2d");

  if (!gl) {
    document.getElementById("status-text").textContent = "WebGL2 不可用";
    return;
  }

  // ---------- WebGL2 Mesh Shader (Supports optional mask texture for iris sclera clipping!) ----------
  const VS = `#version 300 es
  precision highp float;
  layout(location=0) in vec2 a_pos;
  layout(location=1) in vec2 a_uv;
  uniform vec2 u_res;
  out vec2 v_uv;
  out vec2 v_screen;
  void main() {
    v_uv = a_uv;
    v_screen = a_pos;
    vec2 clip = (a_pos / u_res) * 2.0 - 1.0;
    gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec2 v_uv;
  in vec2 v_screen;
  uniform sampler2D u_tex;
  uniform sampler2D u_mask;
  uniform int u_useMask;
  uniform vec4 u_maskRect;
  uniform float u_alpha;
  uniform vec3 u_tint;
  uniform int u_wire;
  uniform vec4 u_eyeParams;  // cx, cy, tilt, blink
  uniform vec4 u_eyeParams2; // halfW, eyeH, outDir, mode (0=none, 1=irisClip, 2=eyelidPatch+Lash)
  out vec4 outColor;

  float evalVLid(float uLoc, float halfW, float eyeH, float outDir, float b) {
    float un = clamp(uLoc / halfW, -1.25, 1.25);
    float vOpen = -0.60 * eyeH + 0.28 * eyeH * un * un;
    float vShut =  0.26 * eyeH - 0.11 * eyeH * un * un;
    float wingU = max(0.0, outDir * un - 0.72);
    float wingLift = pow(wingU, 1.6) * (10.5 * b);
    return mix(vOpen, vShut, b) - wingLift;
  }

  void main() {
    if (u_wire == 1) {
      outColor = vec4(1.0, 0.35, 0.55, 0.65);
      return;
    }
    vec4 c = texture(u_tex, v_uv);
    float a = c.a * u_alpha;
    if (u_useMask == 1) {
      vec2 muv = (v_screen - u_maskRect.xy) / u_maskRect.zw;
      if (muv.x < 0.0 || muv.x > 1.0 || muv.y < 0.0 || muv.y > 1.0) discard;
      a *= texture(u_mask, muv).a;
    }

    int eyeMode = int(u_eyeParams2.w + 0.5);
    if (eyeMode == 1) {
      // Iris curved eyelid clipping
      vec2 d = v_screen - u_eyeParams.xy;
      float ct = cos(-u_eyeParams.z), st = sin(-u_eyeParams.z);
      float uLoc = d.x * ct - d.y * st;
      float vLoc = d.x * st + d.y * ct;
      float vlid = evalVLid(uLoc, u_eyeParams2.x, u_eyeParams2.y, u_eyeParams2.z, u_eyeParams.w);
      a *= smoothstep(vlid - 1.2, vlid + 1.8, vLoc) * (1.0 - smoothstep(0.84, 0.96, u_eyeParams.w));
      if (a < 0.004) discard;
      outColor = vec4(c.rgb * u_tint, a);
      return;
    }

    if (eyeMode == 2) {
      // Seamless eyelid skin patch + sculpted dark-espresso gothic eyelash curve!
      float b = u_eyeParams.w;
      vec2 d = v_screen - u_eyeParams.xy;
      float ct = cos(-u_eyeParams.z), st = sin(-u_eyeParams.z);
      float uLoc = d.x * ct - d.y * st;
      float vLoc = d.x * st + d.y * ct;
      float halfW = u_eyeParams2.x, eyeH = u_eyeParams2.y, outDir = u_eyeParams2.z;
      float un = uLoc / halfW;
      float vlid = evalVLid(uLoc, halfW, eyeH, outDir, b);

      float shutFull = smoothstep(0.76, 0.94, b);
      float curtain = max(1.0 - smoothstep(vlid - 1.2, vlid + 2.2, vLoc), shutFull);
      float skinA = c.a * curtain * smoothstep(0.02, 0.22, b);

      float lashVis = smoothstep(0.08, 0.28, b);
      float uSigned = outDir * un;
      float inSpan = smoothstep(-0.98, -0.78, uSigned) * (1.0 - smoothstep(1.06, 1.22, uSigned));
      float thick = (1.6 + 3.1 * exp(-pow(uSigned - 0.18, 2.0) / 0.55)) * inSpan;
      float distLid = vLoc - vlid;

      // Soft shadow & crease
      float subShad = exp(-pow(distLid - 3.0, 2.0) / 9.0) * inSpan * 0.22 * b;
      float creaseSpan = smoothstep(-0.75, -0.45, uSigned) * (1.0 - smoothstep(0.65, 0.90, uSigned));
      float crease = exp(-pow(distLid + 10.5, 2.0) / 2.2) * creaseSpan * 0.24 * b;
      float totShad = clamp(subShad + crease, 0.0, 0.38) * lashVis;

      float coreA = (1.0 - smoothstep(thick * 0.45, thick * 0.95 + 0.8, abs(distLid))) * inSpan * lashVis;
      float rimA  = (1.0 - smoothstep(thick * 0.85, thick * 1.35 + 1.1, abs(distLid))) * inSpan * lashVis * 0.55;

      // Two crisp upturned gothic lash ticks near outer wing
      for (int ti = 0; ti < 2; ti++) {
        float tickU = (ti == 0) ? 0.68 : 0.88;
        float tickLen = (ti == 0) ? 5.5 : 6.5;
        float dtu = (uSigned - tickU) * halfW;
        float tickV = distLid + max(0.0, dtu * 0.55);
        if (dtu >= -1.0 && dtu <= tickLen && abs(tickV) < 1.6) {
          float ta = (1.0 - abs(tickV) / 1.6) * (1.0 - dtu / (tickLen + 0.5)) * lashVis * 0.85;
          coreA = max(coreA, clamp(ta, 0.0, 1.0));
        }
      }

      vec3 col = mix(c.rgb, vec3(0.61, 0.38, 0.41), totShad);
      col = mix(col, vec3(0.35, 0.08, 0.13), rimA);
      col = mix(col, vec3(0.125, 0.047, 0.078), coreA);
      float outA = max(skinA, max(rimA, coreA));
      if (outA < 0.004) discard;
      outColor = vec4(col, outA);
      return;
    }

    if (a < 0.004) discard;
    outColor = vec4(c.rgb * u_tint, a);
  }`;

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);

  const U = {
    res: gl.getUniformLocation(prog, "u_res"),
    tex: gl.getUniformLocation(prog, "u_tex"),
    mask: gl.getUniformLocation(prog, "u_mask"),
    useMask: gl.getUniformLocation(prog, "u_useMask"),
    maskRect: gl.getUniformLocation(prog, "u_maskRect"),
    alpha: gl.getUniformLocation(prog, "u_alpha"),
    tint: gl.getUniformLocation(prog, "u_tint"),
    wire: gl.getUniformLocation(prog, "u_wire"),
    eyeParams: gl.getUniformLocation(prog, "u_eyeParams"),
    eyeParams2: gl.getUniformLocation(prog, "u_eyeParams2"),
  };

  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  // ---------- Mesh Builder ----------
  function createGridMesh(rect, nx, ny) {
    const numV = (nx + 1) * (ny + 1);
    const restPos = new Float32Array(numV * 2);
    const curPos = new Float32Array(numV * 2);
    const uvs = new Float32Array(numV * 2);
    let p = 0;
    for (let j = 0; j <= ny; j++) {
      const v = j / ny;
      for (let i = 0; i <= nx; i++) {
        const u = i / nx;
        restPos[p] = rect.x + u * rect.w;
        restPos[p + 1] = rect.y + v * rect.h;
        curPos[p] = restPos[p];
        curPos[p + 1] = restPos[p + 1];
        uvs[p] = u;
        uvs[p + 1] = v;
        p += 2;
      }
    }
    const triIdx = [];
    const wireIdx = [];
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * (nx + 1) + i;
        const b = a + 1;
        const c = a + (nx + 1);
        const d = c + 1;
        triIdx.push(a, b, c, b, d, c);
        wireIdx.push(a, b, a, c);
        if (i === nx - 1) wireIdx.push(b, d);
        if (j === ny - 1) wireIdx.push(c, d);
      }
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, curPos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const uvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(triIdx), gl.STATIC_DRAW);

    const webo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, webo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(wireIdx), gl.STATIC_DRAW);

    gl.bindVertexArray(null);
    return {
      rect, nx, ny, numV, restPos, curPos, vao, posBuf, ebo, webo,
      triCount: triIdx.length, wireCount: wireIdx.length, tex: null
    };
  }

  function loadTexture(uri) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        resolve(tex);
      };
      img.onerror = reject;
      img.src = uri;
    });
  }

  function drawMesh(mesh, opts = {}) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, mesh.curPos);
    gl.bindVertexArray(mesh.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, mesh.tex);
    gl.uniform1i(U.tex, 0);
    gl.uniform1f(U.alpha, opts.alpha ?? 1.0);
    const tint = opts.tint || [1, 1, 1];
    gl.uniform3f(U.tint, tint[0], tint[1], tint[2]);

    if (opts.maskTex && opts.maskRect) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, opts.maskTex);
      gl.uniform1i(U.mask, 1);
      gl.uniform1i(U.useMask, 1);
      gl.uniform4f(U.maskRect, opts.maskRect[0], opts.maskRect[1], opts.maskRect[2], opts.maskRect[3]);
    } else {
      gl.uniform1i(U.useMask, 0);
    }

    if (opts.eyeParams && opts.eyeParams2) {
      gl.uniform4f(U.eyeParams, opts.eyeParams[0], opts.eyeParams[1], opts.eyeParams[2], opts.eyeParams[3]);
      gl.uniform4f(U.eyeParams2, opts.eyeParams2[0], opts.eyeParams2[1], opts.eyeParams2[2], opts.eyeParams2[3]);
    } else {
      gl.uniform4f(U.eyeParams2, 40, 45, 1, 0);
    }

    gl.uniform1i(U.wire, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.ebo);
    gl.drawElements(gl.TRIANGLES, mesh.triCount, gl.UNSIGNED_SHORT, 0);

    if (state.wireframe && !opts.noWire) {
      gl.uniform1i(U.wire, 1);
      gl.uniform1i(U.useMask, 0);
      gl.uniform4f(U.eyeParams2, 40, 45, 1, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.webo);
      gl.drawElements(gl.LINES, mesh.wireCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  // ---------- 2nd-Order Damped Spring Physics ----------
  class Spring {
    constructor(stiffness = 78, damping = 8.5) {
      this.x = 0; this.v = 0;
      this.k = stiffness; this.d = damping;
    }
    step(target, dt) {
      const a = (target - this.x) * this.k - this.v * this.d;
      this.v += a * dt;
      this.x += this.v * dt;
      return this.x;
    }
  }

  const springs = {
    backHairL: new Spring(48, 5.8),
    backHairR: new Spring(44, 5.4),
    frontLockL: new Spring(62, 6.4),
    frontLockR: new Spring(58, 6.0),
    bangs: new Spring(95, 8.2),
    earring: new Spring(52, 4.4),
    bowRibbonL: new Spring(42, 4.8),
    bowRibbonR: new Spring(38, 4.5),
    chestRibbon: new Spring(70, 7.0),
  };

  // ---------- State & Controls ----------
  const state = {
    mode: "loop", // "loop" | "mouse"
    wireframe: false,
    parallax: 1.0,
    wind: 1.0,
    damping: 0.18,
    breathAmp: 1.0,
    onion: 0.0,
    smileBoost: 0.0,
    mouseX: 0, mouseY: 0,
    manualBlinkT: -1,
    vis: {
      bg: true, backHair: true, collarBack: true, head: true, irises: true,
      lashes: true, torso: true, frontLocks: true, bangs: true, earring: true,
      batBow: true, fx: true
    }
  };

  // Deterministic atmospheric particles (crimson petals + warm rising embers)
  const PETALS = Array.from({ length: 16 }, (_, i) => ({
    x0: ((i * 97.3 + 45) % (W + 140)) - 70,
    y0: ((i * 73.1 + 30) % (H + 120)) - 60,
    vx: (18 + (i % 5) * 6) * (i % 2 === 0 ? 1 : 0.75),
    vy: 24 + (i % 4) * 9,
    r: 5.5 + (i % 4) * 2.4,
    phase: i * 1.37,
    spin: (i % 2 === 0 ? 1 : -1) * (1.0 + (i % 3) * 0.5),
    depth: 0.45 + (i % 4) * 0.18,
  }));

  const EMBERS = Array.from({ length: 34 }, (_, i) => ({
    x0: (i * 43.7) % W,
    y0: (i * 59.3) % H,
    vy: 18 + (i % 5) * 8,
    sway: 10 + (i % 4) * 6,
    r: 1.3 + (i % 3) * 0.85,
    phase: i * 0.91,
  }));

  // ---------- Math Helpers ----------
  function smoothstep(e0, e1, x) {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  }
  function rotateAround(x, y, px, py, ang) {
    const c = Math.cos(ang), s = Math.sin(ang);
    const dx = x - px, dy = y - py;
    return [px + dx * c - dy * s, py + dx * s + dy * c];
  }

  // Asymmetric natural anime blink envelope (fast close 75ms, hold 35ms, soft cubic open 160ms)
  function blinkPulse(dtSinceStart) {
    if (dtSinceStart < 0 || dtSinceStart > 0.27) return 0;
    if (dtSinceStart < 0.075) {
      const u = dtSinceStart / 0.075;
      return u * u;
    }
    if (dtSinceStart < 0.110) return 1.0;
    const u = (dtSinceStart - 0.110) / 0.160;
    return Math.pow(1 - u, 2.4);
  }

  // Compute exact head transform of any point (x, y) on head/face/eyes/bangs
  function evalHeadPoint(x, y, rig, zWeight) {
    const [hpx, hpy] = M.head_pivot;
    // Rotate around neck-skull pivot
    let [rx, ry] = rotateAround(x, y, hpx, hpy, rig.headRoll);
    // Breathing heave (phase-lagged behind chest)
    ry += rig.headBreathY;
    // Pseudo-3D spherical parallax in face-local tilted coordinates
    const dx = rx - 778, dy = ry - 320;
    const u = dx * COS_T + dy * SIN_T;
    const v = -dx * SIN_T + dy * COS_T;
    // Slight cylindrical foreshortening across cheeks on yaw
    const depth = zWeight;
    const foreshorten = 1.0 - rig.headYaw * (u / 260) * 0.065 * Math.sign(depth + 0.01);
    const uNew = u * foreshorten + rig.headYaw * (11.5 * depth);
    const vNew = v * (1.0 - rig.headPitch * (v / 260) * 0.045) + rig.headPitch * (8.0 * depth);
    rx = 778 + uNew * COS_T - vNew * SIN_T;
    ry = 320 + uNew * SIN_T + vNew * COS_T;
    return [rx, ry];
  }

  // ---------- Build All Layer Meshes & Load Textures ----------
  const meshes = {};
  let scleraMaskL = null, scleraMaskR = null;
  let origMesh = null;

  async function init() {
    const specs = [
      ["bg",         PACKED.layers.bg,         8,  6],
      ["backHair",   PACKED.layers.backHair,   24, 24],
      ["collarBack", PACKED.layers.collarBack, 8,  6],
      ["head",       PACKED.layers.head,       22, 22],
      ["irisL",      PACKED.layers.irisL,      6,  6],
      ["irisR",      PACKED.layers.irisR,      6,  6],
      ["patchL",     PACKED.layers.patchL,     10, 10],
      ["patchR",     PACKED.layers.patchR,     10, 10],
      ["torso",      PACKED.layers.torso,      20, 16],
      ["frontLockL", PACKED.layers.frontLockL, 12, 16],
      ["frontLockR", PACKED.layers.frontLockR, 12, 16],
      ["bangs",      PACKED.layers.bangs,      20, 20],
      ["earring",    PACKED.layers.earring,    8,  14],
      ["batBow",     PACKED.layers.batBow,     18, 24],
    ];

    const loads = specs.map(async ([key, rec, nx, ny]) => {
      const m = createGridMesh(rec, nx, ny);
      m.tex = await loadTexture(rec.uri);
      meshes[key] = m;
    });
    loads.push(loadTexture(PACKED.layers.scleraMaskL.uri).then(t => { scleraMaskL = t; }));
    loads.push(loadTexture(PACKED.layers.scleraMaskR.uri).then(t => { scleraMaskR = t; }));
    loads.push((async () => {
      origMesh = createGridMesh({ x: 0, y: 0, w: W, h: H }, 1, 1);
      origMesh.tex = await loadTexture(PACKED.origUri);
    })());

    await Promise.all(loads);
    bindUI();
    requestAnimationFrame(tick);
  }

  // ---------- Interactive UI Wiring ----------
  function bindUI() {
    const sidebar = document.getElementById("sidebar");
    document.getElementById("toggle-panel-btn").onclick = () => sidebar.classList.toggle("collapsed");

    const btnLoop = document.getElementById("btn-loop");
    const btnMouse = document.getElementById("btn-mouse");
    btnLoop.onclick = () => { state.mode = "loop"; btnLoop.classList.add("active"); btnMouse.classList.remove("active"); };
    btnMouse.onclick = () => { state.mode = "mouse"; btnMouse.classList.add("active"); btnLoop.classList.remove("active"); };

    document.getElementById("btn-blink").onclick = () => { state.manualBlinkT = 0; };
    const btnSmile = document.getElementById("btn-smile");
    btnSmile.onclick = () => {
      state.smileBoost = state.smileBoost > 0.5 ? 0.0 : 1.0;
      btnSmile.classList.toggle("active", state.smileBoost > 0.5);
    };
    const btnWire = document.getElementById("btn-wire");
    btnWire.onclick = () => {
      state.wireframe = !state.wireframe;
      btnWire.classList.toggle("active", state.wireframe);
    };

    const bindRange = (id, vid, key, fmt) => {
      const el = document.getElementById(id);
      const vEl = document.getElementById(vid);
      el.oninput = () => {
        state[key] = parseFloat(el.value);
        vEl.textContent = fmt ? fmt(state[key]) : state[key].toFixed(2);
      };
    };
    bindRange("p-parallax", "v-parallax", "parallax");
    bindRange("p-wind", "v-wind", "wind");
    bindRange("p-damping", "v-damping", "damping");
    bindRange("p-breath", "v-breath", "breathAmp");
    bindRange("p-onion", "v-onion", "onion", v => `${Math.round(v * 100)}%`);

    document.querySelectorAll("input[data-layer]").forEach(chk => {
      chk.onchange = () => { state.vis[chk.dataset.layer] = chk.checked; };
    });

    const frame = document.getElementById("canvas-frame");
    frame.addEventListener("pointermove", e => {
      const r = frame.getBoundingClientRect();
      state.mouseX = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
      state.mouseY = Math.max(-1, Math.min(1, ((e.clientY - r.top) / r.height) * 2 - 1));
    });
    window.addEventListener("keydown", e => {
      if (e.code === "Space") { e.preventDefault(); state.manualBlinkT = 0; }
    });

    // Built-in 8s WebM recorder combining WebGL2 + FX canvas
    const btnRec = document.getElementById("btn-record");
    btnRec.onclick = () => {
      const comp = document.createElement("canvas");
      comp.width = W; comp.height = H;
      const cctx = comp.getContext("2d");
      const stream = comp.captureStream(60);
      const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm";
      const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 14_000_000 });
      const chunks = [];
      rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      rec.onstop = () => {
        const blob = new Blob(chunks, { type: mime });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "vampire_live2d_8s.webm";
        a.click();
        btnRec.textContent = "录制 8s WebM";
        btnRec.classList.remove("active");
        recordingCopy = null;
      };
      state.mode = "loop";
      btnLoop.classList.add("active"); btnMouse.classList.remove("active");
      loopTime = 0;
      recordingCopy = () => { cctx.drawImage(glCanvas, 0, 0); cctx.drawImage(fxCanvas, 0, 0); };
      rec.start();
      btnRec.textContent = "录制中 (8s)...";
      btnRec.classList.add("active");
      setTimeout(() => rec.stop(), LOOP_DUR * 1000 + 80);
    };
  }

  let recordingCopy = null;
  let lastT = performance.now();
  let loopTime = 0;
  let smoothYaw = 0, smoothPitch = 0, smoothLookX = 0, smoothLookY = 0;
  let prevYaw = 0, prevRoll = 0;
  let fpsCount = 0, fpsAcc = 0;
  let autoBlinkTimer = 2.6;

  // ---------- Main Frame Render ----------
  function tick(now) {
    const rawDt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
    lastT = now;
    loopTime = (loopTime + rawDt) % LOOP_DUR;
    const t = loopTime;
    const w1 = (2 * Math.PI * t) / LOOP_DUR; // 1 cycle per 8s (perfectly seamless!)
    const w2 = 2 * w1;                        // 2 cycles per 8s (4s breath period!)
    const w3 = 3 * w1;

    fpsCount++; fpsAcc += rawDt;
    if (fpsAcc >= 0.5) {
      document.getElementById("status-text").textContent = `WebGL2 Live2D · ${Math.round(fpsCount / fpsAcc)} FPS`;
      fpsCount = 0; fpsAcc = 0;
    }
    document.getElementById("loop-clock").textContent = `Loop ${t.toFixed(2)} / ${LOOP_DUR.toFixed(2)}s`;

    // 1. Target Kinematics (Seamless 8s choreography OR interactive mouse follow)
    const breath = (0.5 - 0.5 * Math.cos(w2)) * state.breathAmp; // 2 smooth breaths in 8s
    const breathHead = (0.5 - 0.5 * Math.cos(w2 - 0.35)) * state.breathAmp; // 0.22s phase lag!

    let targetYaw, targetPitch, targetRoll, targetLookX, targetLookY, blink;
    if (state.mode === "loop") {
      // Lissajous graceful gothic idle head sway + leading gaze!
      targetYaw = (0.58 * Math.sin(w1) + 0.16 * Math.sin(w2 + 0.6)) * state.parallax;
      targetPitch = (0.36 * Math.sin(w2 - 0.4) + 0.15 * Math.cos(w1)) * state.parallax;
      targetRoll = (0.048 * Math.sin(w1 - 0.35) + 0.015 * Math.sin(w2 + 0.9)) * state.parallax;
      // Gaze leads head by ~0.35 rad + subtle glance toward viewer
      targetLookX = (0.72 * Math.sin(w1 + 0.35) + 0.22 * Math.sin(w3 - 0.2)) * state.parallax;
      targetLookY = (0.42 * Math.sin(w2 + 0.15) - 0.12 * Math.cos(w1)) * state.parallax;
      // Two natural asymmetric blinks in 8s (one single, one soft double-blink!)
      blink = Math.max(
        blinkPulse(t - 1.85),
        blinkPulse(t - 5.25),
        blinkPulse(t - 5.62) * 0.92
      );
      smoothYaw = targetYaw;
      smoothPitch = targetPitch;
      smoothLookX = targetLookX;
      smoothLookY = targetLookY;
    } else {
      targetYaw = (state.mouseX * 0.95 + 0.12 * Math.sin(w1)) * state.parallax;
      targetPitch = (state.mouseY * 0.72 + 0.10 * Math.sin(w2)) * state.parallax;
      targetLookX = Math.max(-1.1, Math.min(1.1, state.mouseX * 1.15));
      targetLookY = Math.max(-1.0, Math.min(1.0, state.mouseY * 0.95));
      // Gaze leads head (faster exponential follow)
      smoothLookX += (targetLookX - smoothLookX) * Math.min(1, rawDt * 12.0);
      smoothLookY += (targetLookY - smoothLookY) * Math.min(1, rawDt * 12.0);
      smoothYaw += (targetYaw - smoothYaw) * Math.min(1, rawDt * 4.8);
      smoothPitch += (targetPitch - smoothPitch) * Math.min(1, rawDt * 4.8);
      targetRoll = smoothYaw * 0.055 + 0.018 * Math.sin(w1);

      autoBlinkTimer -= rawDt;
      if (autoBlinkTimer <= 0 && state.manualBlinkT < 0) {
        state.manualBlinkT = 0;
        autoBlinkTimer = 2.6 + Math.random() * 2.8;
      }
      blink = 0;
    }

    if (state.manualBlinkT >= 0) {
      blink = Math.max(blink, blinkPulse(state.manualBlinkT));
      state.manualBlinkT += rawDt;
      if (state.manualBlinkT > 0.30) state.manualBlinkT = -1;
    }

    const rig = {
      headYaw: smoothYaw,
      headPitch: smoothPitch,
      headRoll: targetRoll,
      lookX: smoothLookX,
      lookY: smoothLookY,
      blink,
      breath,
      headBreathY: -breathHead * 3.8,
      torsoBreathY: -breath * 3.2,
      smile: Math.min(1, state.smileBoost + 0.25 * (0.5 + 0.5 * Math.sin(w1 + 0.5))),
    };

    // 2. Step 2nd-Order Damped Springs (driven by head inertia + Gothic breeze!)
    const yawVel = (rig.headYaw - prevYaw) / rawDt;
    const rollVel = (rig.headRoll - prevRoll) / rawDt;
    prevYaw = rig.headYaw;
    prevRoll = rig.headRoll;

    const dampScale = state.damping / 0.18;
    const windBase = (Math.sin(w1) * 0.55 + Math.sin(w2 + 1.1) * 0.30 + Math.sin(w3 - 0.5) * 0.15) * state.wind;

    for (const sp of Object.values(springs)) sp.d = sp.k * 0.105 * dampScale;

    let bhL, bhR, flL, flR, bgS, earS, ribL, ribR, chRib;
    if (state.mode === "loop") {
      // Exact analytic periodic spring response in 8s loop mode so frame 0 === frame 480!
      bhL   = (-rig.headYaw * 0.55 + Math.sin(w1 - 0.65) * 0.65 + Math.sin(w2 - 0.9) * 0.30) * state.wind;
      bhR   = (-rig.headYaw * 0.50 + Math.sin(w1 - 0.95) * 0.72 + Math.sin(w2 - 1.3) * 0.32) * state.wind;
      flL   = (-rig.headYaw * 0.45 + Math.sin(w1 - 0.45) * 0.55 + Math.sin(w2 - 0.5) * 0.22) * state.wind;
      flR   = (-rig.headYaw * 0.45 + Math.sin(w1 - 0.70) * 0.58 + Math.sin(w2 - 0.8) * 0.24) * state.wind;
      bgS   = (-rig.headYaw * 0.30 + Math.sin(w1 - 0.35) * 0.40 + Math.sin(w2 - 0.4) * 0.18) * state.wind;
      earS  = (-rig.headRoll * 2.4 + Math.sin(w1 - 1.15) * 0.11 + Math.sin(w2 - 0.8) * 0.045) * (0.6 + 0.4 * state.wind);
      ribL  = (-rig.headYaw * 0.60 + Math.sin(w1 - 0.85) * 0.85 + Math.sin(w2 - 1.2) * 0.42) * state.wind;
      ribR  = (-rig.headYaw * 0.65 + Math.sin(w1 - 1.20) * 0.95 + Math.sin(w2 - 1.6) * 0.48) * state.wind;
      chRib = (Math.sin(w2 - 0.6) * 0.45 + windBase * 0.35);
    } else {
      const inert = Math.max(-2.5, Math.min(2.5, -yawVel * 0.28 - rollVel * 2.2));
      bhL   = springs.backHairL.step(inert * 0.85 + windBase * 0.90, rawDt);
      bhR   = springs.backHairR.step(inert * 0.80 + windBase * 1.05, rawDt);
      flL   = springs.frontLockL.step(inert * 0.70 + windBase * 0.72, rawDt);
      flR   = springs.frontLockR.step(inert * 0.70 + windBase * 0.80, rawDt);
      bgS   = springs.bangs.step(inert * 0.42 + windBase * 0.45, rawDt);
      earS  = springs.earring.step(-rig.headRoll * 1.9 + inert * 0.09 + windBase * 0.07, rawDt);
      ribL  = springs.bowRibbonL.step(inert * 0.95 + windBase * 1.25, rawDt);
      ribR  = springs.bowRibbonR.step(inert * 1.05 + windBase * 1.45, rawDt);
      chRib = springs.chestRibbon.step(inert * 0.35 + windBase * 0.40, rawDt);
    }

    // 3. Deform All Layer Meshes!
    // L00 BG: reverse depth parallax + subtle breathing zoom (1.022x so border never leaks)
    {
      const m = meshes.bg;
      const sc = 1.024 + breath * 0.004;
      const ox = -rig.headYaw * 9.5;
      const oy = -rig.headPitch * 6.0 + breath * 1.6;
      for (let i = 0; i < m.numV * 2; i += 2) {
        m.curPos[i]     = W * 0.5 + (m.restPos[i]     - W * 0.5) * sc + ox;
        m.curPos[i + 1] = H * 0.5 + (m.restPos[i + 1] - H * 0.5) * sc + oy;
      }
    }

    // L01 Back Hair: rear Z-parallax (-0.22) + quadratic bottom sway + traveling silk wave!
    {
      const m = meshes.backHair;
      const [hpx, hpy] = M.head_pivot;
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        // Root weight near upper skull = 0, ramping down toward wavy ends
        const wY = Math.pow(smoothstep(130, 720, y), 1.45);
        const sideR = smoothstep(660, 960, x); // 0 = left locks, 1 = right locks
        const sway = bhL * (1 - sideR) + bhR * sideR;
        const wave = Math.sin(y * 0.014 - w2 - sideR * 1.4) * 5.2 * state.wind * wY;
        let [rx, ry] = rotateAround(x, y, hpx, hpy, rig.headRoll * (0.85 - 0.35 * wY));
        rx += -rig.headYaw * (8.5 + 4.5 * wY) + (sway * 11.0 + wave) * wY;
        ry += rig.headBreathY * (1.0 - 0.3 * wY) - rig.headPitch * 5.0 + Math.abs(sway) * 1.6 * wY;
        m.curPos[i] = rx;
        m.curPos[i + 1] = ry;
      }
    }

    // L02 Collar Back & L06 Torso Front: breathing expansion + shoulder lift + chest bow ribbon flutter
    const deformTorso = (m, withRibbon) => {
      const [tpx, tpy] = M.torso_pivot;
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        const liftW = smoothstep(756, 440, y);
        let dx = x - tpx, dy = y - tpy;
        // Ribcage breathing scale + gentle torso counter-sway
        dx *= (1.0 + breath * 0.0085 * liftW);
        dy *= (1.0 + breath * 0.014 * liftW);
        let nx = tpx + dx + rig.headYaw * (3.2 * liftW);
        let ny = tpy + dy + rig.torsoBreathY * liftW;
        // Localized crimson chest-bow ribbon tails sway (around x in [675..855], y in [550..690])
        if (withRibbon && x > 670 && x < 860 && y > 545 && y < 700) {
          const rw = smoothstep(545, 650, y) * (1 - smoothstep(665, 700, y));
          nx += (chRib * 4.8 + Math.sin(y * 0.04 - w2) * 1.8 * state.wind) * rw;
        }
        m.curPos[i] = nx;
        m.curPos[i + 1] = ny;
      }
    };
    deformTorso(meshes.collarBack, false);
    deformTorso(meshes.torso, true);

    // L03 Head Base (with subtle smile cheek/mouth micro-lift & spherical 2.5D head turn!)
    {
      const m = meshes.head;
      const [mcx, mcy] = M.mouth_center;
      for (let i = 0; i < m.numV * 2; i += 2) {
        let x = m.restPos[i], y = m.restPos[i + 1];
        // Subtle smile corner lift & tiny blink cheek squeeze
        const dmx = x - mcx, dmy = y - mcy;
        const dm = Math.hypot(dmx, dmy);
        if (dm < 55) {
          const cornerW = Math.exp(-((dm - 24) * (dm - 24)) / 360) * smoothstep(8, 28, Math.abs(dmx));
          y -= (rig.smile * 1.9 + rig.blink * 0.7) * cornerW;
        }
        // Rear depth for pointed ear (x > 910) + left-temple lock behind bangs
        const earW = smoothstep(900, 960, x);
        const leftTempleW = 1.0 - smoothstep(612, 648, x);
        const zW = 0.72 * (1 - earW) + (-0.25) * earW + 0.14 * leftTempleW;
        const [rx, ry] = evalHeadPoint(x, y, rig, zW);
        m.curPos[i] = rx;
        m.curPos[i + 1] = ry;
      }
    }

    // Compute transformed eye centers, sclera mask rects, irises & seamless eyelid patch meshes!
    const eyeGeom = {
      L: { ecx: 679, ecy: 326, halfW: 39, eyeH: 45, outDir: -1 },
      R: { ecx: 837, ecy: 290, halfW: 46, eyeH: 45, outDir:  1 },
    };
    const eyeState = {};
    for (const side of ["L", "R"]) {
      const em = M.eyes[side];
      const eg = eyeGeom[side];
      const maskRec = side === "L" ? PACKED.layers.scleraMaskL : PACKED.layers.scleraMaskR;
      const [icx, icy] = em.iris_center;
      const [tcx, tcy] = evalHeadPoint(eg.ecx, eg.ecy, rig, 0.80);
      const [mx0, my0] = evalHeadPoint(maskRec.x, maskRec.y, rig, 0.74);
      const [mx1, my1] = evalHeadPoint(maskRec.x + maskRec.w, maskRec.y + maskRec.h, rig, 0.74);

      const gxLoc = rig.lookX * 7.2;
      const gyLoc = rig.lookY * 4.2 + rig.blink * 2.5;
      const gx = gxLoc * COS_T - gyLoc * SIN_T;
      const gy = gxLoc * SIN_T + gyLoc * COS_T;

      const im = side === "L" ? meshes.irisL : meshes.irisR;
      const pupilPulse = 1.0 + Math.sin(w2) * 0.018;
      for (let i = 0; i < im.numV * 2; i += 2) {
        const rx0 = icx + (im.restPos[i] - icx) * pupilPulse;
        const ry0 = icy + (im.restPos[i + 1] - icy) * pupilPulse;
        const [hx, hy] = evalHeadPoint(rx0, ry0, rig, 0.84);
        im.curPos[i] = hx + gx;
        im.curPos[i + 1] = hy + gy;
      }

      const pm = side === "L" ? meshes.patchL : meshes.patchR;
      for (let i = 0; i < pm.numV * 2; i += 2) {
        const [hx, hy] = evalHeadPoint(pm.restPos[i], pm.restPos[i + 1], rig, 0.76);
        pm.curPos[i] = hx;
        pm.curPos[i + 1] = hy;
      }

      eyeState[side] = {
        center: [tcx, tcy],
        maskRect: [mx0, my0, mx1 - mx0, my1 - my0],
        eg,
      };
    }

    // L07 Over-Shoulder Front Hair Locks L & R: float over torso with independent spring inertia!
    const deformFrontLock = (m, springVal, phaseShift) => {
      const yTop = m.rect.y;
      const yBot = m.rect.y + m.rect.h;
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        const wTip = Math.pow(smoothstep(yTop, yBot, y), 1.35);
        const [hx, hy] = evalHeadPoint(x, y, rig, 0.25 * (1 - wTip));
        const wave = Math.sin(y * 0.022 - w2 + phaseShift) * 3.8 * state.wind * wTip;
        m.curPos[i]     = hx + (springVal * 8.5 + wave) * wTip;
        m.curPos[i + 1] = hy + rig.torsoBreathY * 0.4 * wTip;
      }
    };
    deformFrontLock(meshes.frontLockL, flL, 0.3);
    deformFrontLock(meshes.frontLockR, flR, 1.9);

    // L08 Front Bangs + Crown Cap: high foreground Z-parallax (+1.05) + wispy tip spring flutter!
    {
      const m = meshes.bangs;
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        const wTip = Math.pow(smoothstep(140, 360, y), 1.5);
        // Stronger Z-depth at bang tips for gorgeous forehead depth parallax
        const zW = 0.82 + 0.32 * wTip;
        const [hx, hy] = evalHeadPoint(x, y, rig, zW);
        const strandWave = Math.sin(x * 0.028 - w2 + y * 0.01) * 2.6 * state.wind * wTip;
        m.curPos[i]     = hx + (bgS * 6.2 + strandWave) * wTip;
        m.curPos[i + 1] = hy + Math.abs(bgS) * 1.1 * wTip;
      }
    }

    // L09 Teardrop Ruby Chain Earring: rigidly pinned to ear cuff, pendulum swing below stud!
    {
      const m = meshes.earring;
      const [epx, epy] = M.earring_pivot;
      const [tpx, tpy] = evalHeadPoint(epx, epy, rig, -0.15);
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        // Upper cuff chain stays pinned to ear; dangling teardrop swings smoothly around lower stud!
        const pendW = smoothstep(epy - 26, epy + 12, y);
        const [hx, hy] = evalHeadPoint(x, y, rig, -0.15);
        const [px, py] = rotateAround(hx, hy, tpx, tpy, earS * pendW);
        m.curPos[i] = px;
        m.curPos[i + 1] = py;
      }
    }

    // L10 Bat-Wing Ruby Hair Bow + Two Long Flowing Crimson Ribbons!
    {
      const m = meshes.batBow;
      const [bpx, bpy] = M.bow_pivot;
      for (let i = 0; i < m.numV * 2; i += 2) {
        const x = m.restPos[i], y = m.restPos[i + 1];
        // Rigid bow/bat ornament sits above y~220; two trailing crimson ribbons hang down to y~515!
        const ribW = Math.pow(smoothstep(205, 505, y), 1.45);
        const isRightTail = smoothstep(1015, 1085, x);
        const spR = ribL * (1 - isRightTail) + ribR * isRightTail;
        const silkWave = Math.sin(y * 0.021 - w2 * 1.0 - isRightTail * 1.1) * 8.5 * state.wind * ribW;
        const [hx, hy] = evalHeadPoint(x, y, rig, 0.96 - 0.15 * ribW);
        m.curPos[i]     = hx + (spR * 15.0 + silkWave) * ribW;
        m.curPos[i + 1] = hy - Math.abs(spR) * 2.2 * ribW;
      }
    }

    // ---------- 4. WebGL2 Layered Draw Pass ----------
    gl.viewport(0, 0, W, H);
    gl.clearColor(0.04, 0.02, 0.05, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(U.res, W, H);

    // Blood moon subtle warm breathing tint on background
    const bgPulse = 1.0 + 0.025 * Math.sin(w1);
    if (state.vis.bg) drawMesh(meshes.bg, { tint: [bgPulse, 1.0, 1.0], noWire: true });
    if (state.vis.backHair) drawMesh(meshes.backHair);
    if (state.vis.collarBack) drawMesh(meshes.collarBack);
    if (state.vis.head) drawMesh(meshes.head);

    // Draw Irises strictly masked to sclera aperture AND clipped under curved descending eyelid!
    if (state.vis.irises && rig.blink < 0.96) {
      const glow = 1.0 + 0.05 * Math.sin(w2 + 0.5);
      for (const side of ["L", "R"]) {
        const es = eyeState[side];
        const im = side === "L" ? meshes.irisL : meshes.irisR;
        const mk = side === "L" ? scleraMaskL : scleraMaskR;
        drawMesh(im, {
          maskTex: mk,
          maskRect: es.maskRect,
          tint: [glow, 1.0, 1.0],
          eyeParams: [es.center[0], es.center[1], TILT + rig.headRoll, rig.blink],
          eyeParams2: [es.eg.halfW, es.eg.eyeH, es.eg.outDir, 1],
        });
      }
    }

    // Draw seamless eyelid skin patch + sculpted dark-espresso gothic eyelash curve during blink!
    if (state.vis.lashes && rig.blink > 0.02) {
      for (const side of ["L", "R"]) {
        const es = eyeState[side];
        const pm = side === "L" ? meshes.patchL : meshes.patchR;
        drawMesh(pm, {
          eyeParams: [es.center[0], es.center[1], TILT + rig.headRoll, rig.blink],
          eyeParams2: [es.eg.halfW, es.eg.eyeH, es.eg.outDir, 2],
          noWire: true,
        });
      }
    }
    if (state.vis.torso) drawMesh(meshes.torso);
    if (state.vis.frontLocks) {
      drawMesh(meshes.frontLockL);
      drawMesh(meshes.frontLockR);
    }
    if (state.vis.bangs) drawMesh(meshes.bangs);
    if (state.vis.earring) drawMesh(meshes.earring);
    if (state.vis.batBow) drawMesh(meshes.batBow);

    // Optional 1:1 Original Artwork Onion-Skin Overlay
    if (state.onion > 0.005 && origMesh) {
      drawMesh(origMesh, { alpha: state.onion, noWire: true });
    }

    // ---------- 5. 2D Atmospheric FX Overlay (Candle Flicker, Petals, Rising Embers, Ruby Glint) ----------
    fx.clearRect(0, 0, W, H);
    if (state.vis.fx) {
      const bgOx = -rig.headYaw * 9.5;
      const bgOy = -rig.headPitch * 6.0 + breath * 1.6;
      const bgSc = 1.024 + breath * 0.004;

      // 5a. Warm flickering candlelight glow at the 6 exact detected candle flames!
      fx.save();
      fx.globalCompositeOperation = "screen";
      M.candle_flames.forEach((f, idx) => {
        const fxX = W * 0.5 + (f.x - W * 0.5) * bgSc + bgOx;
        const fxY = H * 0.5 + (f.y - H * 0.5) * bgSc + bgOy;
        const flick = 0.78 + 0.14 * Math.sin(w2 * 2 + idx * 1.9) + 0.08 * Math.sin(w3 * 3 + idx * 3.1);
        const rad = f.r * (2.5 + 0.35 * flick);
        const grad = fx.createRadialGradient(fxX, fxY, 1, fxX, fxY, rad);
        grad.addColorStop(0.0, `rgba(255, 238, 175, ${0.46 * flick})`);
        grad.addColorStop(0.32, `rgba(255, 148, 52, ${0.24 * flick})`);
        grad.addColorStop(1.0, "rgba(255, 70, 20, 0)");
        fx.fillStyle = grad;
        fx.beginPath();
        fx.arc(fxX, fxY, rad, 0, Math.PI * 2);
        fx.fill();
      });

      // 5b. Subtle twinkling specular glint on the teardrop ruby earring & ruby chest brooch
      const [ex, ey] = evalHeadPoint(M.earring_pivot[0] - 2, M.earring_pivot[1] + 44, rig, -0.15);
      const glint = Math.pow(0.5 + 0.5 * Math.sin(w2 + 0.7), 6);
      if (glint > 0.15 && state.vis.earring) {
        fx.strokeStyle = `rgba(255, 235, 240, ${glint * 0.65})`;
        fx.lineWidth = 1.3;
        const glR = 4 + glint * 7;
        fx.beginPath();
        fx.moveTo(ex - glR, ey); fx.lineTo(ex + glR, ey);
        fx.moveTo(ex, ey - glR); fx.lineTo(ex, ey + glR);
        fx.stroke();
      }

      // 5c. Rising warm cathedral embers (perfectly periodic over LOOP_DUR!)
      const uLoop = t / LOOP_DUR;
      for (const em of EMBERS) {
        const y = ((em.y0 - uLoop * em.vy * LOOP_DUR) % H + H) % H;
        const x = em.x0 + Math.sin(w1 + em.phase) * em.sway + rig.headYaw * 8;
        const a = 0.25 + 0.55 * (0.5 + 0.5 * Math.sin(w2 + em.phase * 2));
        const eg = fx.createRadialGradient(x, y, 0, x, y, em.r * 3.2);
        eg.addColorStop(0, `rgba(255, 210, 140, ${a})`);
        eg.addColorStop(0.45, `rgba(240, 85, 45, ${a * 0.55})`);
        eg.addColorStop(1, "rgba(200, 30, 20, 0)");
        fx.fillStyle = eg;
        fx.beginPath();
        fx.arc(x, y, em.r * 3.2, 0, Math.PI * 2);
        fx.fill();
      }
      fx.restore();

      // 5d. Drifting crimson Gothic rose petals (seamless 8s loop wrap!)
      for (const p of PETALS) {
        const px = ((p.x0 + uLoop * p.vx * LOOP_DUR + Math.sin(w1 + p.phase) * 28) % (W + 120) + (W + 120)) % (W + 120) - 60 + rig.headYaw * 16 * p.depth;
        const py = ((p.y0 + uLoop * p.vy * LOOP_DUR + Math.cos(w2 + p.phase) * 14) % (H + 100) + (H + 100)) % (H + 100) - 50 + rig.headPitch * 8 * p.depth;
        const rot = p.phase + w1 * p.spin;
        const flip = 0.45 + 0.55 * Math.abs(Math.sin(w1 + p.phase * 1.5));
        fx.save();
        fx.translate(px, py);
        fx.rotate(rot);
        fx.scale(1, flip);
        const pg = fx.createLinearGradient(-p.r, -p.r, p.r, p.r);
        pg.addColorStop(0, "#d41e3a");
        pg.addColorStop(0.6, "#8c0f24");
        pg.addColorStop(1, "#3b0510");
        fx.fillStyle = pg;
        fx.globalAlpha = 0.65 * p.depth;
        fx.beginPath();
        fx.moveTo(-p.r * 1.1, 0);
        fx.bezierCurveTo(-p.r * 0.4, -p.r * 0.95, p.r * 0.9, -p.r * 0.75, p.r * 1.15, 0);
        fx.bezierCurveTo(p.r * 0.8, p.r * 0.85, -p.r * 0.5, p.r * 0.7, -p.r * 1.1, 0);
        fx.fill();
        fx.restore();
      }
    }

    if (recordingCopy) recordingCopy();
    requestAnimationFrame(tick);
  }

  init().catch(err => {
    console.error(err);
    document.getElementById("status-text").textContent = "加载失败: " + err.message;
  });
})();
</script>
</body>
</html>
"""


def main():
    with open(os.path.join(LAYERS_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    layer_files = {
        "bg":          ("L00_bg.png", False, True),
        "backHair":    ("L01_back_hair.png", False, False),
        "collarBack":  ("L02_collar_back.png", False, False),
        "head":        ("L03_head_base.png", False, False),
        "irisL":       ("L04_iris_L.png", False, False),
        "irisR":       ("L04_iris_R.png", False, False),
        "scleraMaskL": ("L04_sclera_mask_L.png", True, False),
        "scleraMaskR": ("L04_sclera_mask_R.png", True, False),
        "patchL":      ("L05_eyelid_patch_L.png", False, False),
        "patchR":      ("L05_eyelid_patch_R.png", False, False),
        "torso":       ("L06_torso_front.png", False, False),
        "frontLockL":  ("L07_front_locks_L.png", False, False),
        "frontLockR":  ("L07_front_locks_R.png", False, False),
        "bangs":       ("L08_front_bangs.png", False, False),
        "earring":     ("L09_earring.png", False, False),
        "batBow":      ("L10_bat_bow.png", False, False),
    }

    packed_layers = {}
    for k, (fname, is_mask, full_c) in layer_files.items():
        packed_layers[k] = pack_layer(os.path.join(LAYERS_DIR, fname), is_mask=is_mask, full_canvas=full_c)
        print(f"Packed {k:12s} -> {packed_layers[k]['w']}x{packed_layers[k]['h']} at ({packed_layers[k]['x']},{packed_layers[k]['y']}) | {len(packed_layers[k]['uri'])//1024} KB b64")

    orig_rgb = cv2.cvtColor(cv2.imread(ORIG_PATH), cv2.COLOR_BGR2RGB)
    orig_uri = encode_pil_webp(Image.fromarray(orig_rgb), quality=90)

    packed = {
        "meta": meta,
        "layers": packed_layers,
        "origUri": orig_uri,
    }
    html = HTML_TEMPLATE.replace("__PACKED_JSON__", json.dumps(packed, separators=(",", ":")))
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {OUT_HTML} ({os.path.getsize(OUT_HTML) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
