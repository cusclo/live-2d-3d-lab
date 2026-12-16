# Live Lab · Starry 星夜咏叹调

打开首页可以直接操控 Starry 的 3D 舞台。顶部的 Live2D 入口收录三个独立的 2D 工作台。原来的四个页面地址仍然可用。

## 3D 舞台

- 点击「观看演出」播放 22 秒实时运镜。也可通过「镜头」面板开始。按 Esc、点击退出或拖动角色可结束演出。
- 拖动环绕，滚轮缩放。按住 Shift 或使用右键拖动来调整高度。手机支持单指旋转和双指缩放、平移。双击或按 R 恢复主镜头。
- 点击角色的脸会眨眼。在「摘星」动作下，点击掌心星盘会触发星光。音乐默认关闭，点音符开启。
- 右侧可切换镜头、表情、场景、材质及参数。「模型」中可查看骨骼、白模、线框与四幅原画。原画面板可以拖动标题栏。
- 按 H 隐藏或显示界面。拍照导出当前画布的 PNG，照片中不含操作栏。

### 本地运行

在仓库根目录执行 `python3 -m http.server 8765 --bind 127.0.0.1`，打开 <http://127.0.0.1:8765/>。需要支持 WebGL 2 的浏览器。Pages 使用随仓库提供的 Three.js 和相对路径，无需部署构建工具。

独立 HTML 导出可选。安装打包工具后执行以下命令，生成的 `Starry.html` 包含三个 2D 工作台，可以直接打开。

```sh
npm install --no-save --package-lock=false esbuild@0.28.2
node tools/standalone.mjs Starry.html
```

### 角色与资源

- `blender_char/pack_nocturne.py` 使用 Python 3 标准库，从原始 `starry_blender_rigged.glb` 提取骨架、身体与基础服装。若 Blender 导出文件更新，在仓库根目录执行 `python3 blender_char/pack_nocturne.py`。页面使用生成的 `assets/3d/nocturne.glb`。
- `src/nocturne/portrait.js`、`coiffure.js` 和 `costume.js` 在运行时生成头部、发束、四层裙摆与饰物。眼睛、口型与腮红由曲面着色器绘制。单独打开 GLB 只会看到基础部分。
- `refine.js` 对手臂、手掌、颈部、袖子和部分服装的曲面插值，并同步更新骨骼权重。粗指针设备使用较少的发束采样，角色网格合计约 58 万个三角面，桌面约 75 万，含默认隐藏部件。
- `motion.js` 驱动关节、眼神与表情。`shading.js` 处理光影和材质。`celestial.js` 负责星盘、星尘与舞台。`tour.js` 定义运镜关键帧。
- 远景 `assets/3d/nocturne.webp` 为生成式插画。星盘、粒子、光影与人物在浏览器实时渲染。角色运动使用骨骼、弹簧与程序化形变，复杂姿势的衣发可能局部相交。
- `index.html` 与 `starry_3d_studio.html` 使用同一套入口模块。三个 2D 单文件继续独立运行。

## Starry Gothic Live2D 2.5D Studio (v5 Anatomy)

基于「原画自动注册布局（P0） + 局部解剖拆层与手绘触手展开（P1–P5） + WebGL2 二次元动画引擎（P6）」打造的离线单文件 2.5D Live2D 角色工作台。

## GitHub Pages 路径

- 工作台导航：<https://cusclo.github.io/live-2d-3d-lab/>
- 2D Starry Gothic：<https://cusclo.github.io/live-2d-3d-lab/starry_live2d_real.html>
- 2D Crimson Moon Vampire：<https://cusclo.github.io/live-2d-3d-lab/vampire_live2d_real.html>
- 2D Sakura：<https://cusclo.github.io/live-2d-3d-lab/sakura_live2d_real.html>
- 3D Starry 星夜咏叹调：<https://cusclo.github.io/live-2d-3d-lab/starry_3d_studio.html>

> 3D 页面所需 Three.js 已随仓库本地化至 `vendor/three/`，页面通过 importmap 引用，无需外网 CDN。

## 快速开始

### 1. 直接体验（零依赖离线单文件）
双击或用浏览器打开：
- [`starry_live2d_real.html`](./starry_live2d_real.html)（**1.44 MB**，内置全部 55 张高清透明 RGBA WebP 切片与原画注册元数据，零外部 CDN 依赖）

或使用本地静态服务器预览：
```bash
.venv/bin/python -m http.server 8765 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8765/starry_live2d_real.html
```

### 2. 重新执行原画注册、CV 切片与打包
```bash
.venv/bin/python build_live2d.py \
  --body assets/raw/body_3x3.png \
  --face assets/raw/face_3x3.png \
  --ref assets/raw/ref_3panel.png \
  --full assets/raw/character_full.png \
  --template src/studio_template.html \
  --out starry_live2d_real.html \
  --format webp
```
> 全部无损 PNG 切片、暗色棋盘格总览图 `assets/slices/atlas_preview.png` 以及原画叠加差异热力图 `assets/slices/layout_diff.png` 同步导出至 `assets/slices/`。

## 核心技术特性 (v5 Anatomy)

- **P0 原画自动注册 (`register_parts_to_reference`)**：利用 OpenCV 多尺度 Masked `TM_CCOEFF_NORMED`（RGB + Sobel 梯度）将全部 3×3 拆分层自动对齐至 `character_full.png` 统一解剖坐标系，导出 `_meta.layout` 与 `_meta.anatomy` 并生成 `layout_diff.png` 轮廓质检图；顶部「原画叠加」按钮支持 1:1 洋葱皮对比。
- **P1 颈部、锁骨、颈环与泡泡袖解剖拆层**：沿下颌描边自动拆分 `headBase`（脸+耳+下颌）、`neckBase`（独立脖颈，随转头 30% 跟随）、`chinShadow`（二次元硬边下巴投影 `#c9a0b4`）；从上衣拆分独立 `choker`（压在脖颈之上）与 `sleeveL/R`（压在手臂肩峰之上）；从原画直接采样真实手绘 `chestSkin`（保留真实锁骨与胸口光影）。
- **P2 三段手臂 FK 链**：自动检测手臂切片盂肱肩关节、手肘与蕾丝手腕位置，双手自然轻压在星空长裙前层并投射 Stencil 接触阴影，带 80–120ms 滞后跟随摆动与呼吸抬肩。
- **P3 头颅体积、±18° 球面分层转头与二次元厚刘海**：修复 `backHair` 高光误抠黑洞与 `frontBangs`/`sideLockL/R` 封闭白圈，启用 `twinTails` 饱满颅顶；采用五官 `1.00` / 刘海 `1.15` / 脸廓 `0.55`（远侧压缩 12%、近侧拉伸 6% + 下颌偏移）/ 鬓发 `0.30` / 后发 `-0.35` 球面分层转头；以统一主刘海 + 深色厚度背衬 `bangsBack` + 硬边额影 + 天使环高光 + 3 组发梢独立弹簧实现自然立体感。
- **P4 忠于原画长钟形裙与 Contrapposto 站姿**：左右腿靴互换实现 ~10° 自然外八，左支撑腿 2-DOF IK 锁地（中立 `Foot Lift: 0.0px`）、右放松腿微屈膝承重分配，配合 `0.25H` 裙摆 AO 带、双层接触影与地面倒影。
- **P5 G² 曲率连续 RMF 触手 + 手绘展开贴图**：通过距离变换中轴线将手绘 `tentacleL.png` 用 `cv2.remap` 展开为 `1024×160` 真实手绘带状纹理；缠腿段紧贴 64 行腿廓，自由段经 `smootherstep` 曲率积分平滑过渡至向外向上对数螺旋卷梢，并以双反射旋转最小化标架（RMF）彻底消除扭转翻面；背后触手采用 7 骨行波 FFD 摆动。
- **P6 二次元待机表演**：3.6s 呼吸周期（胸腔 +1.2%、肩 +1px、头滞后 0.15s）、离散眨眼状态机（含 22% 偶发双眨）、视线抢先头部 ~100ms 预备追踪及 Lissajous 8 字微动。

---

## 独立路线：NB3 同画布逐层 Live2D 管线（Crimson Moon Vampire）

与 3D 路线及 3×3 拆件表路线相互独立，采用「Nano Banana (`nb3`) 同画布 `1344×756` 绿幕逐层拆图 → 数学闭式去绿反混合与眼部解剖拆层 → WebGL2 实时工作台 + 1080p/60fps 无缝循环 MP4」纯 2D 管线：

- **离线单文件 WebGL2 交互工作台**：[`vampire_live2d_real.html`](./vampire_live2d_real.html)（`0.99 MB`，13 层独立 RGBA 内嵌 WebP，支持 8s 无缝循环、鼠标追踪、手动眨眼、13 层显隐检视、网格线框与 WebM 录制）
- **8 秒 1080p/60fps 无缝循环 MP4**：[`assets/nb3_test/vampire_live2d_8s_1080p60.mp4`](./assets/nb3_test/vampire_live2d_8s_1080p60.mp4)
- **可复现管线脚本**：
  ```bash
  .venv/bin/python extract_vampire_layers.py   # 同画布闭式去绿抠图、眼部/领口拆层与对齐质检
  .venv/bin/python build_vampire_studio.py     # 打包单文件离线 WebGL2 工作台 vampire_live2d_real.html
  .venv/bin/python render_vampire_mp4.py       # 渲染 8s 1080p/60fps 无缝循环 MP4 与关键帧质检图
  ```
