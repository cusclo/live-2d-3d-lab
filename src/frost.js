import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
const $ = (id) => document.getElementById(id),
  icon = (d) => '<svg viewBox="0 0 24 24"><path d="' + d + '"/></svg>';
for (let [id, d] of Object.entries({
  open: 'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',
  reset: 'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
  side: 'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10',
  spin: 'M8 16C-2 15 0 7 12 7s14 8 2 9m3-4-4 4 4 4',
  dark: 'M20 15A9 9 0 0 1 9 3a9 9 0 1 0 11 12Z',
  start: 'M5 5v14M19 5 8 12l11 7Z',
  loop: 'M3 11V9q0-3 3-3h14l-3-3m3 3-3 3M21 13v2q0 3-3 3H4l3-3m-3 3 3 3',
  full: 'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',
}))
  $(id).insertAdjacentHTML('afterbegin', icon(d));
window.onerror = () => {
  $('msg').hidden = false;
  $('msg').textContent = '渲染失败，请使用开启硬件加速的新版 Chrome。';
};
const r = new T.WebGLRenderer({
    canvas: document.querySelector('canvas'),
    antialias: true,
    alpha: true,
  }),
  s = new T.Scene(),
  c = new T.PerspectiveCamera(32, 1, 0.005, 200),
  o = new OrbitControls(c, r.domElement);
r.setPixelRatio(Math.min(devicePixelRatio, 1.6));
s.environment = new T.PMREMGenerator(r).fromScene(
  new RoomEnvironment(),
  0.04,
).texture;
s.environmentIntensity = 0.6;
let key = new T.DirectionalLight(0xfffaff, 1.06);
key.position.set(3, 5, 4);
s.add(key, new T.HemisphereLight(0xffffff, 0xc1d7ff, 0.55));
let floor = new T.Group();
s.add(floor);
for (let a of [0.83, 0.85, 1.08]) {
  let ring = new T.Mesh(
    new T.RingGeometry(a, a + 0.003, 160),
    new T.MeshBasicMaterial({
      color: 0x739dce,
      transparent: true,
      opacity: 0.45,
      side: T.DoubleSide,
    }),
  );
  ring.rotation.x = -Math.PI / 2;
  floor.add(ring);
}
let cv = document.createElement('canvas');
cv.width = cv.height = 256;
let ctx = cv.getContext('2d'),
  g = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
g.addColorStop(0, '#1e416c70');
g.addColorStop(1, '#21437000');
ctx.fillStyle = g;
ctx.fillRect(0, 0, 256, 256);
let shadow = new T.Mesh(
  new T.PlaneGeometry(1.65, 1),
  new T.MeshBasicMaterial({
    map: new T.CanvasTexture(cv),
    transparent: true,
    depthWrite: false,
  }),
);
shadow.rotation.x = -Math.PI / 2;
floor.add(shadow);
let wide = false,
  hips,
  root,
  mix,
  clips = [],
  duration = 1,
  t = 0,
  playing = false,
  repeat = true,
  width = 1,
  action;
function home(side = false) {
  let dist = wide
    ? Math.max(10, 6.8 / c.aspect)
    : Math.max(5.22, (width * 2.18) / c.aspect);
  o.target.set(0, wide ? 1.88 : 0.91, 0);
  c.position.set(side ? dist : 0, wide ? 2.55 : 1.48, side ? 0 : dist);
  o.update();
}
function resize() {
  r.setSize(innerWidth, innerHeight);
  c.aspect = innerWidth / innerHeight;
  c.setViewOffset(
    innerWidth,
    innerHeight,
    0,
    Math.min(30, innerHeight * 0.045),
    innerWidth,
    innerHeight,
  );
  home();
}
$('wide').onclick = () => {
  if (!hips) return;
  wide = $('wide').classList.toggle('on');
  root.position.set(0, 0, 0);
  floor.position.set(0, 0, 0);
  shadow.position.set(0, 0, 0);
  seek(t);
  home();
};
window.onresize = resize;
resize();
$('side').onclick = () => home(true);
$('reset').onclick = () => home();
$('spin').onclick = () => (o.autoRotate = $('spin').classList.toggle('on'));
$('dark').onclick = () => document.body.classList.toggle('dark');
$('full').onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen();
$('loop').onclick = () => (repeat = $('loop').classList.toggle('on'));
function play(v) {
  playing = v;
  $('play').innerHTML = icon(v ? 'M8 5v14M16 5v14' : 'M6 4v16l14-8Z');
}
function seek(v) {
  t = Math.min(duration, Math.max(0, v));
  $('seek').value = t;
  $('time').textContent = t.toFixed(2) + ' / ' + duration.toFixed(2) + 's';
  if (action) {
    action.time = t;
    mix.update(0);
    if (hips && wide)
      shadow.position.set(hips.position.x * 1.65, 0, hips.position.z * 1.65);
    if (hips && !wide) {
      root.position.set(-hips.position.x * 1.65, 0, -hips.position.z * 1.65);
      floor.position.copy(root.position);
      shadow.position.set(-root.position.x, 0, -root.position.z);
    }
  } else if (root) root.rotation.y = (t * Math.PI * 2) / duration;
}
function begin() {
  mix.stopAllAction();
  let clip = clips[$('clip').selectedIndex];
  action = clip ? mix.clipAction(clip).play() : null;
  if (action) {
    action.paused = true;
    action.setLoop(T.LoopOnce, 1);
    action.clampWhenFinished = true;
  }
  duration = clip?.duration || 12;
  $('seek').max = duration;
  seek(0);
  play(true);
}
$('clip').onchange = begin;
$('play').onclick = () => {
  if (t >= duration) seek(0);
  play(!playing);
};
$('start').onclick = () => seek(0);
$('seek').oninput = (e) => {
  play(false);
  seek(+e.target.value);
};
window.onkeydown = (e) => {
  if (!root || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    $('play').click();
  }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    play(false);
    seek(t + (e.key === 'ArrowLeft' ? -1 : 1) / 60);
  }
};
let last = 0;
r.setAnimationLoop((now) => {
  let dt = Math.min(0.5, (now - last) / 1000);
  last = now;
  if (playing) {
    let v = t + dt * parseFloat($('rate').value);
    if (v >= duration && !repeat) play(false);
    seek(repeat ? v % duration : v);
  }
  o.update(dt);
  r.render(s, c);
});
async function load(files) {
  $('open').disabled = true;
  let urls = new Map(),
    msg = $('msg');
  msg.hidden = false;
  msg.textContent = '正在载入模型…';
  try {
    let f = files?.find((f) => /\.(glb|gltf)$/i.test(f.name)),
      manager = new T.LoadingManager();
    if (files && !f) throw Error();
    for (let x of files || []) urls.set(x.name, URL.createObjectURL(x));
    manager.setURLModifier((u) => {
      if (/^(blob|data):/.test(u)) return u;
      let url = urls.get(decodeURIComponent(u.split('/').pop()));
      if (!url) throw Error();
      return url;
    });
    let bytes;
    if (f) bytes = await f.arrayBuffer();
    else {
      msg.textContent = '正在下载模型 · 54.9 MB';
      const response = await fetch('./assets/3d/Frost-Arc-IV.glb');
      if (!response.ok) throw Error('HTTP ' + response.status);
      bytes = await response.arrayBuffer();
      msg.textContent = '正在解析模型…';
    }
    let gl = await new GLTFLoader(manager)
      .setMeshoptDecoder(MeshoptDecoder)
      .parseAsync(bytes, '');
    let obj = gl.scene,
      box = new T.Box3().setFromObject(obj),
      size = box.getSize(new T.Vector3()),
      center = box.getCenter(new T.Vector3());
    if (box.isEmpty()) throw Error();
    if (root) {
      s.remove(root);
      root.traverse((n) => {
        n.geometry?.dispose();
        for (let m of [n.material].flat())
          if (m) {
            Object.values(m).forEach((v) => v?.isTexture && v.dispose());
            m.dispose();
          }
      });
    }
    root = new T.Group();
    let pivot = new T.Group();
    pivot.add(obj);
    root.add(pivot);
    s.add(root);
    let scale = f ? 1.8 / Math.max(...size.toArray()) : 1.65;
    pivot.scale.setScalar(scale);
    if (f) pivot.position.copy(center).multiplyScalar(-scale);
    pivot.position.y += 0.9;
    if (!f) pivot.position.y = 0;
    width = f ? Math.max(size.x, size.z) * scale : 1.94;
    floor.position.y = f ? 0.9 - (size.y * scale) / 2 : 0;
    obj.traverse((n) => {
      if (n.isSkinnedMesh) n.frustumCulled = false;
    });
    wide = false;
    $('wide').hidden = !!f;
    $('wide').classList.remove('on');
    shadow.position.set(0, 0, 0);
    floor.position.x = floor.position.z = 0;
    hips = f ? null : obj.getObjectByName('Hips');
    mix = new T.AnimationMixer(obj);
    clips = gl.animations;
    $('clip').replaceChildren(
      ...clips.map((a, i) => new Option(a.name || '动画 ' + (i + 1), i)),
    );
    $('clip').hidden = clips.length < 2;
    $('name').textContent = f ? f.name.replace(/\.[^.]+$/, '') : 'Frost Arc IV';
    $('info').textContent =
      (f ? f.name.split('.').pop().toUpperCase() : 'GLB') +
      '　 /　' +
      (clips.length ? clips.length + ' 段动画' : '自动旋转') +
      '　 /　' +
      (bytes.byteLength / 1048576).toFixed(1) +
      ' MB';
    home();
    begin();
    msg.hidden = true;
  } catch (e) {
    console.error(e);
    msg.textContent = !files
      ? '模型载入失败，请刷新页面重试。'
      : '无法打开模型，请检查格式并同时选择贴图和 .bin 文件。';
    msg.onclick = () => (msg.hidden = true);
  } finally {
    $('open').disabled = false;
    urls.forEach((u) => URL.revokeObjectURL(u));
  }
}
$('open').onclick = () => $('files').click();
$('files').onchange = (e) => {
  load([...e.target.files]);
  e.target.value = '';
};
window.ondragover = (e) => e.preventDefault();
window.ondrop = (e) => {
  e.preventDefault();
  if (!$('open').disabled) load([...e.dataTransfer.files]);
};
load();
