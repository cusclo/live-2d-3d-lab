import { asset } from './assets.js';
import * as T from 'three';
import { makeCharacter } from './character.js';
import { makeStage } from './celestial.js';
import { $, controls } from './interface.js';
import { musicBox } from './music.js';
import { tour, duration } from './tour.js';
import { lens } from './lens.js';

const adjustments={yaw:0,pitch:0,roll:0,line:.92,wind:1,angle:-27};
const s={...adjustments,pose:'star',expr:'smile',stage:0,mode:0,shot:'hero',orbit:false,rate:.32,
  auto:true,track:true,extra:false,bones:false,hd:true,music:false,reference:false,ref:0,
  hidden:false,paused:matchMedia('(prefers-reduced-motion: reduce)').matches};
let notification;
function notify(msg){
  $('notice').textContent=msg;
  $('notice').classList.add('on');
  clearTimeout(notification);
  notification=setTimeout(()=>$('notice').classList.remove('on'),2100);
}
function error(err) {
  console.error(err);
  clearTimeout(window.stageTimeout);
  $('boot').hidden=false;
  $('boot').classList.add('delayed','fallback');
  const still=new Image();
  still.alt='Starry 3D 舞台实机画面';
  still.src=asset('assets/pages/starry-3d.jpg');
  $('boot').prepend(still);
  $('message').textContent='舞台加载失败。请确认浏览器已启用 WebGL 2 并刷新，或先体验 Live2D。';
}
async function run(){
  const mobile=matchMedia('(pointer: coarse)').matches;
  const r=new T.WebGLRenderer({alpha:false,antialias:true,powerPreference:'high-performance'});
  r.debug.onShaderError=(gl,program,vs,fs)=>{
    throw new Error(gl.getShaderInfoLog(vs)+gl.getShaderInfoLog(fs)+gl.getProgramInfoLog(program));
  };
  const canvas=r.domElement;
  canvas.setAttribute('aria-label','拖动旋转，滚轮或双指缩放，右键拖动调整高度。点击星盘或角色互动。');
  $('stage').appendChild(canvas);
  const scene=new T.Scene();
  const [stage,character]=await Promise.all([makeStage(scene),makeCharacter(r,mobile)]);
  scene.add(character.root);
  const helper=new T.SkeletonHelper(character.root);
  helper.material.depthTest=false;helper.material.transparent=true;
  helper.visible=false;helper.renderOrder=9;
  scene.add(helper);
  const music=musicBox();
  const u=character.u;
  const mouse=new T.Vector2(),local=new T.Vector3();
  const ui=controls(s,dispatch);
  let t=0, prev=0, pulse=-4, cheer=-3, capture=false, redrawUntil=0;
  let played=0;
  function endTour(){
    s.touring=false;
    document.body.classList.remove('touring');
    rig.frame();
    ui.sync();wake();
  }
  const rig=lens(canvas,s,()=>{ui.sync();wake();},tap,track);
  const {eye}=rig;
  for(const event of ['pointerdown','wheel'])canvas.addEventListener(event,()=>{
    if(s.touring)endTour();
  },{capture:true,passive:true});
  const triangles=character.surfaces.reduce((n,m)=>n+(m.geometry.index?.count??m.geometry.attributes.position.count)/3,0);
  $('stats').textContent=Object.keys(character.bones).length+' 根骨骼　·　'+Math.round(triangles).toLocaleString()+' 个三角面';
  function wake(){redrawUntil=performance.now()+1750;}
  function resize(){
    const {clientWidth:w,clientHeight:h}=canvas;
    const dpr=Math.min(s.hd?Math.max(devicePixelRatio,1.25):1,2,Math.sqrt((s.hd?4160000:1300000)/(w*h)));
    r.setPixelRatio(dpr);
    r.setSize(w,h,false);
    rig.resize();wake();
  }
  function over(e,p,rad) {
    const {clientWidth:w,clientHeight:h}=canvas;
    const project=local.copy(p).project(eye);
    return Math.hypot((project.x+1)*.5*w-e.clientX,(1-project.y)*.5*h-e.clientY)<rad*h*eye.projectionMatrix.elements[5]*.5/eye.position.distanceTo(p);
  }
  function track(e) {
    canvas.classList.toggle('magic',!!e&&stage.orrery.visible&&over(e,stage.orrery.position,.113));
    if(e&&!s.paused&&e.buttons===0)mouse.set(e.clientX/canvas.clientWidth*2-1,e.clientY/canvas.clientHeight*2-1);
    else mouse.set(0,0);
  }
  function tap(e) {
    ui.close();
    if(stage.orrery.visible&&over(e,stage.orrery.position,.115)){
      pulse=t;music.chime();
      if(s.paused)s.paused=false;
      ui.sync();
    }else if(over(e,character.bones.Head.getWorldPosition(new T.Vector3()).add(new T.Vector3(0,.119,0)),.168)){
      cheer=t;music.chime();
      if(s.paused)s.paused=false;
      ui.sync();
    }
    wake();
  }
  async function dispatch(key,value) {
    if(key==='perform'||key==='performPanel'){
      played=0;
      s.touring=true;
      pulse=-4;cheer=-4;
      document.body.classList.add('touring');
      ui.close();wake();return;
    }
    if(key==='finish'){endTour();return;}
    if(key==='shot'&&value===undefined){
      capture=true;wake();return;
    }
    if(key==='hide'||key==='reveal'){
      s.hidden=!s.hidden;ui.close();
    } else if(key==='music'){
      try {await music.set(!s.music);s.music=!s.music;}
      catch{notify('当前浏览器无法播放音乐');}
    } else if(key==='fullscreen'){
      try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}
      catch{notify('当前浏览器不支持全屏');}
    } else if(key==='pause') {s.paused=!s.paused;}
    else if(key==='spin'||key==='orbit'){
      s.orbit=!s.orbit;if(s.orbit)s.paused=false;
    }else if(key==='reset'||key==='three'||key==='shot'){
      s.shot=value??'hero';s.orbit=false;rig.frame();
      if(key==='three')ui.close();
    }else if(key==='closeRef'){s.reference=false;}
    else if(key==='neutral'){Object.assign(s,adjustments);}
    else {
      s[key]=value;
      if(key==='expr')cheer=-4;
      if(key==='hd')resize();
      if(key==='reference'&&value&&innerWidth<760)ui.close();
      if(key==='pose'||key==='extra'){
        if(key==='extra'&&value)s.shot='full';
        if(s.shot!=='custom'&&!s.orbit)rig.frame();
      }
    }
    ui.sync();wake();
  }

  function save() {
    canvas.toBlob(blob=>{
      if(!blob){notify('当前浏览器未能保存照片');return;}
      const url=URL.createObjectURL(blob);
      const a=document.createElement('a');
      a.download='Starry-'+new Date().toISOString().replace(/[:.]/g,'-')+'.png';
      a.href=url;a.click();
      setTimeout(()=>URL.revokeObjectURL(url),30000);
      notify('已生成照片　'+canvas.width+' × '+canvas.height);
    },'image/png');
  }

  const acting={};
  let frames=0, interval=0;
  function frame(ms){
    const dt=Math.min(.10,(ms-prev)*.001);
    prev=ms;
    if($('gallery').open||document.hidden)return;
    if(!s.touring&&s.paused&&ms>redrawUntil&&!capture)return;
    if(!s.paused||s.touring)t+=dt;
    Object.assign(acting,s);
    if(!$('panel-3').hidden&&!$('drawer').hidden){
      frames++;
      if(ms-interval>800){
        $('fps').textContent=s.paused?'已暂停':interval?Math.round(frames*1000/(ms-interval))+' FPS':'';
        frames=0;interval=ms;
      }
    }else {frames=interval=0;}
    let shot;
    if(s.touring){
      played+=dt;
      if(played>=duration)endTour();
      else {
        shot=tour(played,eye.aspect,acting);
        $('progress').style.transform='scaleX('+played/duration+')';
      }
    }
    const view=rig.advance(dt,shot);
    const since=s.touring?played-1.25:t-pulse;
    const burst=since>0&&since<1.55?Math.sin(Math.PI*since/1.55)**2:0;
    if(t-cheer<1.2)acting.expr='wink';
    if(burst>.43)acting.expr='open';
    for(const m of character.trails)m.visible=s.extra;
    character.pose(t,dt,acting,mouse);
    u.mode.value=s.mode;
    u.night.value=s.stage===2?0:1;
    u.warmth.value=s.stage===1?1:0;
    u.lineSize.value=s.line;
    character.light(view.angle+s.angle*Math.PI/180,canvas.clientHeight);
    helper.visible=s.bones;
    stage.update(eye,t,view.angle,view.pitch,s.stage,canvas.height,view.d,character,burst);
    r.render(scene,eye);
    if(capture){capture=false;save();}
  }
  resize();
  addEventListener('resize',resize);
  document.addEventListener('visibilitychange',()=>{
    if(s.music)music.set(!document.hidden);
    prev=performance.now();wake();
  });
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();r.setAnimationLoop(null);notify('图形上下文丢失，正在恢复…');});
  canvas.addEventListener('webglcontextrestored',()=>{wake();r.setAnimationLoop(frame);});
  frame(performance.now());
  clearTimeout(window.stageTimeout);
  $('boot').hidden=true;
  r.setAnimationLoop(frame);
}
run().catch(error);
