import * as T from 'three';
import { V, clamp, lerp } from './forms.js';

// Vertical coverage, target height, azimuth, elevation. Interpolate in
// spherical space so even the transition to the back stays outside the mesh.
const frames={
  hero:[1.055,1.184,-.075,.035],
  full:[2.12,.754,-.045,.057],
  face:[.51,1.424,-.215,.028],
  detail:[.835,.735,-.28,.201],
  side:[2.1,.766,1.27,.074],
  back:[2.1,.766,Math.PI,.054],
};
const wrap=r=>Math.atan2(Math.sin(r),Math.cos(r));
const radius=1/(2*Math.tan(12*Math.PI/180));
export function lens(canvas,s,onDrag,onTap,onMove) {
  const eye=new T.PerspectiveCamera(24,1,.033,30);
  const target=V(0,0,0);
  const current={},goal={};
  const pointers=new Map();
  let lastPinch,click,fly=0;
  function frame(instant=false) {
    const [span,y,angle,pitch]=frames[s.shot]||frames.hero;
    const narrow=eye.aspect<.86;
    const width=s.shot==='face'?.439:s.shot==='detail'?.92:s.shot==='hero'?1.21:s.extra?1.48:s.pose==='turn'?1.22:1.13;
    let h=Math.max(span,width/eye.aspect);
    if(narrow && s.shot==='hero')h=Math.max(1.22,(s.pose==='turn'?1.19:1.105)/eye.aspect);
    let cy=y;
    if(s.shot==='hero')cy=1.184-(h-span)*.36;
    if(narrow && s.shot!=='face')cy-=.032;
    // Leave the head and boots clear of the playback strip on short displays.
    if(canvas.clientHeight<810 && s.shot!=='detail' && !narrow){
      h*=1+Math.min(.19,(810-canvas.clientHeight)*.00049);
      if(s.shot==='hero')cy-=(h-span)*.22;
    }
    Object.assign(goal,{d:h*radius,y:cy,angle,pitch});
    if(instant)Object.assign(current,goal);
    fly=0;
  }
  function custom(){
    if(s.shot!=='custom'||s.orbit){
      s.shot='custom';s.orbit=false;
      Object.assign(goal,current);
      onDrag();
    }
  }
  function zoom(factor,clientY){
    const d=clamp(goal.d*factor,.89,7.3);
    goal.y=clamp(goal.y+(goal.d-d)/radius*(.5-clientY/canvas.clientHeight),.19,1.57);
    goal.d=d;
  }
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    custom();
    zoom(Math.exp(clamp(e.deltaY*(e.deltaMode? .036:.00135),-.34,.34)),e.clientY);
  },{passive:false});
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('pointerdown',e=>{
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,e);
    click=pointers.size===1?e:null;
    lastPinch=0;
    fly=0;
  });
  canvas.addEventListener('pointermove',e=>{
    const pre=pointers.get(e.pointerId);
    if(!pre){if(e.pointerType!=='touch')onMove(e);return;}
    const dx=e.clientX-pre.clientX,dy=e.clientY-pre.clientY;
    if(click&&Math.hypot(click.clientX-e.clientX,click.clientY-e.clientY)<4)return;
    click=null;
    pointers.set(e.pointerId,e);
    custom();
    if(pointers.size>1){
      const [a,b]=pointers.values();
      const pinch=Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
      if(lastPinch&&pinch>0)zoom(lastPinch/pinch,(a.clientY+b.clientY)*.5);
      lastPinch=pinch;
      goal.y=clamp(goal.y+dy*goal.d*.21/canvas.clientHeight,.19,1.57);
    } else if(e.shiftKey||e.buttons===2){
      goal.y=clamp(goal.y+dy*goal.d*.425/canvas.clientHeight,.19,1.57);
    } else {
      const angle=-dx*4/Math.min(canvas.clientWidth,canvas.clientHeight);
      goal.angle+=angle;
      fly=clamp(angle*14,-1.5,1.5);
      goal.pitch=clamp(goal.pitch+dy*2.15/canvas.clientHeight,-.14,1.05);
    }
  });
  function end(e){
    pointers.delete(e.pointerId);
    if(click&&e.type==='pointerup')onTap(e);
    click=null;
    if(e.pointerType==='touch'||e.type==='pointercancel')onMove(null);
  }
  canvas.addEventListener('pointerup',end);
  canvas.addEventListener('pointercancel',end);
  canvas.addEventListener('pointerleave',()=>onMove(null));
  canvas.addEventListener('dblclick',()=>{s.shot='hero';s.orbit=false;frame();onDrag();});

  function resize() {
    const w=canvas.clientWidth, h=canvas.clientHeight;
    eye.aspect=w/h;
    s.narrow=eye.aspect<.86;
    eye.updateProjectionMatrix();
    if(s.shot!=='custom')frame(true);
  }
  function advance(dt,shot) {
    const k=1-Math.exp(-dt*(pointers.size?26:7));
    if(shot){
      Object.assign(goal,{d:radius*shot.span,y:shot.y,angle:shot.angle,pitch:shot.pitch});
      fly=0;
    } else if(s.orbit&&!s.paused)goal.angle+=dt*s.rate;
    if(!pointers.size && Math.abs(fly)>.001){
      goal.angle+=dt*fly;
      fly*=Math.exp(-dt*7.);
    }
    current.angle+=wrap(goal.angle-current.angle)*k;
    for(const key of ['d','pitch','y'])current[key]=lerp(current[key],goal[key],k);
    const {d,y,pitch,angle}=current;
    const reach=d*Math.cos(pitch);
    target.y=y;
    eye.position.set(reach*Math.sin(angle),y+d*Math.sin(pitch),reach*Math.cos(angle));
    eye.lookAt(target);
    eye.updateMatrixWorld();
    return current;
  }
  resize();
  return {eye,frame,advance,resize};
}
