import * as T from 'three';
import { V, clamp, smoothstep } from './forms.js';

const Q=()=>new T.Quaternion();
const deg=Math.PI/180;
const rotation=(x=0,y=0,z=0)=>Q().setFromEuler(new T.Euler(x*deg,y*deg,z*deg,'YXZ'));

// Orient a segment and its twist axis independently, allowing the right
// palm to turn up under the orrery or forward for a wave.
function basis(axis, palm) {
  const y=axis.clone().normalize().negate();
  const z=palm.clone().cross(y).normalize();
  return Q().setFromRotationMatrix(new T.Matrix4().makeBasis(y.clone().cross(z),y,z));
}
const handBind=basis(V(-.10,-1,.04),V(1,0,0)).invert();
const armBind=basis(V(-.078,-.154,.010),V(1,0,0)).invert();

export function animateRig(root,bones,rest,u) {
  let first=true, prevYaw=0, velocity=0, impulse=0, nextBlink=3.25;
  const pivot=bones.Hand_R.worldToLocal(V(-.31,.796,.002));
  const local=Q();
  function apply(name,delta,speed) {
    const {pre,world}=rest[name];
    local.copy(pre).multiply(delta).multiply(world);
    bones[name].quaternion.slerp(local,speed);
  }

  return (t,dt,settings,mouse)=>{
    const {pose,expr,auto,wind,track,yaw,pitch,roll,narrow}=settings;
    const star=pose==='star', wave=pose==='wave', turn=pose==='turn', restPose=pose==='base';
    const breathe=auto&&!restPose?Math.sin(t*1.66):0;
    const sway=auto&&!restPose?Math.sin(t*1.14):0;
    const lookX=track&&!restPose?mouse.x:0,lookY=track&&!restPose?mouse.y:0;
    const glance=star&&auto?Math.pow(Math.max(0,Math.cos(t*.96-3.91)),8):0;
    const speed=first?1:1-Math.exp(-dt*6.7);
    const targetYaw=clamp(yaw+lookX*12-9*glance,-33,33);
    const targetPitch=clamp(pitch+lookY*7+glance*3,-20,20);

    const still=1-Number(restPose);
    const torso=turn?29:star?-24:wave?9:-5;
    const tilt=wave?6:star?-9:turn?5:1;
    const drive=(name,x,y,z,rate=speed)=>apply(name,rotation(x*still,y*still,z*still),rate);
    drive('Hips',0,torso*.7,0);
    drive('Spine',breathe*.79,torso*.16+sway*.95,wave?-3:1.4+sway);
    drive('Chest',-1.5-breathe*1.15,torso*.14,wave?-2:1.3-sway*.4);
    const faceYaw=targetYaw-still*(torso+(star?10:0)-1.2*sway);
    const facePitch=targetPitch+still*(2+breathe*.98);
    const faceTilt=roll+still*(tilt+sway*1.65);
    apply('Neck',rotation(facePitch*.31,faceYaw*.32,faceTilt*.33),speed);
    apply('Head',rotation(facePitch*.69,faceYaw*.68,faceTilt*.67),first?1:1-Math.exp(-dt*8.7));
    drive('UpperLeg_L',1,3,-1);
    drive('LowerLeg_L',-1,0,1);
    drive('UpperLeg_R',-5,-7,3.5);
    drive('LowerLeg_R',6,0,-1.8);
    drive('Foot_R',-1,-3,-1.7);
    drive('Shoulder_L',0,0,turn?6:2);
    drive('UpperArm_L',-9,-11,turn?36+6*sway:8+2*sway);
    drive('LowerArm_L',-8,-10,turn?19:-14);
    drive('Hand_L',-4,10,turn?-14:-5);
    drive('Fingers_L',0,0,-19);

    let upper,fore,hand;
    if(star||wave){
      const waveArc=Math.sin(t*5.2);
      upper=rotation(-23,18,wave?-22:narrow?4:-8);
      const palm=wave?V(.17,0,1):V(.17,.92,.39);
      const elbow=wave?V(.07+.11*waveArc,1,.34):V(narrow?.21:-.39,.66+.086*breathe,.69);
      const finger=wave?V(.03+.38*waveArc,1,-.06):V(-.89,.13+.051*breathe,.44);
      fore=basis(elbow,palm).multiply(armBind);
      hand=basis(finger,palm).multiply(handBind);
      hand.premultiply(fore.clone().invert());
      fore.premultiply(upper.clone().invert());
    } else {
      upper=restPose?Q():turn?rotation(-7,-9,-57-3*sway):rotation(-6,7,-6);
      fore=restPose?Q():turn?rotation(-12,6,-15):rotation(-14,8,6);
      hand=restPose?Q():rotation(-6,-7,6);
    }
    apply('UpperArm_R',upper,speed);
    apply('LowerArm_R',fore,speed);
    apply('Hand_R',hand,speed);
    drive('Fingers_R',0,0,wave?2:star?18:14);
    drive('Thumb_R',-5,0,9);
    for(const side of ['L','R']) for(const at of ['U','L']){
      const s=side==='L'?1:-1, f=t*1.45+s*.66+(at==='L'?1.24:0);
      drive('Tentacle_'+at+'_'+side+'1',wind*6*Math.sin(f),wind*7*Math.cos(f),s*wind*8*Math.sin(f));
      drive('Tentacle_'+at+'_'+side+'2',wind*7*Math.cos(f),wind*9*Math.cos(f-.9),s*wind*12*Math.sin(f-.86));
    }

    // Damped follow-through in response to changes of head direction.
    const current=faceYaw*.028;
    if(!first) {
      velocity-=wind*(current-prevYaw)*2.7;
      for(let left=Math.min(dt,.12); left>0; left-=.012){
        const h=Math.min(left,.012);
        velocity+=(-42*impulse-6.4*velocity)*h;
        impulse+=velocity*h;
      }
    }
    prevYaw=current;
    u.impulse.value=impulse;
    u.wind.value=wind*still;
    u.clock.value=t;
    root.updateMatrixWorld(true);
    u.magic.value.copy(pivot).applyMatrix4(bones.Hand_R.matrixWorld);
    u.magic.value.y+=.13+Math.sin(t*2.07)*.008;
    u.lightPower.value+=((star?1:0)-u.lightPower.value)*speed;
    // The pupils lead the head. Keep automatic blinks independent of frame rate.
    const fast=first?1:1-Math.exp(-dt*17);
    u.gaze.value.lerp(new T.Vector2(clamp(lookX*.82-glance*.91,-1,1),-lookY*.71-glance*.46),fast);
    if(t>nextBlink+.14) nextBlink=t+2.9+Math.sin(t*7)*.84;
    const blink=auto ? 1-smoothstep(Math.abs(t-nextBlink),.017,.125):0;
    const happy=expr==='happy', wink=expr==='wink', open=expr==='open';
    u.joy.value+=((happy?1:0)-u.joy.value)*fast;
    u.lids.value.lerp(new T.Vector2(happy||wink?1:0,happy?1:0),fast);
    u.lids.value.x=Math.max(u.lids.value.x,blink);
    if(!wink)u.lids.value.y=Math.max(u.lids.value.y,blink);
    u.lips.value.lerp(V(open?.07:happy?1:.78,open?.84+Math.sin(t*3)*.06:happy?.86:wink?.43:0,open?1:0),fast);
    first=false;
  };
}
