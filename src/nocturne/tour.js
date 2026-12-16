import { smoothstep } from './forms.js';

// time / field height / focus height / orbit angle / elevation / portrait width
const shots=[
  [0,1.055,1.184,-.075,.035,1.105],
  [2.6,.870,1.265,.27,.010,.81],
  [4.9,.488,1.42,-.31,.064,.381],
  [6.3,.491,1.42,-.45,.028,.38],
  [8.6,1.17,1.130,.04,.073,1.105],
  [10.8,1.97,.830,1.35,.121,1.14],
  [13.2,1.59,.976,3.41,.148,1.22],
  [15.4,1.08,.84,5.40,.242,.96],
  [16.9,.824,.723,6.25,.21,.878],
  [19.3,1.917,.827,6.57,.10,1.04],
  [22,1.055,1.184,6.208,.035,1.105],
];
export const duration=shots.at(-1)[0];

export function tour(t,aspect,acting){
  const i=shots.findIndex(row=>row[0]>t);
  const a=shots[i-1],b=shots[i],prev=shots[Math.max(0,i-2)],next=shots[Math.min(shots.length-1,i+1)];
  const f=(t-a[0])/(b[0]-a[0]);
  function blend(k) {
    const m0=(b[k]-a[k])*(a[k]-prev[k])>0?(b[k]-prev[k])*.46:0;
    const m1=(next[k]-b[k])*(b[k]-a[k])>0?(next[k]-a[k])*.46:0;
    return a[k]+f*(m0+f*((3-2*f)*(b[k]-a[k])+(f-2)*m0+(f-1)*m1));
  }
  const span=blend(1), height=Math.max(span,blend(5)/aspect);
  const pose=t<3.34||t>18.36?'star':t<6.7?'idle':t<9.24?'wave':t<14.84?'turn':'idle';
  const expr=t>5.06&&t<5.82?'wink':t>7.53&&t<8.63?'happy':'smile';
  Object.assign(acting,{pose,expr,auto:true,track:false,yaw:Math.sin(t*1.27)*6,pitch:Math.sin(t*1.78)*2,
    roll:-4*Math.sin(t*1.21),wind:1+.67*smoothstep(t,9,11)*(1-smoothstep(t,14,16))});
  return {span:height,y:blend(2)-(height-span)*.36,angle:blend(3),pitch:blend(4)};
}
