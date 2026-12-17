import { details } from './details.js';
import * as T from 'three';
import { asset } from './assets.js';
import { refine } from './refine.js';

const vertexShader=`
#include <skinning_pars_vertex>
varying vec2 st;
varying vec3 P,N,rest;
void main(){
 vec3 transformed=position,objectNormal=normal;
 #include <skinbase_vertex>
 #include <skinnormal_vertex>
 #include <skinning_vertex>
 P=transformed;
 N=objectNormal;
 rest=position;
 st=uv;
 gl_Position=projectionMatrix*modelViewMatrix*vec4(P,1.);
}`;
const fragmentShader=`
varying vec2 st;
varying vec3 P,N,rest;
uniform sampler2D base,art;
uniform float mode,night,warmth,lightPower,lineSize,joy;
uniform vec2 blink,gaze;
uniform float smile;
uniform vec3 magic,key;
void main(){
 float arm=abs(rest.x);
 if(arm+rest.y>1.15 && arm>.18 && rest.y<1.108 && rest.y>.763 && rest.z>-.099 && arm*.63-rest.y*.777>-.754)discard;
 vec3 n=normalize(N), view=normalize(cameraPosition-P);
 vec3 c=texture2D(base,st).rgb;
 if(rest.y>1.32 && rest.z>.001){
   vec2 p=vec2(rest.x*1750.,(1.447-rest.y)*1740.);
   float lid=rest.x<0.?blink.x:blink.y;
   vec2 q=vec2(abs(p.x)-79.,p.y);
   float eye=1.-smoothstep(.76,1.12,length(q/vec2(77.,53.)));
   vec2 samplePoint=p;
   samplePoint-=gaze*eye*(1.-smoothstep(22.,35.,length(q)));
   vec2 lip=vec2(p.x,p.y-107.);
   float mouth=(1.-smoothstep(36.,47.,abs(lip.x)))*(1.-smoothstep(12.,47.,abs(lip.y)));
   samplePoint.y+=mouth*clamp(lip.y*1.42,-12.,12.)*(1.-smile);
   samplePoint.y-=max(0.,p.y-133.)*.48;
   vec4 paint=texture2D(art,(samplePoint+vec2(319.,352.))/vec2(660.,600.));
   paint.rgb=mix(paint.rgb,vec3(1.,.89,.83),.9*exp(-pow(abs(p.x)/14.,2.)-pow(abs(p.y-131.)/12.,2.)));
   float arch=mix(6.-q.x*q.x*.005,-9.+q.x*q.x*.007,joy);
   vec3 clean=mix(vec3(1.,.927,.862),vec3(.994,.794,.76),smoothstep(-14.,43.,q.y)*smoothstep(-50.,21.,q.x));
   vec3 lash=mix(clean,vec3(.245,.115,.102),1.-smoothstep(2.,4.,abs(q.y-arch)+pow(abs(q.x)/41.,5.)*4.));
   paint.rgb=mix(paint.rgb,lash,lid*eye);
   float mask=smoothstep(.008,.047,rest.z)*(1.-smoothstep(142.,203.,abs(p.x)));
   mask*=smoothstep(1.337,1.361,rest.y)*(1.-smoothstep(1.572,1.613,rest.y));
   c=mix(c,paint.rgb,mask*paint.a);
 }
 float edge=1.-clamp(dot(n,view),0.,1.);
 float l=dot(n,key);
 float shine=max(0.,dot(n,normalize(key+view)));
 float rim=pow(edge,2.6)*smoothstep(-.5,.65,n.y);
 vec3 sky=mix(vec3(1.,.59,.43),vec3(.42,.71,1.),smoothstep(-.6,.48,n.x));
 vec3 d=magic-P;
 c=mix(vec3(dot(c,vec3(.21,.72,.07))),c,1.115);
 c*=vec3(1.01,.99,1.04)*(.94+.095*l);
 c*=1.-lineSize*.42*smoothstep(.76,1.,edge);
 c+=sky*rim*(.18+.22*night);
 c+=vec3(1.,.73,.38)*lightPower*.003/(.023+dot(d,d));
 c+=.055*pow(shine,25.);
 c*=vec3(1.+warmth*.062,1.-warmth*.021,1.-warmth*.125);
 if(mode==1.)c+=.24*pow(shine,47.)+.05*rim;
 if(mode==2.)c=mix(vec3(.37,.31,.48),vec3(1.,.95,.89),.49+.46*l)+rim*.13;
 if(mode==3.)c=vec3(.48,.79,.98)*(.7+.3*l);
 gl_FragColor=vec4(c,1.);
}`;

export async function makeCharacter(renderer,mobile){
  const load=async file=>{
    const res=await fetch(asset('assets/3d/'+file));
    if(!res.ok)throw Error(file);
    return file.endsWith('json')?res.json():res.arrayBuffer();
  };
  const texture=async kind=>{
    const map=await new T.TextureLoader().loadAsync(asset('assets/3d/starry_albedo_'+kind+'.webp'));
    map.flipY=false;
    map.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());
    return map;
  };
  const [meta,data,rig,base,art]=await Promise.all([
    load('starry_3d_meta.json'),load('figure.bin'),load('starry_3d_rig.bin'),
    texture('hd'),new T.TextureLoader().loadAsync(asset('assets/3d/portrait.webp')).then(map=>{map.flipY=false;return map;})]);
  const g=new T.BufferGeometry(), count=meta.vertexCount, offset=meta.binaryLayout;
  const attr=(name,array,size)=>g.setAttribute(name,new T.BufferAttribute(array,size));
  attr('position',new Float32Array(data,0,count*3),3);
  attr('uv',new Float32Array(data,count*12,count*2),2);
  g.setIndex(new T.BufferAttribute(new Uint32Array(data,count*20),1));
  attr('normal',new Float32Array(rig,offset.smoothNormalsOffset,count*3),3);
  attr('skinWeight',new Float32Array(rig,offset.skinWeightsOffset,count*4),4);
  attr('skinIndex',new Uint8Array(rig,offset.skinIndicesOffset,count*4),4);
  // Ease the deep orbital sockets and draw the underside of the chin up.
  const p=g.attributes.position;
  for(let i=0;i<count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
    if(y<1.32||z<0)continue;
    const exp=(a,b,w,h)=>Math.exp(-(((Math.abs(x)-a)/w)**2+((y-b)/h)**2));
    const weight=T.MathUtils.smoothstep(z,.015,.061);
    p.setZ(i,z+weight*(.011*exp(.039,1.448,.036,.024)-.006*exp(0,1.416,.011,.012)));
    p.setY(i,y+.009*weight*exp(0,1.336,.07,.035));
  }
  refine(g);
  const params={base,art,mode:0,night:1,warmth:0,lineSize:1,lightPower:1,
    gaze:new T.Vector2(),smile:.2,blink:new T.Vector2(),joy:0,magic:new T.Vector3(),key:new T.Vector3()};
  const u=Object.fromEntries(Object.entries(params).map(([k,value])=>[k,{value}]));
  const mat=new T.ShaderMaterial({vertexShader,fragmentShader,uniforms:u});
  const root=new T.SkinnedMesh(g,mat);
  root.frustumCulled=false;
  const list=[],bones={};
  for(const {pos,name,parent} of meta.bones){
    const b=new T.Bone();
    b.name=name;
    b.position.fromArray(pos);
    if(parent>=0)b.position.sub(new T.Vector3(...meta.bones[parent].pos));
    (list[parent]||root).add(b);
    list.push(b);
    bones[name]=b;
  }
  root.updateMatrixWorld(true);
  root.bind(new T.Skeleton(list));
  const {surfaces,hands,trails,updateArms}=details(bones,u);
  const light=angle=>{
    u.key.value.set(Math.sin(angle),.79,Math.cos(angle)).normalize();
    mat.wireframe=u.mode.value===3;
    for(const m of surfaces)m.material.wireframe=mat.wireframe;
  };
  const target=new T.Quaternion(),euler=new T.Euler();
  let first=true;
  function pose(t,dt,s,mouse){
    const k=first?1:1-Math.exp(-dt*6);
    const drive=(bone,x,y,z)=>bones[bone].quaternion.slerp(target.setFromEuler(euler.set(x*.01745,y*.01745,z*.01745,'YXZ')),k);
    const still=s.pose==='base',star=s.pose==='star',wave=s.pose==='wave',turn=s.pose==='turn';
    const sway=s.auto&&!still?Math.sin(t*1.39):0;
    const breath=s.auto&&!still?Math.sin(t*1.83):0;
    const look=s.track&&!still;
    const twist=turn?19:star?-12:0;
    drive('spine',-.63*breath,twist*.44,sway*.92);
    drive('chest',-.55*breath,twist*.56,0);
    drive('head',s.pitch*.52+(look?mouse.y*4:0)+breath,s.yaw*.53-twist*.68+(look?mouse.x*9:0),s.roll*.6+(star?-4:wave?6:0)+sway);
    drive('hairBack',0,2*s.wind*sway,2*s.wind*breath);
    drive('skirtHem',0,s.wind*breath*2,s.wind*sway*1.5);
    drive('upperArmL',star?-11:wave?-5:0,0,star?(s.narrow?17:9):wave?(s.narrow?1:-9):still?0:12);
    drive('forearmL',star?-33:wave?-8:0,star?25:0,star?(s.narrow?-90:-70):wave?(s.narrow?-126:-105)+5*Math.sin(t*4):0);
    drive('upperArmR',0,0,still?0:turn?5:-10);
    drive('forearmR',-4*Number(!still),0,0);
    hands[0].quaternion.slerp(target.setFromEuler(euler.set(0,star?1.41:wave?3.04:.82,star?-.18:wave?-.52:0)),k);
    hands[1].rotation.y=-.91;
    root.updateMatrixWorld(true);
    updateArms();
    u.magic.value.set(0,-.055,0).applyMatrix4(hands[0].matrixWorld);
    u.magic.value.x+=.018;
    u.magic.value.y+=.137+.009*sway;
    u.lightPower.value+=((star?1:0)-u.lightPower.value)*k;
    const happy=s.expr==='happy', wink=s.expr==='wink';
    const blink=s.auto?1-T.MathUtils.smoothstep(Math.abs(t%3.73-2.95),.019,.125):0;
    u.blink.value.x+=((wink||happy?1:blink)-u.blink.value.x)*Math.min(1,k*4);
    u.blink.value.y+=((happy?1:blink)-u.blink.value.y)*Math.min(1,k*4);
    u.joy.value=happy||wink?1:0;
    u.gaze.value.set(look?mouse.x*6:0,look?mouse.y*3:0);
    u.smile.value+=((s.expr==='open'||happy?1:wink?.6:.06)-u.smile.value)*k;
    first=false;
  }
  return {root,bones,light,pose,u,surfaces:[root,...surfaces],trails};
}
