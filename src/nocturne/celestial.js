import { asset } from './assets.js';
import * as T from 'three';
import { Forms, V, TAU, randomStream } from './forms.js';

// Engraved astrolabe. Draw once at high resolution for both the skydome
// and the circular reflection under the character.
function engraving() {
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=2048;
  const pen=canvas.getContext('2d');
  pen.translate(1024,1024);
  pen.strokeStyle='#ffda91';
  pen.fillStyle='#ffe2a3';
  const path=(r,a=0,b=TAU,x=0,y=0)=>{
    pen.beginPath();
    pen.arc(x,y,r,a,b);
  };
  function ring(r,w=1.45,a=0,b=TAU) {
    pen.lineWidth=w;
    path(r,a,b);
    pen.stroke();
  }
  function line(x,y,u,v,w=1) {
    pen.lineWidth=w;
    pen.beginPath();pen.moveTo(x,y);pen.lineTo(u,v);pen.stroke();
  }
  function star(x,y,r) {
    pen.beginPath();
    for(let i=0;i<8;i++){
      const a=i*TAU/8,d=i%2?.26*r:r;
      pen.lineTo(x+d*Math.sin(a),y+d*Math.cos(a));
    }
    pen.closePath();pen.fill();
  }
  ring(910,1.8); ring(857,2.5); ring(848);
  ring(692); ring(675,2.2); ring(661,.94); ring(485);
  for(let i=0;i<360;i++){
    const top=i%30===0;
    const long=i%5===0;
    const h=top?49:long?28:12;
    line(0,-862,0,-862-h,long?2.4:1.2);
    if(i%3===0) {path(long?3.6:1.8,0,TAU,0,-710);pen.fill();}
    if(i%15===0){
      star(0,-911,top?25:13);
      path(5,0,TAU,0,-821);pen.fill();
      ring(887,2.8,-1.543,-1.342);
    }
    if (top){
      pen.save();
      pen.translate(0,-766);
      const phase=i/30;
      ring(35,1.6);
      path(25,0,TAU);
      pen.save();pen.clip();pen.fillStyle='#ffe1a1';
      pen.beginPath();
      pen.arc(0,0,25,-Math.PI/2,Math.PI/2);
      const f=Math.cos(phase*TAU/12);
      pen.ellipse(0,0,Math.max(.01,25*Math.abs(f)),25,0,Math.PI/2,-Math.PI/2,f>0);
      pen.fill();pen.restore();pen.restore();
      line(0,-657,0,-604);
      line(-11,-633,0,-571);line(11,-633,0,-571);
      line(0,-605,302,-524,1.65);
      star(0,-574,18);
      pen.save();
      pen.rotate(TAU/24);
      line(0,-846,0,-693,1.75);
      line(-9,-823,0,-797);line(9,-823,0,-797);
      star(0,-763,14);
      pen.restore();
    }
    pen.rotate(TAU/360);
  }
  for(let i=0;i<5;i++){
    pen.rotate(TAU/5);
    line(0,-636,374,515,1.56);
    star(0,-636,14);
    path(19,0,TAU,0,-636);pen.stroke();
  }
  const tex=new T.CanvasTexture(canvas);
  tex.anisotropy=4;
  return tex;
}

const back = `
uniform sampler2D sky, chart;
uniform float clock, aspect, heading, elevation, preset, zoom;
varying vec2 st;
mat2 spin(float a) {return mat2(cos(a),-sin(a),sin(a),cos(a));}
void main(){
  vec2 p=st-.5;
  vec2 uv=p*vec2(min(1.,aspect/1.777),min(1.,1.777/aspect))*.916+.5;
  uv+=vec2(.039*sin(heading)+.009*cos(heading*2.),-.031*elevation);
  vec3 c=texture2D(sky,uv).rgb;
  vec2 q=p*vec2(aspect,1.);
  float dist=length(q);
  float level=length(c);
  float b=exp(-dot(q,q)*3.8);
  c*=.67+.27*b;
  c+=vec3(.096,.056,.198)*b;
  if(preset==1.){
    c=vec3(.04,.034,.119)+c.bgr*vec3(.58,.46,.88);
    c+=vec3(.40,.23,.092)*pow(max(level*.59,0.),1.64);
    c+=vec3(.34,.135,.012)*exp(-length((p+vec2(.3,.175))*vec2(1.,1.7))*4.);
  }
  if(preset<2.) {
    vec2 r=q-vec2(-.019*sin(heading),.025+zoom*.046);
    vec2 g=spin(clock*.012+heading*.16)*r/(1.012+.21*zoom)+.5;
    vec4 dial=texture2D(chart,clamp(g,0.,1.));
    c+=dial.rgb*dial.a*vec3(.79,.654,.472)*.62;
    c+=vec3(.073,.044,.157)*exp(-abs(length(g-.5)-.42)*26.);
    c*=1.-.23*smoothstep(.55,1.,dist);
  } else {
    c=mix(vec3(.59,.61,.76),vec3(.989,.958,.96),.44+.54*b);
    c-=.12*smoothstep(.2,.75,dist);
  }
  // Subtle dithering to prevent bands in the indigo gradients.
  c+=(fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5)/255.;
  gl_FragColor=vec4(c,1.);
}
`;

function motes(count) {
  const r=randomStream(113+count);
  const g=new T.BufferGeometry(), seeds=[];
  for(let i=0;i<count;i++) seeds.push(r(),r(),r());
  g.setAttribute('position',new T.Float32BufferAttribute(seeds,3));
  const mat=new T.ShaderMaterial({
    uniforms:{clock:{value:0},factor:{value:0},scalePx:{value:0}},
    transparent:true,depthWrite:false,blending:T.AdditiveBlending,
    vertexShader:`
    uniform float clock,factor,scalePx;
    varying float shine,id;
    void main() {
      id=fract(position.z*986.3);
      float a=position.x*6.283+clock*.039;
      float R=.54+1.31*position.z;
      vec3 p=vec3(R*cos(a),2.35*fract(position.y+clock*.024)-.25,R*sin(a));
      p.x+=.029*cos(clock*.89+position.y*30.);
      vec4 m=modelViewMatrix*vec4(p,1.);
      gl_Position=projectionMatrix*m;
      float pulse=.61+.39*sin(id*81.+clock*(1.31+id));
      shine=smoothstep(.18,.7,-m.z)*pulse*factor;
      gl_PointSize=clamp((5.+22.*pow(id,4.)+30.*step(id,.1))*scalePx/max(.29,-m.z),1.,104.);
    }`,
    fragmentShader:`
    varying float shine,id;
    void main(){
      vec2 p=abs(gl_PointCoord-.5)*2.;
      float d=length(p);
      float f=exp(-d*4.7)+.5*(1.-smoothstep(.11,.28,d));
      if (id>.86) f+=.93*(1.-smoothstep(.71,1.,sqrt(p.x*1.5)+sqrt(p.y)));
      if(id<.1)f=.18*exp(-d*3.)+.05*(1.-smoothstep(.2,.5,d));
      gl_FragColor=vec4(mix(vec3(.48,.66,1.),vec3(1.,.712,.28),step(.31,id)),shine*f);
    }`
  });
  const points=new T.Points(g,mat);
  points.frustumCulled=false;
  return points;
}

function platform(chart){
  const group=new T.Group();
  const mat=new T.ShaderMaterial({
    transparent:true,depthWrite:false,uniforms:{clock:{value:0},paper:{value:0},chart:{value:chart}},
    vertexShader:`varying vec2 st;
    void main(){st=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec2 st; uniform float clock,paper;uniform sampler2D chart;
    void main(){
      vec2 q=st-.5;
      float d=length(q);
      float s=exp(-dot(q,q)*46.)+.62*exp(-length(vec2(abs(q.x)-.039,q.y))*84.);
      vec4 dial=texture2D(chart,st);
      float ring=exp(-abs(d-.444)*117.)+.45*exp(-abs(d-.332)*56.);
      vec3 c=vec3(.104,.083,.29)+vec3(.20,.36,.70)*ring+dial.rgb*dial.a;
      c+=.095*sin(78.*d-clock*2.);
      float a=(1.-smoothstep(.44,.50,d))*.77;
      gl_FragColor=vec4(mix(c*(1.-s*.81),vec3(.149,.101,.29),paper),mix(a,s*.42,paper));
    }`
  });
  const surface=new T.Mesh(new T.PlaneGeometry(1.72,1.72),mat);
  surface.rotation.x=-Math.PI/2;
  surface.position.y=-.002;
  group.add(surface);
  return {group,mat};
}

function astrolabe(){
  const group=new T.Group(), rings=[];
  const color=hex=>new T.MeshBasicMaterial({color:hex});
  const gold=color(0xffd187), ivory=color(0xfff1b7), blue=color(0x8cffff);
  function mesh(geometry,material,parent=group){
    const obj=new T.Mesh(geometry,material);
    parent.add(obj);return obj;
  }
  for(let i=0;i<3;i++){
    const frame=new T.Group();
    group.add(frame);rings.push(frame);
    const r=.061+.009*i;
    mesh(new T.TorusGeometry(r,.00122,7,100),i===1?ivory:gold,frame);
    if(i!==1) mesh(new T.TorusGeometry(r+.0037,.00043,5,100),gold,frame);
    const f=new Forms();
    for(let j=0;j<32;j++) {
      const a=TAU*j/32;
      const p=V(r*Math.sin(a),r*Math.cos(a),0);
      if(j%8===0)f.star(p,.006,.012,4,0,-a);
      else f.ellipsoid(p,.00124,.00124,.00124,0,5);
    }
    mesh(f.build(),ivory,frame);
    const planet=mesh(new T.SphereGeometry(.0047,14,10),i===1?blue:ivory,frame);
    planet.position.x=r;
  }
  // A double-ended crystal cut in four rings of triangular facets.
  const cut=[[-.046,.00001,0],[-.009,.028,.5],[.011,.028,0],[.047,.00001,.5]];
  const gem=new Forms();
  gem.grid(8,3,(u,v,i,j)=>{
    const [y,r,k]=cut[j],a=(u+k/8)*TAU;
    return V(r*Math.sin(a),y,r*Math.cos(a));
  });
  const facets=gem.build().toNonIndexed();
  facets.computeVertexNormals();
  const crystal=mesh(facets,new T.ShaderMaterial({
    vertexShader:`varying vec3 n;varying vec3 p;
    void main(){n=normalMatrix*normal;p=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec3 n;varying vec3 p;
    void main(){
      vec3 a=normalize(n);
      float f=.5+.5*sin(9.*a.x-4.*a.y+3.*a.z);
      vec3 c=mix(vec3(.086,.08,.54),vec3(.037,.81,1.),f);
      c+=vec3(.15,.35,.48)*cos(p.y*90.+a.x);
      c+=vec3(.44,.97,1.)*exp(-abs(p.y+.009)*139.);
      c+=.8*smoothstep(.77,.96,f);
      c+=.58*pow(1.-max(0.,a.z),2.)+.5*abs(a.x);
      gl_FragColor=vec4(c,1.);}`
  }));
  crystal.add(new T.LineSegments(new T.EdgesGeometry(facets,9),new T.LineBasicMaterial({color:0xa6f8ff,transparent:true,opacity:.57})));
  const ray=new Forms();
  ray.star(V(0,0,.031),.022,.031,4,0,.16);
  ray.star(V(-.019,.021,.026),.006,.012);
  ray.star(V(.019,-.022,.026),.006,.009);
  const twinkle=mesh(ray.build(),ivory);
  const flare=new T.Sprite(new T.SpriteMaterial({transparent:true,depthWrite:false,blending:T.AdditiveBlending}));
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=256;
  const pen=canvas.getContext('2d');
  const gradient=pen.createRadialGradient(128,128,0,128,128,128);
  for(const [at,alpha] of [[0,1],[.16,.71],[.3,.36],[.55,.12],[1,0]]) gradient.addColorStop(at,'rgba(111,213,255,'+alpha+')');
  pen.fillStyle=gradient;pen.fillRect(0,0,256,256);
  flare.material.map=new T.CanvasTexture(canvas);
  flare.scale.setScalar(.368);group.add(flare);
  const sparks=new Forms();
  for(let i=0;i<36;i++){
    const a=i*2.39996,r=.086+.032*Math.sin(i*55);
    sparks.star(V(Math.sin(a)*r,Math.cos(a)*r,.043*Math.sin(i*9)),.0018,.0047);
  }
  const satellites=mesh(sparks.build(),ivory);
  return {group, update(t,position,opacity,burst){
    group.visible=opacity>.04;
    group.position.copy(position);
    group.position.y+=burst*.083;
    group.scale.setScalar(opacity*(1+burst*.25));
    rings.forEach((r,i)=>r.rotation.set(.38+i*.75,t*(.6+i*.18)+1.7*i+burst*1.7,-.37+i*.5+t*.34));
    crystal.rotation.y=t*.94;
    crystal.rotation.z=Math.sin(t*1.76)*.21;
    twinkle.scale.setScalar(.75+.31*Math.sin(t*3.1));
    satellites.rotation.z=-t*.44;
    satellites.scale.setScalar(1+burst*3.2);
    flare.material.opacity=.64+Math.sin(t*3.)*.11+burst;
  }};
}

export async function makeStage(scene){
  const sky=await new T.TextureLoader().loadAsync(asset('assets/3d/nocturne.webp'));
  const chart=engraving();
  const uniforms={sky:{value:sky},chart:{value:chart},clock:{value:0},aspect:{value:1},heading:{value:0},elevation:{value:0},preset:{value:0},zoom:{value:0}};
  const plane=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({uniforms,
    vertexShader:'varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy,1.,1.);}',
    fragmentShader:back,depthTest:false,depthWrite:false}));
  plane.frustumCulled=false; plane.renderOrder=-100;
  const dust=motes(680);
  const dial=platform(chart);
  const orrery=astrolabe();
  scene.add(plane,dust,dial.group,orrery.group);
  return {
    orrery:orrery.group,
    update(camera,t,angle,elevation,preset,pixels,distance,character,burst){
      uniforms.aspect.value=camera.aspect;
      uniforms.clock.value=t;
      uniforms.heading.value=angle;
      uniforms.elevation.value=elevation;
      uniforms.preset.value=preset;
      uniforms.zoom.value=Math.min(1,2.3/distance);
      dial.mat.uniforms.clock.value=t;
      dial.mat.uniforms.paper.value=preset===2?1:0;
      dial.group.rotation.y=angle+t*.047;
      const u=dust.material.uniforms;
      dust.visible=preset!==2;
      u.clock.value=t;
      u.factor.value=1.05;
      u.scalePx.value=pixels/490;
      orrery.update(t,character.u.magic.value,character.u.lightPower.value,burst);
    }
  };
}
