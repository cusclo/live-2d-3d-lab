import { Forms, TAU, V, smoothstep } from './forms.js';

// Face profile in the rest space of the Blender rig. Rings run from the tip
// of the chin to the crown. The front and the back have different curvature.
const rings = [
  [1.311,.0001,.072,.0719], [1.314,.018,.078,.052], [1.321,.033,.084,.020],
  [1.334,.051,.092,-.018], [1.350,.073,.099,-.055], [1.365,.089,.103,-.080],
  [1.384,.101,.104,-.099], [1.405,.107,.105,-.113], [1.431,.110,.106,-.123],
  [1.463,.112,.108,-.128], [1.491,.111,.107,-.128], [1.526,.102,.098,-.121],
  [1.552,.085,.080,-.103], [1.573,.061,.053,-.078], [1.586,.037,.028,-.054],
  [1.592,.0001,-.013,-.0131],
];

function profile(t, col) {
  const last = rings.length-1;
  const i = Math.min(Math.floor(t), last-1), u = t-i;
  const a = rings[Math.max(0,i-1)][col], b = rings[i][col];
  const c = rings[i+1][col], d = rings[Math.min(last,i+2)][col];
  return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)));
}

export function headGeometry() {
  const f = new Forms();
  f.grid(256,150,(u,v)=>{
    const a = TAU*(u-.5), c = Math.cos(a);
    const t = v*(rings.length-1);
    const y = profile(t,0), x = profile(t,1)*Math.sin(a);
    const front = profile(t,2), back = profile(t,3);
    let z = (front+back)*.5 + (front-back)*.5*c;
    if (c>0) {
      // Fuller cheeks, shallow orbital sockets, curved eyeballs and lids.
      const bump = (cx,cy,sx,sy) => Math.exp(-(((Math.abs(x)-cx)/sx)**2 + ((y-cy)/sy)**2));
      z += c*c*(.018*Math.sin(a)**2 * smoothstep(y,1.332,1.367)
        + .005*bump(.059,1.394,.040,.022)
        - .004*bump(.048,1.429,.042,.022)
        + .008*bump(.046,1.422,.024,.017)
        + .008*bump(0,1.409,.011,.027) + .007*bump(0,1.391,.010,.008)
        + .003*bump(0,1.361,.018,.008));
    }
    // Shape the lower lip and philtrum independently from the jaw.
    if(c>0) {
      const q=x/.018, h=(y-1.367)*1000-2*q*q;
      z+=c*Math.exp(-q*q)*( .0022*Math.exp(-((h+3)**2)/10)
        +.0016*Math.exp(-((h-2)**2)/6)-.001*Math.exp(-h*h/2));
    }
    return V(x*(1-.036*smoothstep(1.41-y,0,.047)),y+.014*(1-smoothstep(y,1.31,1.395)),z);
  });
  for(const s of [-1,1]) f.ellipsoid(V(s*.108,1.400,-.002),.015,.026,.013,1,24);
  return f.build();
}

// Analytic ink on the curved face surface. Distances are in millimetres for
// the facial features and in iris radii for the gemstone-like amber pattern.
export const face = `
uniform vec2 gaze;
uniform vec2 lids;
uniform vec3 lips; // smile, mouth opening, surprise
uniform float joy;

float fill(float d) {
  float w = max(.015, .55*fwidth(d));
  return 1.0-smoothstep(-w,w,d);
}
float oval(vec2 p, vec2 r) { return fill(length(p/r)-1.0); }
float bloom2(vec2 p, vec2 r) { vec2 d=p/r; return exp(-dot(d,d)); }
float stroke(vec2 p, vec2 a, vec2 b, float w) {
  vec2 v=b-a;
  float t=clamp(dot(p-a,v)/dot(v,v),0.,1.);
  return fill(length(p-a-v*t)-w*(1.0-t));
}
float glint(vec2 p, vec2 r) {
  vec2 v=sqrt(abs(p/r));
  return fill(v.x+v.y-1.);
}

vec3 amber(vec2 q, float side, float up) {
  float r=length(q), a=atan(q.y,q.x);
  float low=1.-smoothstep(-.82,.65,q.y);
  vec3 amber=mix(vec3(.16,.067,.19),vec3(.87,.39,.19),low);
  amber=mix(amber,vec3(1.,.78,.36),smoothstep(.28,.85,-q.y)*.98);
  float rays=sin(a*47.+r*4.)*.4 + sin(a*31.-r*7.)*.4 + sin(a*87.)*.2;
  amber+=vec3(.20,.15,.045)*rays*smoothstep(.36,.78,r)*low;
  amber+=vec3(.28,.18,.07)*exp(-abs(r-.55)*20.)*low;
  amber=mix(amber,vec3(.185,.058,.15),smoothstep(.84,.98,r)*(.50+.45*(1.-low)));
  amber=mix(amber,vec3(.128,.043,.111),smoothstep(.94,1.0,r));
  vec2 p=q-vec2(0.,.055);
  amber=mix(amber,vec3(.21,.052,.11),oval(p,vec2(.392,.56))*.95);
  amber=mix(amber,vec3(.095,.035,.13),oval(p,vec2(.308,.493)));
  amber+=vec3(.99,.48,.16)*glint(p+vec2(0.,.11),vec2(.155,.32));
  amber=mix(amber,vec3(.25,.15,.35),.66*smoothstep(.06,.56,q.y));
  // Reflected sky, limbal ring, lower caustic and two catchlights
  amber+=vec3(.19,.16,.36)*bloom2(q-vec2(.47,.35),vec2(.43,.22));
  amber+=vec3(.5,.29,.055)*exp(-abs(r-.79)*38.)*smoothstep(.3,.65,-q.y);
  amber+=vec3(.5,.33,.09)*bloom2(q+vec2(.28,.60),vec2(.48,.17));
  vec2 spec=q-vec2(-.40,.40)-gaze*.07;
  amber+=vec3(.56,.36,.21)*bloom2(spec,vec2(.34));
  amber=mix(amber,vec3(1.,.995,.948),oval(spec,vec2(.20,.187)));
  amber+=vec3(.52,.62,.82)*oval(q-vec2(.34,.25),vec2(.083));
  amber=mix(amber,vec3(1.,.99,.77),glint(q-vec2(.53,-.35),vec2(.25,.32)));
  amber+=vec3(.65,.5,.21)*oval(q+vec2(.59,.41),vec2(.094,.072));
  amber+=vec3(.55,.47,.32)*oval(q-vec2(.24,-.68),vec2(.052));
  return amber;
}

vec3 portrait(vec3 skin, vec3 local, float shade) {
  vec2 p=vec2(abs(local.x),local.y-1.419)*1000.;
  if (local.z < .035) return skin;
  float side=sign(local.x);
  float x=p.x,y=p.y;
  float surprise=lips.z;
  float blink=local.x<0.?lids.x:lids.y;
  vec2 cheek=p-vec2(63.,-24.);
  float blush=bloom2(cheek,vec2(27.,13.));
  skin=mix(skin,vec3(1.,.47,.51),blush*(.29+.22*joy));
  // Small hatching and luminous dots on the cheeks
  float blushInk=abs(fract((cheek.x-cheek.y*.42)/4.3)-.5);
  skin=mix(skin,vec3(.96,.39,.45),.29*blush*fill(blushInk-.097)*bloom2(cheek,vec2(19.,4.)));
  skin+=.34*oval(cheek-vec2(11.,1.),vec2(1.96,1.03))+.2*oval(cheek-vec2(6.,-1.),vec2(.9,.8));
  skin=mix(skin,vec3(.96,.45,.45),.28*bloom2(p-vec2(0.,-34.),vec2(12.,7.)));
  skin=mix(skin,vec3(.74,.31,.32),.78*oval(vec2(local.x*1000.-1.7,y+30.-local.x*490.),vec2(1.4,.87)));
  skin+=.38*oval(p-vec2(.8,-25.),vec2(1.08,.76));

  // Mouth corners, warm shadow and a small wet lower-lip glint
  vec2 m=p-vec2(0.,-49.);
  float width=mix(10.2,14.6,lips.x)-surprise*4.7;
  float t=m.x/width;
  float curve=lips.x*(3.05*t*t+.52*exp(-t*t*25.))-.65;
  float open=lips.y*(1.-t*t);
  float top=curve+open*4.25;
  float bottom=curve-open*9.1;
  float edge=max(m.y-top,bottom-m.y);
  skin=mix(skin,vec3(.94,.27,.38),bloom2(m,vec2(13.,5.))*.42);
  skin=mix(skin,vec3(.56,.202,.265),fill(max(edge-.57,m.x-width)));
  vec3 inner=mix(vec3(.45,.105,.16),vec3(1.,.49,.55),fill(m.y+4.4+t*t*2.));
  inner=mix(inner,vec3(1.,.95,.89),fill(top-m.y-1.65)*smoothstep(.3,.8,lips.x));
  skin=mix(skin,inner,fill(max(edge+.38,m.x-width)));
  skin+=.37*oval(m-vec2(2.6,-5.-lips.y*9.1),vec2(2.35,.73));
  if(y < -29. || x<6. || x>95.) return skin;

  float k=(x-46.)/28.2;
  float arc=max(0.,1.-k*k);
  float slant=1.45*k;
  float upper=(16.7+surprise*3.3)*pow(arc,.57)+slant;
  float lower=-(15.25+surprise*2.)*pow(arc,.67)+slant;
  float closed=mix(-7.+6.*k*k,4.4-10.*k*k,joy)+slant;
  upper=mix(upper,closed,blink);
  lower=mix(lower,closed,blink);
  skin=mix(skin,vec3(.83,.36,.43),.32*bloom2(vec2(x-46.,y-upper),vec2(31.,9.)));
  float brow=34.-5.8*pow(abs(x-43.)/25.,2.)+k*1.6+surprise*5.+joy*1.7;
  float browWeight=max(0.,1.-pow(abs(x-44.)/25.,2.));
  skin=mix(skin,vec3(.43,.235,.384),fill(abs(y-brow)-1.83*sqrt(browWeight))*fill(abs(x-44.)-25.));
  vec3 ink=vec3(.135,.052,.124);
  vec3 lash=mix(ink,vec3(.41,.12,.21),smoothstep(.55,1.19,abs(k)));
  float inside=fill(max(max(lower-y,y-upper),x-74.2))*fill(17.8-x)*(1.-smoothstep(.90,1.,blink));
  vec3 sclera=mix(vec3(1.,.975,.96),vec3(.73,.61,.72),.84*(1.-smoothstep(4.,10.,upper-y))+.14*abs(k));
  vec2 iris=vec2((x-44.3)*side,y-1.8)-gaze*vec2(6.8,4.3);
  iris/=vec2(17.9,20.1)*(1.-surprise*.16);
  vec3 eye=mix(sclera,amber(iris,side,upper-y),fill(length(iris)-1.));
  skin=mix(skin,eye,inside);
  float tear=fill(abs(y-lower+1.65)-.70)*(1.-smoothstep(.18,.84,abs(k)));
  skin+=vec3(.25,.26,.21)*tear*(1.-blink);
  float line=fill(abs(y-lower+.15)-.78)*smoothstep(.08,.81,k)*fill(abs(k)-.995);
  skin=mix(skin,vec3(.52,.19,.27),line*(1.-blink));
  float thick=(2.0+1.23*k)*pow(arc,.32)+.48;
  float lid=fill(abs(y-upper-1.1)-thick)*fill(abs(x-46.)-28.25);
  vec2 tip=vec2(73.,mix(3.,closed,blink));
  lid=max(lid,stroke(p,tip+vec2(-1.0,1.1),tip+vec2(11.,7.5),3.5));
  lid=max(lid,stroke(p,tip+vec2(-4.,mix(4.,1.,blink)),tip+vec2(3.,mix(12.8,8.,blink)),2.8));
  lid=max(lid,stroke(p,tip+vec2(-9.,mix(8.,2.,blink)),tip+vec2(-4.,mix(15.5,9.,blink)),1.8));
  lid=max(lid,stroke(p,tip+vec2(.5,-1.),tip+vec2(8.,.8),1.75));
  lid=max(lid,fill(abs(y-(upper-2.4))-1.5)*smoothstep(.8,.98,k)*fill(x-74.3)*(1.-blink));
  for(int i=0;i<4;i++){
    float f=float(i);
    vec2 root=vec2(60.+3.1*f,upper+1.);
    lid=max(lid,stroke(p,root,root+vec2(3.+f,8.-f),1.05));
    vec2 base=vec2(60.+3.*f,lower);
    lid=max(lid,(1.-blink)*stroke(p,base,base+vec2(2.+.38*f,-3.+.3*f),.61));
  }
  skin=mix(skin,lash,lid);
  skin+=vec3(.32,.16,.15)*lid*bloom2(p-vec2(57.,upper+1.7),vec2(7.,1.15));
  float crease=fill(abs(y-(upper+7.6))-.58)*(1.-smoothstep(.39,.83,abs(k)))*(1.-blink);
  skin=mix(skin,vec3(.64,.255,.29),.75*crease);
  return skin;
}
`;
