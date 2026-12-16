import * as T from 'three';
import { face } from './portrait.js';

const vertex = `
#include <skinning_pars_vertex>
attribute float detail;
uniform float clock, wind, impulse, lineSize, viewHeight;
varying vec2 tex;
varying float tag;
varying vec3 N, P, rest;
void main() {
  tex=uv; rest=position; tag=detail;
  vec3 transformed=position, objectNormal=normal;
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <skinning_vertex>
  #ifdef HAIR
    float k=clamp((1.47-position.y)*1.95,0.,1.);
    float f=clock*1.9+position.y*5.2+position.x*2.1;
    float breeze=wind*(.024*sin(f)+.008*sin(f*1.34+detail*.7));
    transformed.x+=k*k*(breeze+impulse*.053);
    transformed.z-=k*wind*(.019+.017*cos(f+1.3));
  #endif
  #ifdef SKIRT
    float k=clamp((.95-position.y)*2.25,0.,1.);
    float a=atan(position.x,position.z);
    transformed.x+=k*(.016*sin(clock*1.65+position.y*2.)*wind+.048*impulse);
    transformed.y+=k*k*wind*(.011*sin(a*3.+clock*2.1)+.009*cos(clock*1.6+a));
    transformed.xz*=1.+k*wind*.024*sin(clock*1.8+a*2.);
  #endif
  P=(modelMatrix*vec4(transformed,1.)).xyz;
  N=normalize(mat3(modelMatrix)*objectNormal);
  vec4 mv=viewMatrix*vec4(P,1.);
  #ifdef OUTLINE
    vec3 n=mat3(viewMatrix)*N;
    mv.xy+=n.xy*lineSize*min(.00185, -mv.z*2./(viewHeight*projectionMatrix[1][1]));
    mv.z-=.00047;
  #endif
  gl_Position=projectionMatrix*mv;
}
`;

const frag = `
uniform float clock, mode, night, warmth;
uniform vec3 color, lightDir, magic;
uniform float lightPower;
uniform mat4 lightSpace;
uniform sampler2D silhouette, lace;
uniform float fiber;
varying vec2 tex;
varying float tag;
varying vec3 N, P, rest;
#ifdef FACE
${face}
#endif

float occlusion(vec3 n) {
  vec3 q = (lightSpace * vec4(P + n*.00136,1.)).xyz*.5+.5;
  if (max(abs(q.x-.5),abs(q.y-.5))>.498) return 0.;
  vec2 stepUV=1./vec2(textureSize(silhouette,0));
  float sum=0.;
  for(int i=-1; i<=1; i++) for(int j=-1; j<=1; j++){
    float sampleZ=texture2D(silhouette,q.xy+vec2(i,j)*stepUV*1.47).r;
    sum+=smoothstep(.00035,.0028,q.z-sampleZ);
  }
  return sum/9.;
}
float rnd(vec2 p) {
  vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  p3+=dot(p3,p3.yzx+33.33);
  return fract((p3.x+p3.y)*p3.z);
}
float band(float x, float width) {
  float w=min(.14,max(fwidth(x)*.58,.00045));
  return 1.-smoothstep(width-w,width+w,abs(x));
}
float diamond(vec2 uv, float size) {
  vec2 d=sqrt(abs(uv));
  float dist=d.x+d.y;
  return 1.-smoothstep(size-.08,size+.08,dist);
}
vec3 stars(vec2 p, float s) {
  vec2 g=floor(p);
  float r=rnd(g);
  vec2 d=fract(p)-.23-.54*vec2(rnd(g+3.),rnd(g+7.));
  float phase=.8+.2*sin(clock*2.1+r*44.);
  float dotSize=length(d);
  float alpha=band(dotSize,(.02+.026*r)*s);
  alpha+=step(.87,r)*diamond(d*vec2(1.4,.82),.59*s);
  return mix(vec3(.67,.79,1.),vec3(1.,.79,.39),r)*alpha*phase;
}

// Per-family shading in display space. The analytic patterns use rest-space
// coordinates, so embroidery, glints and pleats move with the character.
void main(){
  #ifdef LACE
    vec4 fabric=texture2D(lace,tex);
    if(fabric.a<.44) discard;
  #endif
  vec3 n=normalize(N);
  if(!gl_FrontFacing) n=-n;
  vec3 view=normalize(cameraPosition-P);
  vec3 reflection=reflect(-view,n);
  float lit=dot(n,lightDir);
  float facing=max(0.,dot(n,view));
  float fres=pow(1.-min(1.,facing),3.);
  float halfDot=clamp(dot(n,normalize(view+lightDir)),0.,1.);
  float shadowed=occlusion(n);
  float sun=(.21+.79*smoothstep(-.12,.2,lit))*(1.-.83*shadowed);
  float soft=clamp(.61+.38*lit-.29*shadowed,0.,1.);
  float value=.53*sun+.47*soft;
  vec3 sky=mix(vec3(.48,.58,1.),vec3(.98,.62,.92),smoothstep(-.45,.58,n.x));
  float rim=pow(clamp(1.-facing,0.,1.),2.7)*(.23+.77*smoothstep(-.6,.85,n.y));
  vec3 c=color;
  vec3 edge=sky*(.08+.27*night)*rim;
  vec3 accent=vec3(1.,.68,.31);
  float gloss=0.;
  float metal=0.;
  #ifdef FACE
    float shade=clamp(shadowed*.46+.53*(1.-smoothstep(-.57,.42,lit)),0.,1.);
    float temple=smoothstep(.075,.114,abs(rest.x));
    c=mix(vec3(1.,.917,.864),vec3(.852,.574,.665),.79*shade+.21*temple);
    c+=vec3(.005,.037,.055)*smoothstep(1.38,1.473,rest.y);
    c+=.016*lit;
    c-=vec3(.044,.106,.092)*smoothstep(1.416,1.471,rest.y);
    c-=vec3(.02,.08,.053)*temple;
    c=portrait(c,rest,shade);
    if(tag>.5) c=mix(c,vec3(.99,.63,.62),.52);
    edge*=.66;
  #elif defined(HAIR)
    float x=cos(tex.x*6.283185);
    float v=tex.y;
    float variation=sin(tag*56.86);
    float strand=x*31.+tag*89.+sin(v*4.+tag)*1.4;
    float fiber1=sin(strand)+.53*sin(strand*2.49)+.42*sin(strand*4.86);
    float tip=1.-smoothstep(.97,1.40,rest.y);
    float inner=(1.-smoothstep(-.13,.065,rest.z))*(1.-smoothstep(1.19,1.55,rest.y));
    float lightness=clamp(.49*value+.18*soft+.28*smoothstep(1.19,1.61,rest.y)+.088*variation-.17*inner,0.,1.);
    vec3 dark=mix(vec3(.234,.141,.457),vec3(.267,.239,.605),tip);
    vec3 pale=mix(vec3(.783,.667,.923),vec3(.67,.764,1.),tip);
    c=mix(dark,pale,lightness);
    float sideLight=smoothstep(.45,.86,dot(n,normalize(vec3(1.0,.12,.09))));
    c+=vec3(.043,.116,.186)*sideLight*(.3+night*.7);
    c+=vec3(.076,.038,.028)*smoothstep(.44,1.,-n.x);
    c+=vec3(.09,.04,.042)*smoothstep(1.36,1.48,rest.y)*(1.-value);
    // Broken curved ribbons of light, narrow anisotropic threads, violet tips.
    float sweep=rest.y-1.526+.024*x*x*.29+.015*sin(view.y*2.)+.021*abs(rest.x)*6.+.005*variation;
    float ridges=.54+.46*cos(strand*.41);
    float breakup=.51+.34*ridges+.15*sin(strand*.94);
    float highlight=exp(-abs(sweep)*54.)*.31 + .52*band(sweep,.012*breakup)*breakup + .2*band(sweep+.017,.0019);
    highlight+=.36*exp(-abs(rest.y-1.173-.059*cos(rest.x*22.)+.034*variation)*47.)*breakup;
    float sheen=max(0.,dot(n,normalize(view+vec3(-.35,.45,1.))));
    c+=vec3(1.,.86,.87)*highlight*(.049+.096*sheen)*(.47+.53*value);
    if(tag>.5) {
      c+=.006*fiber1+.014*cos(strand*.26);
      c-=vec3(.105,.09,.08)*smoothstep(.85,.999,abs(x));
    }
    c+=vec3(.074,.174,.298)*pow(tip,2.)+sky*.13*fres;
    edge+=vec3(.64,.82,1.)*rim*.19;
    c+=vec3(.068,.052,.087)*pow(halfDot,28.);
    gloss=.3;
  #elif defined(SKIN)
    float shadow=clamp((1.-value)*.84+smoothstep(1.215,1.31,rest.y)*.47,0.,1.);
    c=mix(vec3(1.,.905,.835),vec3(.84,.474,.554),shadow);
    c+=vec3(.018,.018,.055)*n.y;
    c+=vec3(.075,.025,.02)*fres;
    gloss=.09;
  #elif defined(JEWEL)
    float shine=smoothstep(.25,.49,reflection.y)+.75*smoothstep(.28,.43,-reflection.y);
    shine+=.69*pow(max(0.,cos(reflection.x*9.+reflection.z*5.)),7.);
    c=mix(vec3(.52,.225,.101),vec3(1.,.827,.418),.17+.48*shine+.25*value);
    c+=vec3(.28,.311,.416)*smoothstep(.88,1.41,shine);
    c+=vec3(.55,.48,.36)*pow(halfDot,36.)+.17*fres;
    if(tag>.5) {
      c=mix(vec3(.56,.39,.74),vec3(1.,.98,.93),soft);
      if(tag>1.5) c=mix(vec3(.11,.09,.48),vec3(.31,.99,1.),.3*shine+.39*(1.-n.y));
      c+=vec3(.51,.62,.87)*smoothstep(.89,.94,halfDot)+fres*.38;
    }
    gloss=.92;
    metal=.84;
  #else
    float sheen=pow(halfDot,16.)*.12 + pow(halfDot,48.)*.22;
    float silk=pow(1.-facing,1.5)*.19;
    #ifdef SATIN
      c=tag<.5 ? vec3(.28,.22,.47) : vec3(.127,.09,.27);
      if(tag>2.5) c=vec3(.62,.52,.74);
      float u=abs(tex.x-.5);
      c+=.08*cos(tex.x*18.)+.08*sin(tex.y*5.);
      c=mix(c,vec3(.91,.738,.46),band(u-.431,.021)*.88);
      c+=vec3(.25,.23,.55)*band(u-.384,.019);
    #endif
    #ifdef LACE
      c*=.77+.34*fabric.r;
    #endif
    #ifdef STOCKING
      vec2 lines=(rest.xy+vec2(rest.z,.0))*vec2(29.,16.);
      vec2 f=abs(fract(vec2(lines.x+lines.y,lines.x-lines.y))-.5);
      c*=1.-.37*band(min(f.x,f.y),.032);
      c*=.56+.44*(1.-smoothstep(.28,.53,rest.y));
    #endif
    #if defined(SKIRT) && !defined(SATIN)
      float v=tex.y;
      float hem=min(1.-v,v);
      float r=tex.x*20.;
      float scallop=.085-.052*cos(r*6.28318);
      if(tag<1.5) {
        float d=sin(tex.x*24.+v*4.)*.061;
        c=mix(vec3(.091,.068,.222),vec3(.186,.149,.425),v+d);
        c+=vec3(.085,.035,.151)*exp(-abs(v-.69+d)*11.);
        c+=stars(tex*vec2(64.,12.),1.)*.89+stars(tex*vec2(144.,26.),.57)*.54;
        float trim=band(v-.954,.006)+band(v-.91,.003)+band(v-.805+scallop,.0042);
        trim+=diamond(vec2(fract(r)-.5,(v-.81)*3.7),.54);
        trim+=band(v-.894,.008)*band(fract(r*6.)-.5,.12);
        c=mix(c,vec3(1.,.799,.48),min(1.,trim));
        c*=.70+.3*smoothstep(.14,.59,v);
      } else {
        c=tag>2.5?vec3(.728,.64,.845):vec3(.567,.496,.792);
        c*=.61+.39*smoothstep(.19,.867,v);
        c+=.11*band(hem-.10,.023)+.19*band(hem-.035,.009);
        c+=.18*band(hem-.18+.074*sin(2.*r*6.283),.012);
      }
    #endif
    #ifdef VELVET
      vec3 pos=rest*vec3(56.,47.,57.);
      vec2 st=vec2(pos.x+pos.z*.43,pos.y);
      float brocade=sin(3.14*st.x+cos(3.14*st.y))*sin(3.14*st.y);
      c+=vec3(.028,.018,.048)*smoothstep(.35,.8,brocade);
      c+=stars(st*.42,.59)*.52;
      // Repeating goldwork and seed stitches along the velvet panels.
      float x=abs(rest.x), y=rest.y;
      float seam=x-.054-.15*(y-1.025)-1.04*(y-1.04)*(y-1.04);
      float border=smoothstep(.935,.96,y)*(1.-smoothstep(1.142,1.18,y))*step(x,.102);
      vec2 repeatUV=vec2((seam-.008)*88.,fract(y*34.)-.5);
      float stitch=band(seam,.00072)+.68*band(seam-.016,.00053);
      stitch+=.81*band(abs(repeatUV.x)+abs(repeatUV.y)-.47,.053);
      stitch+=.68*diamond(repeatUV,.27);
      c=mix(c,vec3(.98,.728,.448),min(1.,stitch)*border);
      c+=vec3(.13,.094,.15)*band(seam-.003,.00075)*border;
    #endif
    c*=mix(vec3(.49,.398,.69),vec3(1.15,1.04,1.18),value);
    c+=vec3(.45,.318,.61)*(sheen+silk)*(.54+.46*soft);
    c+=sky*.067*n.y;
    gloss=fiber;
  #endif
  // Optional microfacet highlights for the figurine material.
  if(mode==1.) {
    float rough=mix(.71,.24,gloss);
    float a2=pow(rough,4.);
    float den=halfDot*halfDot*(a2-1.)+1.;
    float D=a2/(3.14159*den*den);
    float k=pow(rough+1.,2.)*.125;
    float nl=max(0.,lit);
    float G=nl/(mix(nl,1.,k)*mix(facing,1.,k)*4.);
    vec3 spec=mix(vec3(.043),c,metal)*D*G*(1.-shadowed);
    c=sqrt(max(vec3(0.),c*c*(.41+.59*soft)+spec));
    c+=fres*sky*.15;
  }
  vec3 delta=magic-P;
  c+=edge;
  float contour=pow(1.-clamp(facing,0.,1.),2.1);
  c+=night*contour*vec3(.105,.225,.389)*smoothstep(.0,.7,n.x);
  c+=night*contour*vec3(.22,.10,.041)*smoothstep(.25,.91,-n.x);
  c+=lightPower*vec3(1.,.47,.106)*.003/(.024+dot(delta,delta))*(.53+.47*dot(n,normalize(delta)));
  c*=vec3(1.+warmth*.045,1.-warmth*.032,1.-warmth*.14);
  if(mode==2.) c=mix(vec3(.415,.379,.546),vec3(1.,.947,.925),soft)+rim*.12;
  if(mode==3.) c=vec3(.46,.78,.97)*(.45+.55*soft);
  gl_FragColor=vec4(c,1.);
}
`;

export function paint(renderer, character, mobile) {
  const resolution=mobile?1024:2048;
  const depth=new T.WebGLRenderTarget(resolution,resolution);
  depth.depthTexture=new T.DepthTexture(resolution,resolution);
  const sun=new T.OrthographicCamera(-1,1,1,-1,.1,5);
  const shared={
    clock:0, wind:1, impulse:0, lineSize:1, viewHeight:900, mode:0, night:1, warmth:0,
    gaze:new T.Vector2(), lids:new T.Vector2(), lips:new T.Vector3(.9,0,0), joy:0,
    magic:new T.Vector3(), lightPower:0, lightSpace:new T.Matrix4(),
    lightDir:new T.Vector3(), silhouette:depth.depthTexture,
  };
  const uniforms=Object.fromEntries(Object.entries(shared).map(([key,value])=>[key,{value}]));
  const inks=[], surfaces=[], shadows=new Map();
  function style(mesh,kind,tint=0x332749, line=0, fiber=.45) {
    const bits=Object.fromEntries(kind.split(' ').map(name=>[name,1]));
    const dye=new T.Color(tint).convertLinearToSRGB();
    const common={...uniforms, color:{value:dye},fiber:{value:fiber},lace:{value:mesh.material.map}};
    const mat=new T.ShaderMaterial({uniforms:common,defines:bits,vertexShader:vertex,fragmentShader:frag,side:T.DoubleSide});
    mesh.material=mat;
    mesh.frustumCulled=false;
    surfaces.push(mesh);
    if (!mesh.geometry.attributes.detail) mat.defaultAttributeValues.detail=[0];
    const motion=bits.HAIR?'HAIR':bits.SKIRT?'SKIRT':'BASE';
    if (!shadows.has(motion)) {
      const shade=new T.ShaderMaterial({uniforms,defines:{[motion]:1},vertexShader:vertex,
        fragmentShader:'void main(){gl_FragColor=vec4(1.);}',side:T.DoubleSide,colorWrite:false});
      shade.defaultAttributeValues.detail=[0];
      shadows.set(motion,shade);
    }
    mesh.shadowPaint=shadows.get(motion);
    mesh.surfacePaint=mat;

    if(line>0){
      const u={...common,lineSize:{value:line},ink:{value:new T.Color(bits.FACE||bits.SKIN?0x743e59:bits.HAIR?0x432d6c:0x231530).convertLinearToSRGB()}};
      const pen=new T.ShaderMaterial({uniforms:u,defines:{...bits,OUTLINE:1},vertexShader:vertex,
        fragmentShader:'uniform vec3 ink; void main(){gl_FragColor=vec4(ink,1.);}',side:T.BackSide});
      pen.defaultAttributeValues.detail=[0];
      const copy=mesh.clone(false);
      copy.material=pen;
      copy.name=mesh.name+' Ink';
      mesh.parent.add(copy);
      inks.push({copy,mesh,line});
    }
    return mesh;
  }
  function light(angle,height) {
    const dir=uniforms.lightDir.value;
    dir.set(Math.sin(angle),.94,Math.cos(angle)).normalize();
    sun.position.copy(dir).multiplyScalar(2.6);
    sun.position.y+=.89;
    sun.lookAt(0,.89,0);
    sun.updateMatrixWorld();
    uniforms.lightSpace.value.multiplyMatrices(sun.projectionMatrix,sun.matrixWorldInverse);
    uniforms.viewHeight.value=height;
    const mode=uniforms.mode.value;
    for(const entry of inks) entry.copy.visible=false;
    for(const mesh of surfaces) mesh.material=mesh.shadowPaint;
    renderer.setRenderTarget(depth);
    renderer.render(character,sun);
    renderer.setRenderTarget(null);
    for(const mesh of surfaces) {
      mesh.material=mesh.surfacePaint;
      mesh.material.wireframe=mode===3;
    }
    for(const {copy,mesh,line} of inks){
      copy.visible=mesh.visible && (mode===0 || mode===2) && uniforms.lineSize.value>0;
      copy.material.uniforms.lineSize.value=line*uniforms.lineSize.value;
    }
  }
  return {style, light, uniforms, surfaces};
}
