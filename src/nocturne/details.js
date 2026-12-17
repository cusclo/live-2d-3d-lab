import * as T from 'three';
import {Forms,V,TAU} from './forms.js';

// All pieces use the same stage key light and inspection modes as the dress.
export function details(bones,u){
  const surfaces=[],hands=[],trails=[],arms=[];
  function mount(parent,f,colors){
    const geometry=f.build();
    const material=new T.ShaderMaterial({
      side:T.DoubleSide,uniforms:{...u,palette:{value:colors.map(hex=>new T.Color(hex).convertLinearToSRGB())}},
      vertexShader:`
        attribute float detail;
        varying float tag;
        varying vec3 n,p;
        varying vec2 st;
        void main(){
          tag=detail;st=uv;
          n=mat3(modelMatrix)*normal;
          p=(modelMatrix*vec4(position,1.)).xyz;
          gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
        }`,
      fragmentShader:`
        varying vec3 n,p;
        varying float tag;
        varying vec2 st;
        uniform vec3 palette[5],key,magic;
        uniform float night,warmth,mode,lightPower;
        void main(){
          vec3 N=normalize(n),v=normalize(cameraPosition-p);
          if(dot(N,v)<0.)N=-N;
          float l=dot(N,key);
          float edge=pow(1.-clamp(dot(N,v),0.,1.),2.);
          vec3 c=palette[int(tag+.5)]*(.83+.18*l);
          float glint=max(0.,dot(N,normalize(v+key)));
          if(tag<.5)c=mix(vec3(.86,.54,.495),vec3(1.,.89,.82),smoothstep(-.7,.94,l)*(.74+.26*dot(N,v)));
          if(tag<.5)c-=vec3(.065,.14,.13)*(edge+.59*(1.-smoothstep(.01,.27,st.y)));
          if(tag>1.5&&tag<3.5)c+=vec3(.34,.29,.19)*pow(glint,9.)+.19*smoothstep(.5,.87,abs(reflect(-v,N).y));
          if(tag>3.5)c+=.048*cos(st.x*19.)+.09*pow(glint,14.);
          c+=vec3(.14,.12,.24)*edge*night;
          vec3 d=magic-p;
          c+=vec3(1.,.76,.42)*lightPower*.003/(.023+dot(d,d));
          c*=vec3(1.+warmth*.062,1.-warmth*.021,1.-warmth*.125);
          if(mode==1.)c+=.18*pow(glint,32.);
          if(mode==2.)c=mix(vec3(.37,.31,.48),vec3(1.,.95,.89),.49+.46*l);
          if(mode==3.)c=vec3(.48,.79,.98);
          gl_FragColor=vec4(c,1.);
        }`
    });
    const mesh=new T.Mesh(geometry,material);
    parent.add(mesh);surfaces.push(mesh);
  }
  const palette=[0xffddce,0x3e3059,0xd09b54,0xfff2df,0xba9bd9];
  for(const sign of [-1,1]){
    const arm=sign<0?bones.forearmL:bones.forearmR;
    const cuff=new T.Group();
    arm.add(cuff);
    cuff.position.set(sign*.063,-.108,-.009);
    cuff.rotation.z=sign*.635;
    // Build a continuous tapered arm from sleeve to cuff in posed space.
    const tube=new Forms();
    const segments=32,sides=20;
    tube.grid(sides,segments,()=>V(0,0,0));
    mount(bones.root,tube,palette);
    const mesh=surfaces.at(-1);
    mesh.frustumCulled=false;
    const {position,normal}=mesh.geometry.attributes;
    const start=V(),elbow=V(),end=V(),a=V(),b=V(),p=V(),tangent=V(),n=V(),across=V(),axis=V(0,0,1);
    const path=new T.CatmullRomCurve3([start,a,elbow,b,end],false,'catmullrom',.48);
    arms.push(()=>{
      start.set(sign*.188,1.144-1.17425,-.045).applyMatrix4(bones.chest.matrixWorld);
      elbow.set(0,-.016,-.015).applyMatrix4(arm.matrixWorld);
      end.set(0,-.012,0).applyMatrix4(cuff.matrixWorld);
      a.lerpVectors(start,elbow,.66);
      b.lerpVectors(elbow,end,.39);
      for(let j=0;j<=segments;++j){
        const t=j/segments;
        path.getPoint(t,p);path.getTangent(t,tangent);
        across.crossVectors(axis,tangent).normalize();
        n.crossVectors(tangent,across);
        const r=.025+.011*(1.-t)+.0023*Math.sin(t*3*Math.PI)-.004*t*t;
        for(let i=0;i<=sides;++i){
          const k=j*(sides+1)+i,angle=i*TAU/sides;
          const x=Math.cos(angle),y=Math.sin(angle);
          const nx=x*across.x+y*n.x,ny=x*across.y+y*n.y,nz=x*across.z+y*n.z;
          position.setXYZ(k,p.x+r*nx,p.y+r*ny,p.z+r*nz);
          normal.setXYZ(k,nx,ny,nz);
        }
      }
      position.needsUpdate=normal.needsUpdate=true;
    });
    const sleeve=new Forms();
    const ruffle=(u,t)=>{
      const a=TAU*u;
      const r=.047+.007*t+(.004+.004*t)*Math.sin(a*12);
      return V(r*Math.cos(a),-.039*t+.003*Math.cos(a*12),r*Math.sin(a));
    };
    sleeve.grid(144,10,ruffle,1);
    for(const t of [.15,.92])sleeve.thread(Array.from({length:145},(_,i)=>ruffle(i/144,t)),.0011,2,180);
    const lace=new T.Group();
    bones.root.add(lace);
    mount(lace,sleeve,palette);
    const down=V(0,-1,0),dir=V();
    arms.push(()=>{
      path.getPoint(.054,lace.position);
      path.getTangent(.054,dir);
      lace.quaternion.setFromUnitVectors(down,dir);
    });
    const trim=new Forms();
    const ring=(a,y,r)=>V(r*Math.sin(a),y,r*Math.cos(a));
    trim.grid(80,16,(u,v)=>ring(TAU*u,.033-.074*v,.031+.019*(1-v)**3+.005*v*v+.003*Math.cos(TAU*u*10)*(1-v)),1);
    for(const h of [0,.33,.82,1]){
      trim.thread(Array.from({length:61},(_,j)=>ring(TAU*j/60,.033-.074*h,.032+.019*(1-h)**3+.005*h*h+.003*Math.cos(TAU*j/6)*(1-h))),.0014,2,90);
    }
    trim.grid(120,10,(u,v)=>ring(TAU*u,-.035-.019*v+.004*Math.sin(TAU*u*12)*v,.034+.01*v+.004*Math.cos(TAU*u*12)*v),4);
    trim.star(V(0,-.009,.038),.015,.023,4,2);
    trim.ellipsoid(V(0,-.009,.041),.0055,.007,.004,3);
    mount(cuff,trim,palette);
    const hand=new T.Group();
    cuff.add(hand);hand.position.y=-.034;
    hand.scale.setScalar(.91);
    hands.push(hand);
    const skin=new Forms();
    skin.ellipsoid(V(0,-.025,0),.032,.052,.016,0,32);
    skin.ellipsoid(V(0,0,0),.023,.034,.018,0,24);
    for(let j=0;j<4;j++){
      const x=(j-1.5)*.014*sign;
      const length=[.064,.071,.065,.051][j];
      const points=[0,.26,.56,.86,1].map(t=>V(x*(1+t*.32),-.053+.004*Math.abs(j-1)-length*t,-.002-(.007+j*.005)*t*t-j*.0015));
      const r=.0077-.00038*j;
      skin.thread(points,v=>r*(1.-.27*v),0,22,12);
      skin.ellipsoid(points.at(-1),r*.74,r*.74,r*.74,0,12);
    }
    const thumb=[V(-sign*.017,-.016,0),V(-sign*.031,-.033,-.007),V(-sign*.042,-.052,-.012),V(-sign*.044,-.064,-.018)];
    skin.thread(thumb,t=>.013-.006*t,0,24,12);
    skin.ellipsoid(thumb.at(-1),.007,.007,.007);
    mount(hand,skin,palette);

    const hair=new Forms();
    const point=(x,y,z)=>V(sign*x,y-1.32925,z-.00489);
    const pin=point(.114,1.542,.042);
    hair.star(pin,.021,.03,6,2,.14,sign*.78);
    hair.ellipsoid(pin.clone().add(V(sign*.003,0,.005)),.006,.007,.006,3);
    for(let j=0;j<2;j++){
      const line=[];
      for(let i=0;i<=24;i++){
        const v=i/24;
        const p=point(.114+.041*v,1.542-.062*v-(.021+.014*j)*Math.sin(v*Math.PI),.041-.069*v+.019*Math.sin(v*Math.PI));
        line.push(p);
        if(i%4===0)hair.ellipsoid(p,.002,.002,.002,3);
      }
      hair.thread(line,.0008,2);
    }
    const drop=point(.153,1.38,-.017);
    hair.thread([point(.155,1.48,-.026),point(.157,1.429,-.018),drop],.00085,2);
    hair.star(drop,.01,.019,4,2);
    hair.ellipsoid(drop.clone().add(V(0,0,.003)),.003,.004,.003,3);
    for(let j=0;j<4;j++){
      const curve=new T.CatmullRomCurve3([point(.088,1.52,.066),point(.106+j*.005,1.416,.047-j*.009),point(.087+j*.006,1.336,.06-j*.007),point(.116+j*.007,1.275,.084-j*.014),point(.094+j*.012,1.239-j*.012,.098-j*.015)]);
      hair.grid(18,58,(u,v)=>{
        const a=TAU*u;
        const r=(j<2?.011:.003)*Math.sin(v*3.14159)**.67;
        return curve.getPoint(v).add(V(r*Math.cos(a),.23*r*Math.cos(a),.52*r*Math.sin(a)));
      },4);
    }
    mount(bones.head,hair,palette);
    const garland=new Forms();
    for(let j=0;j<3;j++){
      const pts=[];
      for(let i=0;i<=50;i++){
        const t=i/50;
        const p=V(sign*(.13+.28*Math.sin(t*2.12)+j*.044),.61-t*(.78+j*.065),-.16-.19*Math.sin(t*5.+j*.4));
        pts.push(p);
        if(i%5===0)garland.ellipsoid(p,.0028,.0028,.0028,3);
        if(i>0&&i%10===0)garland.star(p,.012,.024,4,2,t);
      }
      garland.thread(pts,.001,2,90);
    }
    mount(bones.skirtHem,garland,palette);
    trails.push(surfaces.at(-1));
  }
  return {surfaces,hands,trails,updateArms:()=>arms.forEach(f=>f())};
}
