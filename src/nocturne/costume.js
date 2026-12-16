import { Forms, V, TAU, lerp } from './forms.js';

// Hem widths, height, number of folds and scallop depth per tier.
const tiers = [
  [.948,.704,14,.094,1],
  [.906,.637,29,.076,2],
  [.914,.534,18,.014,0],
  [.635,.473,38,.015,3],
];

function skirtPoint(layer,u,v){
  const [top,base,folds,lift]=tiers[layer];
  const a=(u-.5)*TAU,front=Math.cos(a);
  const wave=a*folds+.65*Math.sin(a*3.+v*3.)+.34*v;
  const ripple=Math.sin(wave)+.21*Math.cos(wave*2.)+.25*Math.sin(7.*a);
  const raise=lift*Math.pow(Math.max(0,front),8);
  const y=lerp(top,base,v)+v*v*(.010*ripple+raise+.006*Math.sin(a*3.+.7));
  // A shared envelope keeps the underskirts inside the overskirt at
  // every height, including the raised front opening.
  const k=Math.min(1,(.953-y)/.48);
  const envelope=.091+.357*(1-Math.pow(1-k,1.5));
  const inset=[.0,.035,.067,.109][layer];
  const r=envelope-inset+.007*Math.sin(12*a+4*y)+v*(.015*ripple+.028*v);
  return V(Math.sin(a)*r,y,front*r*.88-.011);
}

export function gown(){
  const cloth=new Forms(), braid=new Forms(), bow=new Forms();
  for(let i=0;i<4;i++){
    cloth.grid(i%2===0?288:432,26,(u,v)=>skirtPoint(i,u,v),tiers[i][4]);
    const hem=Array.from({length:241},(_,j)=>skirtPoint(i,j/240,.99));
    braid.thread(hem,i%2===0?.002:.0012,i%2===0?0:1,360,5);
  }
  // A separate closed slip keeps the dress continuous from low angles.
  cloth.grid(112,1,(u,v)=>skirtPoint(3,u,.69).lerp(V(0,.492,-.01),v),3);
  for(let j=0;j<10;j++){
    const arc=[];
    for(let i=0;i<=24;i++){
      const u=i/24, a=(j+u)*TAU/10;
      const p=skirtPoint(0, .5+a/TAU, .148+.244*Math.sin(Math.PI*u));
      p.x*=1.022;
      p.z=(p.z+.011)*1.022-.011;
      arc.push(p);
      if(i%3===0) braid.ellipsoid(p,.0024,.0024,.0024,1,8);
    }
    braid.thread(arc,.00095,0,24,4);
    const charm=arc[12];
    braid.star(charm,.012,.019,4,0,0,(j+.5)*TAU/10);
  }
  for (const s of [-1,1]){
    // Loops, gold selvage, and two separated tails
    const loop=(u,v)=>V(.064+s*(.088*v+.017*Math.sin(u*Math.PI)*v),
      .937+v*.019+s*(u-.5)*(.027+.052*v)+.012*Math.sin(3*u+.2)*v,
      .112+.039*Math.sin(v*Math.PI)+.008*Math.cos(11*u)-s*v*.033);
    const lower=(u,v)=>loop(u,v).add(V(-s*.012*v,-v*.035,-.011));
    bow.grid(24,18,lower,0);
    bow.grid(32,18,loop,0);
    const tail=(u,v)=>V(.064+v*(.041+s*.059)+(u-.5)*(.031+.019*v)+.013*Math.sin(6*v),
      .933-v*(s>0?.19:.227)-.014*v*Math.abs(2*u-1),.118+(.170-.044*s)*v+.032*Math.sin(v*3.1)+.005*Math.cos(6*u));
    bow.grid(18,30,tail,0);
    for(const fn of [loop,lower,tail]){
      for(const x of [.04,.96]){
        braid.thread(Array.from({length:20},(_,j)=>fn(x,j/19).add(V(0,0,.001))),.0014,0,24,5);
      }
    }
    braid.star(tail(.5,1),.014,.027,4,0,.12*s);
  }
  bow.ellipsoid(V(.065,.941,.115),.022,.022,.027,0);
  braid.star(V(.065,.941,.143),.03,.038,6,0,.24);
  braid.ellipsoid(V(.065,.941,.153),.011,.014,.008,2,16);
  return [cloth.build(),braid.build(),bow.build()];
}

export function neckline() {
  const gold=new Forms(),velvet=new Forms();
  // Pleated lace with a scalloped pearl edge framing the neckline.
  for(const s of [-1,1]){
    const edge=[];
    function lace(u,v){
      const x=.083*u, fold=Math.cos(TAU*u*9);
      return V(s*x,1.201+.037*u*u+v*(.012+.003*fold),
        .112-.062*u*u+.003*fold*(.4+v)-.012*v);
    }
    velvet.grid(108,8,lace,3);
    for(let k=0;k<=108;k++){
      const p=lace(k/108,1);
      edge.push(p);
      if(k%12===0)gold.ellipsoid(p,.0019,.0019,.0019,1,12);
    }
    gold.thread(edge,.00065,0,128,6);
  }
  // Multi-row collar with a cabochon and a free teardrop
  for(let row=0; row<2; row++){
    const p=[];
    for(let i=-30;i<=30;i++){
      const a=i*Math.PI/30;
      const v=V(.036*Math.sin(a),1.302-.018*row,.037*Math.cos(a)-.006);
      p.push(v);
      if(row===1 && i%2===0) gold.ellipsoid(v,.00155,.00155,.00155,1,8);
    }
    gold.thread(p,.00072,0,66,5);
  }
  for (const s of [-1,1]){
    const chain=[];
    for(let i=0;i<=24;i++){
      const a=i/24;
      const p=V(s*a*.084,1.225+.026*a*a,.079-.059*a*a);
      chain.push(p);
      if(i%3===0)gold.ellipsoid(p,.0028,.0028,.0028,1,10);
    }
    gold.thread(chain,.00092,0,24);
    gold.star(chain[9],.006,.012,4,0,.08*s);
    for(let i=0;i<4;++i){
      const x=.054+i*.012, y=1.182+.006*Math.sin(i*1.7);
      gold.star(V(s*x,y,.104-i*.0055),.0035,.007,4,0,.13*s*i);
    }
    // Tucked shoulder fans
    velvet.grid(14,60,(u,v)=>{
      const a=v*3.21-.06;
      const w=.007*Math.sin(v*51.)*u;
      return V(s*(.078+u*.033+w),1.191+Math.sin(a)*(.069+u*.016+w),.069*Math.cos(a)+.003+w);
    },1);
  }
  gold.star(V(0,1.293,.035),.016,.021,4);
  gold.ellipsoid(V(0,1.293,.039),.006,.007,.0045,2,18);
  gold.thread([V(0,1.283,.036),V(0,1.266,.044),V(0,1.248,.055)],.0011);
  gold.star(V(0,1.25,.056),.007,.014,4);
  gold.ellipsoid(V(0,1.248,.058),.003,.005,.002,1);
  gold.star(V(0,1.224,.08),.01,.018);
  gold.star(V(0,1.165,.12),.019,.026,6,0,.19);
  gold.ellipsoid(V(0,1.165,.125),.009,.013,.006,2,18);
  return [gold.build(),velvet.build()];
}

export function cuffs(s) {
  const gold=new Forms(),velvet=new Forms();
  const pos=(a,t,r)=>V(s*(.116+.473*t+.881*r*Math.cos(a)),1.212-.881*t+.473*r*Math.cos(a),r*Math.sin(a)-.006);
  // Two chains on each puff sleeve, with pearl stations.
  for(let j=0;j<2;j++){
    const arc=[];
    for(let i=0;i<=30;i++){
      const k=i/30, t=.046+(.028+j*.015)*Math.sin(k*Math.PI);
      const p=pos(.5+k*1.96,t,.080-.009*k-.007*j);
      arc.push(p);
      if(i%5===0)gold.ellipsoid(p,.0025,.0025,.0025,1,9);
    }
    gold.thread(arc,.00094,0,30);
    gold.star(arc[15],.005,.010,4,0,-.23*s);
  }
  velvet.grid(72,9,(u,v)=>pos(TAU*u,.075+.033*v,.016+.031*v),1);
  velvet.grid(72,3,(u,v)=>pos(TAU*u,.15-.004*v,.037-.018*v),1);
  velvet.grid(72,5,(u,v)=>pos(TAU*u,.106+.044*v,.0465-.010*v),1);
  for(const t of [.114,.146]){
    gold.thread(Array.from({length:41},(_,i)=>pos(i*TAU/40,t,t>.13?.0376:.0455)),.0011,0,46,6);
  }
  velvet.grid(84,9,(u,v)=>pos(TAU*u,.14+.037*v,.037+.011*v+v*.006*Math.cos(14*u*TAU)), 3);
  for(let i=0;i<20;i++) gold.ellipsoid(pos(i*TAU/20,.148,.042),.002,.002,.002,1,8);
  gold.star(pos(Math.PI/2,.138,.045),.011,.016,4,0,.48*s);
  return [gold.build(),velvet.build()];
}

export function wrist(s){
  const gold=new Forms(),velvet=new Forms();
  const p=(u,t,r)=>V(s*(.296-.451*t+.892*r*Math.cos(u*TAU)),.868+.89*t+.45*r*Math.cos(u*TAU),.004+r*Math.sin(u*TAU)-t*.063);
  velvet.grid(56,9,(u,v)=>p(u,.001+.064*v,.021+.006*v+.004*v*v*Math.sin(9*u*TAU)),1);
  velvet.grid(56,6,(u,v)=>p(u,.050+.024*v,.025+.008*v+.005*v*Math.sin(9*u*TAU)),3);
  for (const t of [.008,.043]) gold.thread(Array.from({length:37},(_,j)=>p(j/36,t,t>.01?.026:.022)),.001,0,36,5);
  for (let i=0;i<12;i++)gold.ellipsoid(p(i/12,.009,.022),.002,.002,.002,1,8);
  gold.star(p(.25,.027,.029),.011,.017,4,0,s*.46);
  gold.ellipsoid(p(.25,.027,.033),.004,.004,.004,2);
  return [gold.build(),velvet.build()];
}
