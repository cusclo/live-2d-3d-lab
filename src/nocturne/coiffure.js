import * as T from 'three';
import { Forms, V, TAU, clamp, lerp, randomStream } from './forms.js';

// A cross-section is a flattened spindle. The broad side turns with the
// scalp, then twists along the free length. Measurements here are in mm.
export function coiffure(mobile=false) {
  const hair = new Forms(), trinkets = new Forms(), silk = new Forms();
  const random = randomStream(121);
  const mm = (x,y,z)=>V(x*.001,y*.001,z*.001);
  let id = 1;
  function lock(points, widths, azimuth=0, twist=0, depth=.36) {
    const line = new T.CatmullRomCurve3(points.map(p=>mm(...p)),false,'catmullrom',.54);
    const w = new T.CatmullRomCurve3(widths.map((r,i)=>V(r,i,0)),false,'catmullrom',.42);
    const segments = points.length * (mobile?6:8);
    const fine = Math.max(...widths)<5;
    const rings=[];
    for(let j=0;j<=segments;++j) {
      const t=j/segments;
      const a=azimuth+twist*t + .075*Math.cos(t*TAU);
      const tangent=line.getTangent(t);
      const across=V(Math.cos(a),0,-Math.sin(a));
      const normal=tangent.clone().cross(across).normalize();
      across.crossVectors(normal,tangent).normalize();
      const r=Math.max(.085,w.getPoint(t).x)*.001;
      rings.push({p:line.getPoint(t), a:across.multiplyScalar(r), n:normal.multiplyScalar(depth*r)});
    }
    hair.grid(fine?8:mobile?16:24,segments,(u,v,i,j)=>{
      const {p,a,n} = rings[j];
      const angle=TAU*u;
      return p.clone().addScaledVector(a, Math.cos(angle)).addScaledVector(n, Math.sin(angle));
    },id++);
    // Separate overlapping locks along the convex side. Taper and release
    // each tip on a different arc instead of ending in one triangular wedge.
    if(Math.max(...widths)<14)return;
    const seed=id, fringe=points.at(-1)[1]>1370;
    for(let h=0;h<(fringe?5:3);h++){
      const offset=[-.54,.32,.79,-.92,.04][h];
      const phase=seed*3.87+h;
      const samples=rings.map(({p,a,n},j)=>{
        const v=j/segments, lift=Math.sin(Math.PI*v);
        const x=offset+.21*Math.sin(phase+v*4.6);
        const r=(h<2?.31:.085)*lift**.56;
        const center=p.clone().addScaledVector(a,x)
          .addScaledVector(n,Math.sqrt(Math.max(.01,1-x*x))+.09*lift);
        center.x+=.006*Math.cos(phase)*v**4;
        center.y-=(fringe?.007:.031)*Math.sin(phase)*v**5;
        center.z+=.006*lift*Math.sin(phase)+.004*v;
        return {center,b:a.clone().multiplyScalar(r),d:n.clone().multiplyScalar(r*1.42)};
      });
      hair.grid(h<2?(mobile?7:10):6,segments,(u,v,i,j)=>{
        const {center,b,d}=samples[j];
        return center.clone().addScaledVector(b,Math.cos(TAU*u)).addScaledVector(d,Math.sin(TAU*u));
      },id++);
    }
  }
  // Crown underlayer and volume at the rear
  hair.grid(128,36,(u,v)=>{
    const a=(u-.5)*TAU;
    const b=.001+v*(1.69-.38*Math.cos(a)+.13*Math.cos(2*a));
    const r=Math.sin(b);
    return mm(127*r*Math.sin(a),1455+156*Math.cos(b),-10+140*r*Math.cos(a));
  },0,true);

  for (let i=-10;i<=10;i++) {
    const a=i*.145, sn=Math.sin(a), cs=Math.cos(a), side=Math.sign(i)||1;
    const out=sn*(179+random()*29);
    const end=934+random()*140+Math.abs(sn)*17;
    const reach=145+random()*48;
    lock([[sn*12,1599,-17-cs*14],[sn*88,1575,-17-cs*89],[sn*121,1480,-15-cs*142],
      [sn*134,1360,-27-cs*145],[sn*167,1230,-58-cs*reach],[out,1110,-75-cs*reach],
      [out*.90,end+30,-89-cs*reach],[out*.78+side*8,end,-125-cs*reach]],
      [3,22,29,37,37,31,13,.1], Math.PI-a, side*.46, .45);
  }
  for(const s of [-1,1]) {
    for(let i=0;i<12;i++){
      const t=i/11, spiral=i*2.39;
      const f=Math.sin(spiral)*33;
      const z=-110+Math.cos(spiral)*50;
      const e=940+random()*178;
      const outer=201+81*t;
      lock([[s*94,1519,-53],[s*(142+t*12),1455,-86+f],[s*(148+t*45),1336,z],
        [s*(outer-19),1230+f,z-32],[s*(outer+27),1152+f,z-55],[s*(outer-13),e+30,z-35],
        [s*(outer-42+t*52),e,z+f]],
        [12,26,33-t*13,30-t*13,23-t*12,12,.1], s*(.5+t*.8),-s*(1.0+t*.5),.52);
    }
    for(let i=0;i<6;i++){
      const z=-55-i*18;
      lock([[s*125,1501,-50],[s*(167+i*2),1415,z],[s*(188+i*5),1319,z-7],
        [s*(299+i*6),1145+i*5,z-20],[s*(292+i*4),1073-i*9,z+10],[s*(257+8*i),1037-i*6,z+37]],
        [1,2,2.6,1.7,1,.05],s*.6,-s*.7);
    }
  }
  // Loose wisps break the silhouette and catch light along the part.
  lock([[-75,1561,78],[-51,1592,65],[-8,1615,50],[41,1601,52],[77,1572,58]],
    [.1,1.3,1.65,1,.1],-.3,.65,.6);
  lock([[14,1601,32],[-12,1614,47],[-61,1601,32],[-104,1565,31],[-121,1510,38]],
    [.1,.9,1.6,1.1,.1],-.1,-.97,.68);
  // Asymmetric part and curved, separated fringe above the brows
  lock([[-19,1607,16],[-22,1584,87],[-20,1535,126],[-9,1487,137],[10,1452,129],[31,1437,115]],
    [5,20,24,20,11,.05],-.08,.14,.37);
  lock([[-15,1608,19],[4,1588,79],[20,1546,119],[24,1491,130],[32,1464,120],[42,1451,109]],
    [4,19,23,17,9,.1],.17,.14,.36);
  lock([[-19,1607,12],[-39,1581,83],[-49,1539,114],[-43,1493,124],[-36,1464,121],[-9,1431,112]],
    [5,19,23,17,7,.08],-.39,.03);
  lock([[-15,1606,16],[24,1592,65],[51,1551,102],[58,1497,118],[66,1466,107],[80,1432,91]],
    [3,20,25,23,15,.1],.45,.15);
  lock([[-22,1608,13],[-60,1580,63],[-76,1537,94],[-74,1485,103],[-80,1446,88],[-76,1416,81]],
    [5,20,20,18,10,.1],-.66,.13);
  lock([[-23,1605,24],[-14,1575,101],[-7,1526,135],[-5,1475,145],[7,1439,129]],
    [2,5,5.8,2.8,.1],0,.3);
  lock([[-14,1608,21],[25,1588,83],[48,1542,123],[51,1501,129],[57,1472,123],[76,1444,102]],
    [2,3.4,3,2.7,2.2,.1],.44,.12);

  for(const s of [-1,1]){
    const L=(pts,w,a,t,d)=>lock(pts.map(([x,y,z])=>[s*x,y,z]),w,a*s,t*s,d);
    L([[4,1610,1],[67,1585,52],[100,1533,74],[107,1466,76],[100,1418,71],[79,1374,72]],
      [3,22,23,23,18,.1],.87,-.30);
    L([[6,1607,5],[88,1575,12],[123,1506,21],[120,1433,33],[113,1385,43],[118,1337,68]],
      [1,24,29,29,14,.1],1.18,-.52,.46);
    L([[64,1576,50],[94,1500,87],[95,1441,81],[88,1400,80],[64,1377,97]],
      [7,17,15,10,.1],.72,-.19);
    L([[86,1534,89],[90,1460,101],[90,1411,91],[77,1396,99]],
      [1,2.1,2.7,.1],.8,-.2);
    // Forward spirals sit in front of the shoulders
    L([[108,1501,42],[113,1447,49],[106,1367,84],[123,1291,104],[117,1249,119],[83,1204,125],[105,1167,145]],
      [12,22,24,23,18,11,.05],.84,-1.24,.47);
    L([[117,1504,18],[132,1422,40],[123,1369,64],[143,1281,90],[135,1228,112],[102,1188,123]],
      [8,19,18,19,14,.05],1.22,-1.28,.4);
    L([[109,1496,76],[97,1376,99],[114,1288,124],[107,1256,136],[68,1217,141],[79,1188,143]],
      [2,3.2,4.6,3,1.6,.1],.16,-.3);
    L([[109,1511,33],[141,1454,27],[155,1390,19],[204,1310,27],[242,1278,43]],
      [2,5,3,1.7,.1],.5,-.2);

    // A few fine curls separate from the main silhouette.
    L([[109,1481,68],[116,1403,84],[156,1346,53],[217,1313,31],[232,1257,36],[206,1229,51]],
      [.1,1.9,2.1,1.4,.93,.05],.61,-.74,.7);
    L([[127,1456,19],[144,1395,32],[193,1350,21],[211,1314,19],[202,1283,12]],
      [1,2.5,2.1,1.1,.05],.51,-.74,.7);
    L([[123,1477,42],[112,1364,96],[129,1290,126],[145,1246,114],[115,1203,139]],
      [1,1.4,2.1,1.7,.1],.56,-.57,.62);
    L([[91,1504,94],[93,1445,97],[86,1422,105],[77,1407,98]],
      [.6,1.6,1.4,.08],.57,-.44,.57);
    // Pleated velvet bows behind the temples, streamer piping & weighted tips
    for (let k=0;k<2;k++){
      const high=k===0;
      const path=(u,v)=>{
        const b=v*(high?1.3:1.04);
        const t=(u-.5)*(13+v*52);
        return mm(s*(122+Math.sin(b)*45+(high?-1:1)*t*.47),
          1501+(high?1:-1)*(v*52+6*Math.sin(v*3))+t*.63,-14-8*v+15*Math.sin(v*3.3)+5*Math.cos(2*TAU*u)*v);
      };
      silk.grid(32,14,path,1);
      for (const u of [.055,.945])
        trinkets.thread([0,.25,.5,.75,1].map(t=>path(u,t).add(V(0,0,.001))),.001,0,18);
    }
    for (let i=0;i<2;i++) {
      const spline=new T.CatmullRomCurve3([[131,1502,0],[142,1445,-5],[191+i*12,1373,12],[227+i*49,1255+i*56,2],[217+i*72,1200+i*54,-32]].map(([x,y,z])=>mm(x*s,y,z)));
      const ribbon=(u,v)=>{
        const p=spline.getPoint(v),a=v*5+i;
        const b=(u-.5)*(.018+.012*v);
        return p.add(V(Math.cos(a)*b,b*s*.28,Math.sin(a)*b));
      };
      silk.grid(10,44,ribbon,2);
      const end=ribbon(.5,1);
      trinkets.star(end,.013,.021,4,0,.19*s);
      trinkets.ellipsoid(end.clone().add(V(0,0,.004)),.0036,.005,.004,2);
    }
    for(let k=0;k<6;k++){
      const a=k*TAU/6;
      const pos=mm(s*(138+15*Math.cos(a)),1502+15*Math.sin(a),23);
      trinkets.ellipsoid(pos,.0031,.0031,.0031,1,10);
    }
    trinkets.star(mm(s*135,1502,21),.026,.037,4,0,-s*.32,s*.4);
    trinkets.ellipsoid(mm(s*138,1502,29),.009,.012,.009,2,16);
    // Graduated strings of pearls and suspended diamond drops
    for (let j=0;j<2;j++){
      const arc=[];
      for(let i=0;i<=14;i++){
        const u=i/14;
        const p=mm(s*(86+u*50),1485+u*19-(19+j*16)*Math.sin(u*Math.PI),112-74*u*u);
        arc.push(p);
        if(j===0 && i%2===0) trinkets.ellipsoid(p,.0024,.0024,.0024,1,8);
      }
      trinkets.thread(arc,.00076,0,22);
    }
    const anchor=mm(s*89,1485,115);
    trinkets.star(anchor,.016,.023,4,0,-s*.26,s*.6);
    trinkets.ellipsoid(anchor.clone().add(V(s*.001,0,.005)),.004,.005,.004,1);
    trinkets.star(mm(s*77,1501,122),.006,.009,4);
    trinkets.star(mm(s*102,1506,96),.006,.01,4,0,.52);
    const e=mm(s*137,1375,66);
    trinkets.thread([mm(s*138,1457,49),mm(s*136,1413,60),e],.00095);
    trinkets.star(e,.010,.020);
    trinkets.ellipsoid(e.clone().add(V(0,0,.004)),.003,.006,.003,2);
    trinkets.ellipsoid(mm(s*136,1411,60),.003,.005,.003,1);
  }
  // Three pearl festoons wrap around the back of the crown.
  for(let i=-1;i<=1;i++){
    const p=[];
    for(let j=0;j<=40;j++){
      const a=i*.85+(j/40-.5)*.85;
      const y=1.483-.044*Math.sin(Math.PI*j/40);
      const v=V(.155*Math.sin(a),y,-.021-.164*Math.cos(a));
      p.push(v);
      if(j%4===0)trinkets.ellipsoid(v,.0024,.0024,.0024,1,8);
      if(j===20)trinkets.star(v,.010,.022,4,0,0,-a);
    }
    trinkets.thread(p,.001,0,40);
  }
  return {hair:hair.build(),metal:trinkets.build(),silk:silk.build()};
}
