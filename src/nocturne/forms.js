import * as T from 'three';

export const TAU = 2 * Math.PI;
export const V = (x, y, z) => new T.Vector3(x, y, z);
export const { clamp, lerp, smoothstep } = T.MathUtils;

// All surfaces in a batch use the same shader. 'detail' is a per-vertex
// coordinate for the local pattern, such as lock number or gemstone type.
export class Forms {
  xyz = [];
  uv = [];
  detail = [];
  indices = [];

  grid(cols, rows, sample, detail = 0, reverse = false) {
    const start = this.xyz.length / 3;
    for (let j = 0; j <= rows; ++j) {
      for (let i = 0; i <= cols; ++i) {
        const u = i / cols, v = j / rows;
        const p = sample(u, v, i, j);
        this.xyz.push(p.x, p.y, p.z);
        this.uv.push(u, v);
        this.detail.push(typeof detail === 'function' ? detail(u, v) : detail);
        if (j && i) {
          const d = start + j * (cols + 1) + i;
          const c = d - 1, b = d - cols - 1, a = b - 1;
          if (reverse) this.indices.push(a,c,b, b,c,d);
          else this.indices.push(a,b,c, b,d,c);
        }
      }
    }
  }

  ellipsoid(p, w, h = w, d = w, type = 0, seg = 12) {
    this.grid(seg, Math.ceil(seg * .67), (u,v) => {
      const a = TAU * u, b = Math.PI * (v-.5);
      return V(p.x + w*Math.sin(a)*Math.cos(b), p.y + h*Math.sin(b), p.z + d*Math.cos(a)*Math.cos(b));
    }, type);
  }

  // Parallel transport keeps the cross-section continuous through vertical curves.
  thread(points, radius, type = 0, steps = 28, sides = 6) {
    const curve = new T.CatmullRomCurve3(points);
    const frames = curve.computeFrenetFrames(steps, false);
    const axis = curve.getSpacedPoints(steps);
    this.grid(sides, steps, (u,v,i,j) => {
      const r = typeof radius === 'function' ? radius(v) : radius;
      return axis[j].clone().addScaledVector(frames.normals[j], r*Math.cos(TAU*u))
        .addScaledVector(frames.binormals[j], r*Math.sin(TAU*u));
    }, type);
  }

  star(p, w, h = w, points = 4, type = 0, tilt = 0, yaw = 0) {
    const n = points * 2;
    const make = (x,y,z) => V(p.x+x*Math.cos(yaw)+z*Math.sin(yaw),p.y+y,p.z-x*Math.sin(yaw)+z*Math.cos(yaw));
    const tip = i => {
      const a = TAU*i/n + tilt;
      const t = i%2 ? (points === 4 ? .28 : .47) : 1;
      return make(w*Math.sin(a)*t, h*Math.cos(a)*t, 0);
    };
    // Split normals give each facet its own reflection.
    for (let i=0; i<n; i++) {
      const a = tip(i), b = tip(i+1);
      for (const s of [-1,1]) {
        const k = this.xyz.length / 3;
        this.xyz.push(...a, ...b, ...make(0,0,s*w*.29));
        this.uv.push(0,0, 1,0, .5,1);
        this.detail.push(type,type,type);
        this.indices.push(k, k+(s>0?2:1), k+(s>0?1:2));
      }
    }
  }

  build() {
    const g = new T.BufferGeometry();
    const set = (name, arr, size) => g.setAttribute(name, new T.Float32BufferAttribute(arr, size));
    set('position',this.xyz,3);
    set('uv',this.uv,2);
    set('detail',this.detail,1);
    g.setIndex(this.indices);
    g.computeVertexNormals();
    return g;
  }
}

export function randomStream(seed) {
  return () => {
    seed = (Math.imul(1664525,seed)+1013904223) >>> 0;
    return seed / 4294967296;
  };
}
