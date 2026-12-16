import * as T from 'three';

// Quadratic edge interpolant. Blend endpoint tangent-plane projections,
// sharing midpoints across triangles while keeping UV and skin seams.
export function refine(g) {
  const {position:p, normal:n, uv, skinIndex:joints, skinWeight:weights}=g.attributes;
  const pos=Array.from(p.array), normals=Array.from(n.array), tex=Array.from(uv.array);
  const ids=Array.from(joints.array), mass=Array.from(weights.array);
  const edges=new Map(), faces=[];
  const a=new T.Vector3(), b=a.clone(), u=a.clone(), v=a.clone();
  function mid(i,j){
    const key=Math.min(i,j)*p.count+Math.max(i,j);
    if(edges.has(key))return edges.get(key);
    const index=pos.length/3;
    edges.set(key,index);
    a.fromBufferAttribute(p,i);
    b.fromBufferAttribute(p,j).sub(a);
    u.fromBufferAttribute(n,i);
    v.fromBufferAttribute(n,j);
    a.addScaledVector(b,.5);
    if(u.dot(v)>.35)a.addScaledVector(u,-u.dot(b)*.125).addScaledVector(v,v.dot(b)*.125);
    pos.push(...a);
    normals.push(...u.add(v).normalize());
    tex.push((uv.getX(i)+uv.getX(j))*.5,(uv.getY(i)+uv.getY(j))*.5);
    const blend=new Map();
    for(const end of [i,j])for(let k=end*4;k<end*4+4;k++){
      blend.set(ids[k],(blend.get(ids[k])||0)+mass[k]);
    }
    const top=[...blend].sort((a,b)=>b[1]-a[1]).slice(0,4);
    const sum=top.reduce((s,pair)=>s+pair[1],0);
    for(let k=0;k<4;k++){
      ids.push(top[k]?.[0]??0);
      mass.push((top[k]?.[1]??0)/sum);
    }
    return index;
  }
  const tri=g.index.array;
  for(let k=0;k<tri.length;k+=3){
    const i=tri[k],j=tri[k+1],l=tri[k+2],x=mid(i,j),y=mid(j,l),z=mid(l,i);
    faces.push(i,x,z,x,j,y,z,y,l,x,y,z);
  }
  g.setIndex(faces);
  g.setAttribute('position',new T.Float32BufferAttribute(pos,3));
  g.setAttribute('normal',new T.Float32BufferAttribute(normals,3));
  g.setAttribute('uv',new T.Float32BufferAttribute(tex,2));
  g.setAttribute('skinIndex',new T.Uint16BufferAttribute(ids,4));
  g.setAttribute('skinWeight',new T.Float32BufferAttribute(mass,4));
}
