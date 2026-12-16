import { refine } from './refine.js';
import { asset } from './assets.js';
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { gown, neckline, cuffs, wrist } from './costume.js';
import { paint } from './shading.js';
import { headGeometry } from './portrait.js';
import { coiffure } from './coiffure.js';
import { animateRig } from './motion.js';

function fabric(name) {
  if (/Skin/.test(name)) return ['SKIN',0xffddcc,.87];
  if (/Gold|Tentacle_Glow/.test(name)) return ['JEWEL'];
  if (/Tights/.test(name)) return ['STOCKING',0x76567f,.68];
  if (/Lace/.test(name)) return ['LACE',/Dark/.test(name)?0x352452:0xd6c3fb,0];
  if (/Boot/.test(name)) return ['BOOT',/Sole|Heel/.test(name)?0x281e33:0x2c2142,.65,.78];
  if (/Placket/.test(name)) return ['VELVET',0x9378be,.42];
  if (/Boning|Ribbon/.test(name)) return ['CORD',0x291844,.43,.67];
  if (/Tentacle_Sucker/.test(name)) return ['CORD',0xb794d3,.37];
  return ['VELVET',0x302151,.8,.39];
}

export async function makeCharacter(renderer, mobile) {
  const {scene:root}=await new GLTFLoader().loadAsync(asset('assets/3d/nocturne.glb'));
  root.updateMatrixWorld(true);
  const bones={}, rest={}, meshes=[], trails=[];
  const {style,light,uniforms:u,surfaces}=paint(renderer,root,mobile);
  root.traverse(o=>{
    if(o.isBone) {
      bones[o.name]=o;
      const world=o.getWorldQuaternion(new T.Quaternion());
      rest[o.name]={world,pre:o.quaternion.clone().multiply(world.clone().invert())};
    }
    if(o.isMesh) meshes.push(o);
  });
  for (const mesh of meshes){
    if(mesh.name.startsWith('Tentacle_')){mesh.visible=false;trails.push(mesh);}
    if(mesh.name==='Neck_Mesh'){
      const p=mesh.geometry.attributes.position;
      for(let i=0;i<p.count;i++){
        const blend=T.MathUtils.smoothstep(p.getY(i),1.267,1.30);
        p.setY(i,p.getY(i)+.071*blend);
        p.setZ(i,p.getZ(i)+.009*blend);
      }
      mesh.geometry.computeVertexNormals();
    }
    if(/^(Arm_|Hand_Palm|Neck_Mesh|Leg_Tights|PuffSleeve|Boot_Upper|Outfit_CorsetBodice)/.test(mesh.name)){
      refine(mesh.geometry);
    }
    style(mesh,...fabric(mesh.material.name));
  }

  function add(parent,name,geometry,kind,line=0) {
    const mesh = new T.Mesh(geometry);
    parent.add(mesh);
    mesh.name=name;
    style(mesh,kind,0x4c336b,line);
  }
  const head=new T.Group();
  add(head,'Porcelain',headGeometry(),'FACE',1.12);
  const {hair,metal,silk}=coiffure(mobile);
  add(head,'Lavender',hair,'HAIR',0);
  add(head,'Filigree',metal,'JEWEL');
  add(head,'Velvet',silk,'SATIN');
  bones.Head.attach(head);

  const skirt=new T.Group();
  const [cloth, braid, bow]=gown();
  add(skirt,'Galaxy',cloth,'SKIRT',.58);
  add(skirt,'Embroidery',braid,'SKIRT JEWEL');
  add(skirt,'Bow',bow,'SKIRT SATIN');
  bones.Hips.attach(skirt);
  function finery(bone,[chain,satin]){
    const ornament=new T.Group();
    add(ornament,bone+' Trim',chain,'JEWEL');
    add(ornament,bone+' Folds',satin,'SATIN');
    bones[bone].attach(ornament);
  }
  finery('Chest',neckline());
  finery('UpperArm_L',cuffs(1));
  finery('UpperArm_R',cuffs(-1));

  finery('LowerArm_R',wrist(-1));
  finery('LowerArm_L',wrist(1));

  const pose=animateRig(root,bones,rest,u);
  return {root,light,pose,u,surfaces,bones,trails};
}
