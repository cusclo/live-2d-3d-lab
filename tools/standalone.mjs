// Optional offline export. Run from the repository root with esbuild installed.
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const read = path => readFileSync(path,'utf8');
const files = {
  'assets/pages/starry-3d.jpg':'image/jpeg',
  'assets/3d/figure.bin':'application/octet-stream',
  'assets/3d/starry_3d_meta.json':'application/json',
  'assets/3d/starry_3d_rig.bin':'application/octet-stream',
  'assets/3d/starry_albedo_hd.webp':'image/webp',
  'assets/3d/portrait.webp':'image/webp',
  'assets/3d/nocturne.webp':'image/webp',
};
for(const id of ['starry','sakura','vampire']){
  files[id+'_live2d_real.html']='text/html;charset=utf-8';
  files['assets/pages/'+id+'-2d.jpg']='image/jpeg';
}
for(const view of ['front','head_front','profile_r','back']){
  files['blender_char/ref_'+view+'.png']='image/png';
}
const encoded=Object.entries(files).map(([path,mime])=>[path,mime,readFileSync(path).toString('base64')]);
const result=await build({
  entryPoints:['src/nocturne/main.js'], write:false, bundle:true, minify:true,
  target:'es2022', format:'iife',alias:{three:resolve('vendor/three/build/three.module.js'),
    'three/addons':resolve('vendor/three/examples/jsm')},
});
const runtime=`
/* ${read('vendor/three/LICENSE')} */
globalThis.embeddedStarryAssets=Object.fromEntries(${JSON.stringify(encoded)}.map(([path,type,data])=>{
  const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
  return [path,URL.createObjectURL(new Blob([bytes],{type}))];
}));
document.querySelectorAll('#boot nav a').forEach(a=>{
  a.href=globalThis.embeddedStarryAssets[a.getAttribute('href').slice(2)];
});
${result.outputFiles[0].text}`;
const html=read('index.html')
  .replace(/<link rel="stylesheet".*?>/,()=>'<style>'+read('src/nocturne/stage.css')+'</style>')
  .replace(/<script type="importmap".*?<\/script>/,'')
  .replace(/<script type="module".*?<\/script>/,()=>'<script>'+runtime.replace(/<\/script/gi,'<\\/script')+'</script>');
writeFileSync(process.argv[2]||'Starry.html',html);
