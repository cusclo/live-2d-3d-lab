import { asset } from './assets.js';
const paths={
  stars:'M12 2Q13.7 10.4 21 12Q13.7 13.5 12 22Q10.4 13.5 3 12Q10.4 10.4 12 2ZM19 2V7M16.5 4.5H21.5M4 16V20M2 18H6',
  camera:'M4 6.6H7L8.6 4H15.4L17 6.6H20Q22 6.6 22 9V18Q22 20 19.7 20H4.3Q2 20 2 18V9Q2 6.6 4 6.6ZM16.1 13A4.1 4.1 0 1 1 7.9 13A4.1 4.1 0 1 1 16.1 13Z',
  expand:'M3 9V4H9M15 4H21V9M21 15V20H15M9 20H3V15',
  focus:'M3 8V5Q3 3 5 3H8M16 3H19Q21 3 21 5V8M21 16V19Q21 21 19 21H16M8 21H5Q3 21 3 19V16M16.5 12A4.5 4.5 0 1 1 7.5 12A4.5 4.5 0 1 1 16.5 12Z',
  happy:'M21.5 12A9.5 9.5 0 1 1 2.5 12A9.5 9.5 0 1 1 21.5 12ZM8 14.5Q12 19 16 14.5M8.5 9.5V10M15.5 9.5V10',
  light:'M17 12A5 5 0 1 1 7 12A5 5 0 1 1 17 12ZM12 2V4M12 20V22M2 12H4M20 12H22M5 5L6.4 6.4M17.6 17.6L19 19M5 19L6.4 17.6M17.6 6.4L19 5',
  tuning:'M5 3V10M5 16V21M12 3V6M12 12V21M19 3V13M19 19V21M2.6 13A2.4 2.4 0 1 0 7.4 13A2.4 2.4 0 1 0 2.6 13ZM9.6 9A2.4 2.4 0 1 0 14.4 9A2.4 2.4 0 1 0 9.6 9ZM16.6 16A2.4 2.4 0 1 0 21.4 16A2.4 2.4 0 1 0 16.6 16Z',
  layers:'M12 2L22 7L12 12L2 7ZM2 12L12 17L22 12M2 17L12 22L22 17',
  hide:'M2 12Q12 -2 22 12Q12 26 2 12ZM15 12A3 3 0 1 1 9 12A3 3 0 1 1 15 12Z',
  music:'M9 18V6L20 3V15M9 18Q9 21 5 21C.5 21 2 16 6 16Q9 16 9 18M20 15Q20 18 16 18C11.5 18 13 13 17 13Q20 13 20 15M9 9L20 6',
  mute:'M9 18V6L20 3V10M9 18Q9 21 5 21C.5 21 2 16 6 16Q9 16 9 18M9 9L20 6M15 14L21 20M15 20L21 14',
  orbit:'M6 17C-2 14 2 8 9 7M15 7C26 9 24 16 13 17H9.5M13 14L9 17L13 20M12 3V11M12 12V12.2',
  pause:'M8 5V19M16 5V19',
  play:'M7 4L19 12L7 20Z',
  reset:'M4 5V10H9M4.3 10A8 8 0 1 1 5 16',
  close:'M5 5L19 19M5 19L19 5',
  idle:'M16 7A4 4 0 1 1 8 7A4 4 0 1 1 16 7ZM4.5 20A7.5 6 0 0 1 19.5 20',
  wave:'M5 8L8 13L4 6Q3 4 5 4L10 10L7 4Q6.8 2 9 3L13 9L12 5Q12 3 14 4L18 11L18.5 9C19 7 22 7 21 10L20 16C18 23 10 23 6.5 17L3 10Q1 7 5 8ZM17 2L20 4M2 16L4 19',
  turn:'M12 9C0 -4 -1 12 8 13C1 14 7 24 12 15C17 24 23 14 16 13C25 12 24 -4 12 9ZM12 9V16M10 4L12 7L14 4',
  drag:'M5 12L2 9L5 6M2 9H7M19 12L22 9L19 6M22 9H17M10 14V5C10 3 13 3 13 5V12L17 13Q20 14 19 17L18 21H10L6 15C5 13 7 12 8 13L10 14Z',
  arrow:'M4 12H20M14 6L20 12L14 18',
};
export const icon=name=>`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
const mark=`<svg class="mark" viewBox="0 0 48 48" aria-hidden="true" fill="none">
  <circle cx="24" cy="24" r="16" stroke-width=".85" stroke-dasharray="21 5"/>
  <ellipse cx="24" cy="24" rx="22" ry="8" transform="rotate(-36 24 24)" stroke-width=".9"/>
  <path fill="currentColor" stroke="none" d="M24 1Q26 21 40 24Q26 26 24 47Q22 26 8 24Q22 21 24 1"/>
  <path d="M11 7V14M7.5 10.5H14.5M37 34V40M34 37H40" stroke-width="1.1"/>
</svg>`;
const tools=[['focus','镜头'],['happy','表情'],['light','场景'],['layers','模型'],['tuning','调节']];
const poses=[['star','摘星','stars'],['idle','静候','idle'],['wave','挥手','wave'],['turn','回眸','turn']];
const works=[
  ['Starry Gothic','starry','starry_live2d_real.html'],
  ['Crimson Moon','vampire','vampire_live2d_real.html'],
  ['Sakura','sakura','sakura_live2d_real.html'],
];
const refs=['front','head_front','profile_r','back'];
export const $=id=>document.getElementById(id);

export function controls(s,dispatch){
  const button=(id,name,svg,caption='')=>`<button id="${id}" aria-label="${name}" title="${name}">${icon(svg)}${caption}</button>`;
  const options=(key,choices,cls='')=>`<div class="choices ${cls}">${choices.map(([val,label,symbol])=>
    `<button data-field="${key}" data-value="${val}">${symbol?icon(symbol):''}${label}</button>`).join('')}</div>`;
  const check=(id,name)=>`<label class="switch">${name}<input type="checkbox" id="${id}" data-field="${id}"></label>`;
  const slide=(id,name,min,max,step=1)=>`<label class="slide">${name}<input type="range" id="${id}" data-field="${id}" min="${min}" max="${max}" step="${step}"><output for="${id}"></output></label>`;
  const panels=[
    options('shot',[['hero','主镜头'],['full','全身'],['face','肖像'],['detail','裙摆'],['side','侧面'],['back','背面']])+
      check('orbit','自动环绕')+slide('rate','转速',.1,1,.05)+button('performPanel','观看演出','play','观看演出 · 22s'),
    options('expr',[['smile','浅笑'],['happy','欢笑'],['wink','眨眼'],['open','惊喜']])+check('track','视线跟随')+check('auto','呼吸与眨眼'),
    options('stage',[[0,'星夜湖畔'],[1,'暮色余晖'],[2,'柔光影棚']],'scenes')+
      slide('angle','主光方向',-120,120)+check('extra','星链披饰'),
    options('mode',[[0,'赛璐璐'],[1,'手办'],[2,'白模'],[3,'线框']])+check('bones','骨骼')+
      check('reference','对照原画')+options('pose',[['base','自然展开'],['idle','放松站姿']])+
      '<p id="stats"></p><p id="fps"></p>',
    slide('yaw','转头',-32,32)+slide('pitch','俯仰',-20,20)+slide('roll','歪头',-20,20)+slide('wind','风力',0,2,.05)+slide('line','描边',0,2,.05)+check('hd','高清渲染')+'<button id="neutral">恢复调节参数</button>'
  ];
  $('hud').innerHTML=`
    <header>
      <div class="brand">${mark}<span>Live Lab</span></div>
      <nav class="tabs" aria-label="作品类型"><button id="three" aria-current="page">3D 舞台</button>${globalThis.embeddedStarryAssets ? '' : '<a href="./frost-arc-iv.html">Frost Arc IV</a>'}<button id="two">Live2D</button></nav>
      <div class="actions">
        ${button('music','播放音乐','mute')}
        ${button('hide','隐藏界面 (H)','hide')}
        ${button('fullscreen','全屏','expand')}
        ${button('shot','保存无界面照片','camera','<span>拍照</span>')}
      </div>
    </header>
    <section id="signature">
      <div class="series"><i></i> NOCTURNE <i></i></div>
      <h1>Starry<sup>✦</sup></h1>
      <p>星夜咏叹调</p>
      ${button('perform','观看演出','play','观看演出')}
    </section>
    <nav class="tools" aria-label="工作台">${tools.map(([name,label])=>button(name,label,name,`<span>${label}</span>`)).join('')}</nav>
    <aside id="drawer" class="glass" hidden>
      <div class="heading"><h2 id="panelTitle"></h2>${button('close','关闭面板','close')}</div>
      ${panels.map((html,i)=>`<div id="panel-${i}" hidden>${html}</div>`).join('')}
    </aside>
    <aside id="referenceCard" class="glass" hidden>
      <div class="heading"><h2>原画对照</h2>${button('closeRef','关闭对照','close')}</div>
      <img id="drawing" alt="Starry 角色设定图">
      ${options('ref',[[0,'正面'],[1,'脸部'],[2,'侧面'],[3,'背面']],'four')}
    </aside>
    <footer>
      <div class="hint" title="按住 Shift 拖动调整高度 · 双击复位">${icon('drag')}<span>拖动旋转　·　滚轮缩放</span></div>
      <div class="poses glass">${options('pose',poses)}</div>
      <div class="playback">
        ${button('reset','恢复主镜头 (R)','reset')}
        ${button('spin','自动环绕','orbit')}
        ${button('pause','暂停动画 (空格)','pause')}
      </div>
    </footer>
    <dialog id="gallery" class="glass">
      <div class="heading"><h2>Live2D 作品</h2>${button('exitGallery','关闭作品集','close')}</div>
      <div class="works">${works.map(([name,img,url])=>`<a href="${asset(url)}"><img alt="" loading="lazy" src="${asset('assets/pages/'+img+'-2d.jpg')}"><span>${name} ${icon('arrow')}</span></a>`).join('')}</div>
    </dialog>
    <div id="notice" role="status"></div>`;
  document.body.insertAdjacentHTML('beforeend',button('reveal','显示界面 (H)','hide')+
    `<div id="tourBar">${button('finish','退出演出','close','退出演出')}<i id="progress"></i></div>`);
  let opened=-1, previousRef=-1;
  function panel(i){
    opened=i;
    $('drawer').hidden=i<0;
    tools.forEach(([id,name],j)=>{
      $(id).setAttribute('aria-expanded',i===j);
      $('panel-'+j).hidden=i!==j;
      if(i===j) $('panelTitle').textContent=name;
    });
  }
  function sync(){
    document.body.classList.toggle('paper',s.stage===2);
    document.body.classList.toggle('closeup',s.shot==='detail'||s.shot==='face'||s.shot==='custom');
    document.body.classList.toggle('clean',s.hidden);
    document.body.classList.toggle('compare',s.reference);
    document.querySelectorAll('[data-field]').forEach(el=>{
      const key=el.dataset.field;
      if(el.tagName==='BUTTON')el.setAttribute('aria-pressed',String(s[key])===el.dataset.value);
      else if(el.type==='checkbox') el.checked=s[key];
      else {
        el.value=s[key];
        el.nextElementSibling.textContent=Number(el.step)===1?el.value+'°':s[key].toFixed(2);
      }
    });
    for(const [id,key,name,a,b] of [['pause','paused','动画','pause','play'],['music','music','音乐','mute','music']]){
      $(id).innerHTML=icon(s[key]?b:a);
      const playing=key==='paused'?!s[key]:s[key];
      $(id).setAttribute('aria-label',$(id).title=(playing?'暂停':'播放')+name);
      $(id).setAttribute('aria-pressed',playing);
    }
    $('spin').setAttribute('aria-pressed',s.orbit);
    $('referenceCard').hidden=!s.reference;
    if(s.reference && previousRef!==s.ref){
      $('drawing').src=asset('blender_char/ref_'+refs[s.ref]+'.png');
      previousRef=s.ref;
    }
  }
  // Move the reference card clear of the feature under inspection.
  const card=$('referenceCard');
  const grip=card.querySelector('.heading');
  let drag;
  grip.onpointerdown=e=>{
    if(e.target.closest('button'))return;
    const box=card.getBoundingClientRect();
    drag=[e.clientX-box.left,e.clientY-box.top];
    grip.setPointerCapture(e.pointerId);
  };
  grip.onpointermove=e=>{
    if(!drag)return;
    const x=Math.max(0,Math.min(innerWidth-card.offsetWidth,e.clientX-drag[0]));
    const y=Math.max(0,Math.min(innerHeight-card.offsetHeight,e.clientY-drag[1]));
    Object.assign(card.style,{left:x+'px',top:y+'px',right:'auto',bottom:'auto',transform:'none'});
  };
  grip.onlostpointercapture=()=>drag=null;
  window.addEventListener('resize',()=>card.removeAttribute('style'));
  tools.forEach(([name],i)=>$(name).onclick=()=>panel(opened===i?-1:i));
  $('close').onclick=()=>panel(-1);
  $('gallery').onclick=e=>{if(e.target===$('gallery'))$('gallery').close();};
  $('exitGallery').onclick=()=>$('gallery').close();
  $('two').onclick=()=>{panel(-1);$('gallery').showModal();};
  for(const id of ['finish','perform','performPanel','shot','spin','reset','fullscreen','music','hide','reveal','pause','closeRef','neutral','three']){
    $(id).onclick=()=>dispatch(id);
  }
  $('hud').addEventListener('click',e=>{
    const b=e.target.closest('button[data-field]');
    if(!b)return;
    const {field,value}=b.dataset;
    dispatch(field,typeof s[field]==='number'?Number(value):value);
    if(['shot','expr','stage'].includes(field)&&innerWidth<760)panel(-1);
  });
  $('drawer').addEventListener('input',e=>{
    const el=e.target;
    if(el.dataset.field)dispatch(el.dataset.field,el.type==='checkbox'?el.checked:Number(el.value));
  });
  window.addEventListener('keydown',e=>{
    if($('gallery').open||e.altKey||e.ctrlKey||e.metaKey)return;
    if(s.touring){if(e.key==='Escape'||e.code==='Space')dispatch('finish');return;}
    if(e.key==='Escape'){if(s.hidden)dispatch('reveal');else panel(-1);}
    if(e.target.tagName==='INPUT')return;
    if(e.code==='KeyH')dispatch('hide');
    if(e.code==='KeyR')dispatch('reset');
    if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();dispatch('pause');}
  });
  sync();
  return {sync,close:()=>panel(-1)};
}
