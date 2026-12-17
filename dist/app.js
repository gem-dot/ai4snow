/* The controller never uploads, fetches, infers pressure, or invokes a model. */
(() => {
'use strict';
const $=id=>document.getElementById(id), all=q=>[...document.querySelectorAll(q)];
const {N,FPS,evaluate,fixture,explain}=TurnLab, runs=fixture(), frames=runs.flat();
const results=runs.map(evaluate), notes=results.map((r,i)=>explain(r,i+1));
let frame=158, turn=-1, bones=false, playing=false, speed=1, raf=0;
const total=frames.length, last=total-1;
const fmt=(a)=> (a/1000).toFixed(2), dt=1000/FPS;
const show=(id,t)=>$(id).textContent=t;
const tag=i=>['早 2 帧','晚 8 帧','同帧到峰','画面遮挡'][i];
$('landscape').innerHTML=Powder.backdrop();
document.querySelector('.turns').innerHTML=results.map((r,i)=>'<button data-index="'+i+'" aria-pressed="false"><span class="turnName">第 '+(i+1)+' 弯</span><small>'+tag(i)+'</small></button>').join('');
function reply(kind,other=0){
  const n=notes[turn],r=results[turn];
  let title=n.title, answer=n.finding;
  if(kind==='next'){
    title=r.state==='uncertain'?'先拍清楚，再谈练习':'下一趟，先观察重复性';
    answer=n.drill;
  }else if(kind==='limit'){
    title='看得见位置，测不到压力';answer=n.caveat;
  }else if(kind==='compare'){
    title='第 '+(turn+1)+' 弯和第 '+(other+1)+' 弯';
    if(other===turn){title='你选的是同一个弯';answer='请换个弯比较，例如第 '+(turn===0?2:1)+' 弯。'}
    else if(!r.board||!results[other].board)answer='其中一弯缺少关键观测，不能比较时序。选前面三个信号完整的弯试试。';
    else answer='第 '+(turn+1)+' 弯'+n.subtitle+'；第 '+(other+1)+' 弯'+notes[other].subtitle+'。这是两个弯的差异，不代表进步或退步。';
  }else if(kind==='help'){
    title='这段示意只能回答逐弯问题';answer='可以问「两个峰值差几帧」「下一趟练什么」或「和第 3 弯比呢」。其他问题需要合适的素材或专业教练。';
  }
  show('result',title);show('answer',answer);
  all('[data-kind]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.kind===kind)));
}
function ask(q){
  if(/压力|受力|刃角|脚底|水平|打分|风险|危险|膝盖|受伤|压强/.test(q))return reply('limit');
  if(/比|区别|不一样|差异|相比/.test(q)){
    const m=q.match(/[1-4一二三四]/), other=m?'1234一二三四'.indexOf(m[0])%4:(turn===0?1:0);
    if(/[056789五六七八九]/.test(q))return reply('help');
    return reply('compare',other);
  }
  if(/练|建议|拍|改善|改进|下[一趟次]|纠正|怎么办/.test(q))return reply('next');
  if(/为什|证据|帧|慢|晚|早|时间|髋|板心|偏移|峰值|哪|几秒|遮挡|判断|分析|数据/.test(q))return reply('why');
  reply('help');
}
$('form').onsubmit=e=>{e.preventDefault();const value=$('question').value.trim();if(value){ask(value);$('question').value='';}};
all('[data-kind]').forEach(b=>b.onclick=()=>reply(b.dataset.kind));
const px=(i)=> +(6+i*608/(N-1)).toFixed(2);
const py=(v)=> +(176-151*v).toFixed(2);
function chart(){
  const r=results[turn];
  let html='';
  for (const p of [0,.25,.5,.75,1])html+='<path d="M6 '+py(p)+'h608" stroke="#dbe5ed" stroke-dasharray="'+(p?'4 5':'0')+'"/>';
  if(!r.board){
    const start=r.curves.hip.findIndex(v=>v===null),end=r.curves.hip.lastIndexOf(null);
    html+='<rect x="'+px(start)+'" width="'+(px(end)-px(start))+'" y="12" height="165" rx="4" fill="#e3ebf1"/><text x="'+px((start+end)/2)+'" y="104" font-size="23" font-weight="600" text-anchor="middle" fill="#46617a">缺失</text>';
  }
  for(const key of ['board','hip']){
    const signal=r.curves[key], color=key==='board'?'#0966ad':'#db4b17';
    const d=signal.map((v,j)=>v===null?'':((j===0||signal[j-1]===null?'M':'L')+px(j)+' '+py(v))).join('');
    html+='<path d="'+d+'" fill="none" vector-effect="non-scaling-stroke" stroke="'+color+'" stroke-width="2.5" stroke-linejoin="round" '+(key==='hip'?'stroke-dasharray="7 5"':'')+'/>';
    if(r.board){
      const i=r[key].frame%N;html+='<circle cx="'+px(i)+'" cy="'+py(signal[i])+'" r="'+(key==='board'?8:5.5)+'" stroke="white" stroke-width="2" fill="'+color+'"/>';
    }
  }
  $('graph').innerHTML=html+'<path id="cursor" d="M0 6V181" stroke="#102942" stroke-width="1.5" vector-effect="non-scaling-stroke"/><circle id="dot" cx="0" cy="6" r="4" fill="#102942"/>';
  document.querySelector('.ticks').innerHTML=[0,1,2,3,4].map(i=>'<span>'+(turn*4+i)+'s</span>').join('');
  $('peaklinks').innerHTML=r.board?['board','hip'].map((key,i)=>'<button data-frame="'+r[key].frame+'" class="'+(i?'red':'blue')+'">'+(i?'髋部峰':'板心峰')+' · '+fmt(r[key].timeMs)+' s</button>').join(''):'<button class="blue" data-frame="350">查看缺失段 · 14.00 s</button>';
  show('chartHint',r.board?'点峰值标签定位画面，或拖动曲线逐帧核对。':'25 帧缺少可靠观测。此处断线，不插值，也不推测时差。');
  all('[data-frame]').forEach(b=>b.onclick=()=>seek(+b.dataset.frame));
}
function render(index){
  frame=Math.max(0,Math.min(last,Math.round(index)));
  const t=Math.floor(frame/N),row=frames[frame];
  if(turn!==t){
    turn=t;show('number',turn+1);show('lead',notes[t].subtitle);
    all('[data-index]').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===turn)));
    $('question').value='';reply('why');chart();
  }
  $('rider').innerHTML=Powder.draw(row,bones);
  $('sceneSvg').setAttribute('aria-label','第 '+(turn+1)+' 弯，第 '+frame+' 帧。'+(row.hip===null?'遮挡。':bones?'已显示骨架。':'单板滑雪示意。'));
  $('scrub').value=frame;$('scrub').style.setProperty('--level',frame/last*100+'%');
  $('scrub').setAttribute('aria-valuetext','第 '+frame+' 帧，'+fmt(row.timeMs)+' 秒');
  $('plotSeek').value=frame%N;
  $('clock').innerHTML=fmt(row.timeMs).padStart(5,'0')+' <span>/ 16.00 s</span>';
  show('currentFrame','F '+String(frame).padStart(3,'0'));
  for(const id of ['dot','cursor'])$(id).setAttribute('transform','translate('+px(frame%N)+' 0)');
  $('prevFrame').disabled=frame===0;$('nextFrame').disabled=frame===last;
  all('[data-frame]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.frame===frame)));
}
function state(active){
  playing=active;
  for(const id of ['replayTurn','playAll'])$(id).querySelector('use').setAttribute('href',active?'#pause':'#play');
  $('replayTurn').querySelector('span').textContent=active?'暂停回放':'回放这一弯';
  $('playAll').setAttribute('aria-label',active?'暂停':'从当前帧播放');
}
function stop(){cancelAnimationFrame(raf);state(false)}
function seek(at){stop();render(at)}
function start(segment){
  if(playing)return stop();
  if(segment)render(turn*N);else if(frame===last)render(0);
  let previous=performance.now(),position=frame;
  const end=segment?(turn+1)*N:total;
  state(true);
  function tick(now){
    if(!playing)return;
    position+=Math.max(0,now-previous)*speed/dt;previous=now;
    if(position>=end){render(end-1);stop();return}
    if(Math.floor(position)!==frame)render(Math.floor(position));
    raf=requestAnimationFrame(tick);
  }
  raf=requestAnimationFrame(tick);
}
$('skeleton').onclick=()=>{bones=!bones;$('skeleton').setAttribute('aria-pressed',String(bones));render(frame)};
$('speed').onclick=()=>{
  speed=speed===1?.5:speed===.5?.25:1;
  show('speed',speed+'×');$('speed').setAttribute('aria-label','切换播放速度，当前 '+speed+' 倍速');
};
all('[data-index]').forEach((b,i)=>b.onclick=()=>{seek(results[i].hip?.frame??i*N+50);reply('why')});
$('replayTurn').onclick=()=>start(true);$('playAll').onclick=()=>start(false);
$('scrub').oninput=e=>seek(+e.currentTarget.value);$('plotSeek').oninput=e=>seek(turn*N+ +e.currentTarget.value);
$('prevFrame').onclick=()=>seek(frame-1);$('nextFrame').onclick=()=>seek(frame+1);
document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing) stop()});
$('export').onclick=()=>{
  const {curves,...analysis}=results[turn];
  const data={source:'AI4Snow synthetic replay, NOT measured video or pressure',fps:FPS,turn:turn+1,scale:{board:TurnLab.SWEEP,hip:TurnLab.LEAN},analysis,rows:runs[turn]};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='AI4Snow-synthetic-turn-'+(turn+1)+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
};
render(frame);
})();
