/* AI4Snow / deterministic timing lab. Browser and Node, no runtime dependencies. */
(function (root) {
  'use strict';
  const FPS=25, N=100, SWEEP=108, LEAN=54;
  const SCALE={board:SWEEP, hip:LEAN};
  function pulse(t, peak) {
    return Math.sin(Math.PI*.5*(t<=peak ? t/peak : (N-t)/(N-peak)));
  }
  function fixture(){
    // Four independent, illustrative turns in a stabilised projected view.
    // The first three test early, late and simultaneous peaks.
    return [48,58,50,55].map((hipPeak,i)=>Array.from({length:N},(_,j)=>{
      const sign = i%2 === 0 ? 1 : -1;
      const board = sign*SWEEP*pulse(j,50);
      const gap = i===3 && j>=43 && j<=67;
      return {frame:i*N+j, timeMs:(i*N+j)*1000/FPS,
              board, hip:gap?null:board-sign*LEAN*pulse(j,hipPeak),
              confidence:gap?0.15:0.98};
    }));
  }
  function point(row,key){
    if(!row || !(Number.isFinite(row.confidence)&&row.confidence>=.8&&row.confidence<=1)
       || !Number.isFinite(row.board) || (key==='hip'&&!Number.isFinite(row.hip)))return null;
    return Math.abs(key==='hip'?row.hip-row.board:row.board)/SCALE[key];
  }
  function peak(seq){
    const good=seq.filter(Number.isFinite);
    if(good.length<3)return null;
    const top=Math.max(...good), base=Math.min(...good);
    if(top-base<.05 || seq.filter(v=>v!==null && top-v<1e-8).length!==1)return null;
    const i=seq.indexOf(top);
    // If a gap could hide a maximum, a peak is not defensible.
    if(i<3||i>=seq.length-3||seq.slice(i-3,i+4).includes(null))return null;
    return i;
  }
  function evaluate(rows) {
    if(!Array.isArray(rows)||rows.length!==N)throw new Error('One 100-frame window required');
    rows.forEach((r,i)=>{
      if(!r || !Number.isSafeInteger(r.frame)||r.frame<0||!Number.isFinite(r.timeMs)||
          r.timeMs<0 || (i>0&&(r.frame!==rows[i-1].frame+1||r.timeMs<=rows[i-1].timeMs)))
        throw new Error('Invalid frame order or clock');
    });
    const curves = {board:rows.map(r=>point(r,'board')),hip:rows.map(r=>point(r,'hip'))};
    const valid=curves.hip.filter(Number.isFinite).length;
    const reject=(reason)=>({state:'uncertain',reason,valid,curves,board:null,hip:null,delta:null,ms:null});
    // Strict by design: no interpolation is allowed in this demo.
    if(valid<rows.length)return reject('missing');
    const b=peak(curves.board),h=peak(curves.hip);
    if(b===null||h===null)return reject('ambiguous');
    const ms=+(rows[h].timeMs-rows[b].timeMs).toFixed(3);
    return {state:ms<0?'early':ms>0?'late':'aligned',valid,curves,
            board:rows[b],hip:rows[h],delta:h-b,ms};
  }
  function explain(result,turn) {
    const {state,delta,ms,valid}=result;
    if(state==='uncertain')return {
      title:'这一弯先不下结论',subtitle:'关键帧缺失，无法比较两个峰值',
      finding:'有 '+(N-valid)+' 帧缺少可靠观测，正好盖住了转弯中段。用两端的点补线，可能会把峰值放错位置。',
      drill:'让同伴在雪道边的安全位置固定机位，保持全身和雪板入镜，连续拍下几个完整的弯。',
      caveat:'证据不足。不能判断这一弯的先后，更不能推断脚下受力。',
      next:'先补一段能看清雪板和髋部的画面，再比较时序。'
    };
    const d=Math.abs(delta), seconds=(Math.abs(ms)/1000).toFixed(2);
    const word=state==='early'?'早':state==='late'?'晚':'';
    const title=state==='aligned'?'两条曲线在同一帧到峰':'髋部偏移峰'+word+'了 '+d+' 帧';
    const subtitle=state==='aligned'?'两个峰值落在同一帧':'髋部偏移峰比板心横移峰'+word+' '+seconds+' 秒';
    const finding='第 '+turn+' 弯中，板心横移在第 '+result.board.frame+' 帧到峰，髋部偏移在第 '+result.hip.frame+' 帧到峰。'+
      (d?'两者相差 '+d+' 帧，也就是 '+Math.abs(ms)+' 毫秒。':'两者的时间差为零，但幅度和姿态仍可能不同。');
    const drill={
      early:'下一趟在熟悉的缓坡上做几个等弧转弯，保持自然节奏。回看时比较髋部偏移是否每次都先到峰。',
      late:'在熟悉的缓坡上做三次大小相近的转弯。换向时让髋部平顺地跟随雪板，再看同方向的弯里是否反复出现这段时间差。',
      aligned:'保持自然节奏，再拍三个大小相近的弯。比较每一弯，不用刻意把两个峰值凑在一起。'
    }[state];
    return {title,subtitle,finding,drill,caveat:'这是平面位置的时间差，不是足底压力、真实刃角或能力评分。单个弯不能证明技术问题。',next:drill};
  }
  const lab={FPS,N,SWEEP,LEAN,fixture,point,peak,evaluate,explain};
  if(typeof module!=='undefined' && module.exports)module.exports=lab;
  else root.TurnLab=lab;
})(globalThis);
