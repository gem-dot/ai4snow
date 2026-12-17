const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {fixture,evaluate,explain,N,FPS}=require('../dist/analysis.js');
const {draw,backdrop}=require('../dist/visual.js');
const series=()=>fixture()[1];
test('400 consecutive samples form four windows',()=>{
  assert.equal(N,100);assert.equal(FPS,25);
  const frames=fixture().flat();assert.equal(frames.length,400);
  frames.forEach((row,k)=>{assert.equal(row.frame,k);assert.equal(row.timeMs,40*k)});
});
test('early, late, simultaneous, unobservable peaks',()=>{
  const actual=fixture().map(evaluate).map(v=>[v.state,v.delta,v.ms]);
  assert.deepEqual(actual,[['early',-2,-80],['late',8,320],['aligned',0,0],['uncertain',null,null]]);
});
test('timestamps and zero-based frame links agree',()=>{
  const r=evaluate(series());assert.deepEqual([r.board.frame,r.hip.frame,r.board.timeMs,r.hip.timeMs],[150,158,6000,6320]);
  assert.match(explain(r,2).finding,/320 毫秒/);
});
test('timestamp deltas use the source clock, not a fixed frame count',()=>{
  const x=series();x.forEach(r=>r.timeMs*=1.1);
  assert.equal(evaluate(x).ms,352);
});
test('amplitude change alone does not change timing',()=>{
  const x=fixture()[2];x.forEach(r=>r.hip=r.board+.55*(r.hip-r.board));
  assert.equal(evaluate(x).ms,0);
});
test('occluded turn is not interpolated or graded',()=>{
  const r=evaluate(fixture()[3]);assert.equal(r.valid,75);assert.equal(r.board,null);assert.equal(r.hip,null);
  assert.equal(r.curves.hip.filter(v=>v===null).length,25);
  assert.match(explain(r,4).caveat,/证据不足/);
});
test('low confidence and bad coordinates reject',()=>{
  for(const [k,v] of [['confidence',.79],['hip',undefined],['board',NaN],['confidence',2],['hip',Infinity]]){
    const x=series();x[53][k]=v;assert.equal(evaluate(x).reason,'missing');
  }
});
test('flat profile, peak ties or clipped maximum reject',()=>{
  const x=series();x[45].board=x[50].board;assert.equal(evaluate(x).reason,'ambiguous');
  const flat=series().map(r=>({...r,board:0}));assert.equal(evaluate(flat).reason,'ambiguous');
  const clipped=series();clipped[0].board=200;assert.equal(evaluate(clipped).reason,'ambiguous');
});
test('bad source clocks and missing rows throw instead of guessing',()=>{
  const x=series();x[32].timeMs=x[31].timeMs;assert.throws(()=>evaluate(x),/Invalid/);
  const y=series();y[22].frame+=2;assert.throws(()=>evaluate(y),/Invalid/);
  assert.throws(()=>evaluate(y.slice(0,99)),/100-frame/);
});
test('stable structured outputs, no non-finite JSON values',()=>{
  const a=fixture().map(evaluate);
  assert.deepEqual(a,JSON.parse(JSON.stringify(a)));assert.deepEqual(a,fixture().map(evaluate));
});
test('scene is reproducible; no external assets in any frame',()=>{
  assert.equal(backdrop(),backdrop());
  for(const r of fixture().flat()){
    const a=draw(r,true);assert.doesNotMatch(a,/NaN|undefined|Infinity|https?:|<script/);
    if(r.hip===null)assert.match(a,/关键信号缺失/);
  }
});
test('standalone entry point resolves assets locally',()=>{
  const h=fs.readFileSync(__dirname+'/../dist/index.html','utf8');
  for(const m of h.matchAll(/(?:src|href)="([^"]+)"/g)){
    if(m[1].startsWith('#')||m[1]==='https://github.com/gem-dot/ai4snow')continue;
    assert.ok(fs.existsSync(__dirname+'/../dist/'+m[1]),m[1]);
  }
});
