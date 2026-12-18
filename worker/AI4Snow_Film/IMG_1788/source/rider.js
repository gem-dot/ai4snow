// Source timestamps use the 50 Hz presentation timeline produced by extract.sh.
const prompt1='刻滑要刻意摸雪吗？',prompt2='JSBA 倾倒和反弓怎么配合？';
function tagged(s,x,y,co=lime,w=40){
 save();g.font='600 '+w+'px '+cn;let l=g.measureText(s).width+44;
 box(x-l/2,y-34,l,68,17,'#031322f5',co,2);txt(s,x,y+2,w,co,600,cn,'center');end()
}
function leader(x,y,j,s,color=lime){
 let sign=x>j[0]?1:-1;let pts=[j,[x-105*sign,y],[x,y]];
 path(pts,ink,9);path(pts,color,4);dot(...j,11,ink,color,5);tagged(s,x,y,color)
}
function boneLine(p,ids,c=lime,w=7){
 let a=ids.map(i=>p[i]);path(a,'#021423d9',w+7);path(a,c,w);
 for(let j of a)dot(...j,w+4,ink,c,4);
}
function marks(p,k,stage){
 save();alpha(k);let arm=stage===1;
 if(arm){
 let l=p[6],r=p[5],v=[r[0]-l[0],r[1]-l[1]];
 let u=[l[0]-v[0]*.55,l[1]-v[1]*.55],d=[r[0]+v[0]*.48,r[1]+v[1]*.48];
 path([u,d],ink,13);path([u,d],lime,7);
 boneLine(p,[5,7,9],aqua,6);boneLine(p,[5,6],lime,8);
 let hand=[p[9][0]+29,p[9][1]+24];dot(...hand,54,'#ccff3218',ink,8);dot(...hand,54,null,lime,4);
 leader(176,742,u,'肩线');leader(849,862,[hand[0]+27,hand[1]-46],'手套',aqua);
 }else{
 boneLine(p,[6,12,14,16],lime,7);boneLine(p,[11,13,15],aqua,5);
 let j=p[14],a=p[12],b=p[16],aa=Math.atan2(a[1]-j[1],a[0]-j[0]),ab=Math.atan2(b[1]-j[1],b[0]-j[0]);
 let dif=Math.atan2(sin(ab-aa),cos(ab-aa));g.beginPath();g.arc(...j,48,aa,aa+dif,dif<0);g.strokeStyle=ink;g.lineWidth=9;g.stroke();g.strokeStyle=lime;g.lineWidth=5;g.stroke();
 leader(177,813,p[12],'髋部');leader(820,1030,p[13],'膝部',aqua)
 }
 end()
}
function shot(f,x,y,w,h,rad,phase=-1,progress=-1){
 let m=phase===1?1.04:phase===0?1.01:1.04;
 let p=photo(f,x,y,w,h,m,phase===0?.50:.5,rad);
 save();box(x,y,w,h,rad);g.clip();
 if(phase!==-1){
 rect(x,y,w,h,'#071b3025');
 if(phase===1){
 boneLine(p,[6,5],lime,5);boneLine(p,[5,7,9],aqua,4);
 dot(p[9][0]+14,p[9][1]+12,30,'#cbff3422',ink,6);dot(p[9][0]+14,p[9][1]+12,30,null,lime,4)
 }else{
 boneLine(p,[6,12,14,16],lime,5);boneLine(p,[11,13,15],aqua,4);
 }
 }
 if(progress>=0){
 rect(x+24,y+h-21,w-48,5,'#05122270');rect(x+24,y+h-21,(w-48)*progress,5,lime);
 dot(x+24+(w-48)*progress,y+h-19,8,ink,lime,3);
 }
 end();box(x,y,w,h,rad,null,'#b7f0ff55',2)
}
function clockTag(f,x,y,c=lime){box(x,y,173,55,27,'#04111ff0');dot(x+26,y+27,6,c);code((f/50).toFixed(2)+' s',x+46,y+29,25,c)}
function title(t,poster=false){
 save();rect(0,0,W,912,grad(0,912,'#010d1bf5','#042037d1','#071a3500'));brandBar();
 move(82+20*t-700*B(t,.53,.85),0);g.rotate(-.045);
 big('刻滑',0,389,199,white);big('要摸雪吗',0,603,157,lime);big('?',642,601,171,lime);end();
}
function message(s,x,y,w,z){box(x,y,w,113,[50,50,9,50],lime);txt(s,x+w/2,y+58,z,ink,600,cn,'center',-.6)}
function chat(t,f){
 base(t);let v=B(t,.51,1.04),send=B(t,1.42,1.94),reveal=E(t,1.78,2.18),scroll=B(t,3.07,3.59);
 save();box(0,253,W,1135,0);g.clip();move(0,-372*scroll);
 let x=70+234*send,y=402-88*send,w=940-270*send,h=785-474*send;
 if(v>.89){save();alpha(S(v,.89,1));
 save();alpha(S(send,.19,.72));box(x-12,y-12,w+24,h+119,[42,42,9,42],lime);
 txt(prompt1,x+30,y+h+54,50,ink,600);end();
 shot(f,x,y,w,h,37);
 box(x+24,y+25,161,51,26,'#02121cce');path([[x+45,y+40],[x+45,y+61],[x+64,y+50]],null,0,lime);code('00:23',x+81,y+52,24);
 save();alpha(1-S(send,0,.43));txt('已添加滑雪视频',78,330,43,gray,500);path([[941,327],[954,340],[978,315]],lime,6);
 txt('IMG_1788.MOV',84,1261,43,white,600,latin);txt('23.4 秒',978,1261,35,gray,500,cn,'right');end();end();
 }
 if(reveal>0){
 save();alpha(reveal);move(0,96*(1-reveal));avatar(112,823);
 txt('不用刻意摸雪。看第 15 秒。'.slice(0,Math.ceil(E(t,1.86,2.28)*15)),74,928,56,white,600);
 if(t>=1.92){
 let z=E(t,1.92,2.23),u=norm(t,1.92,3.5),a=round(730+u*20);
 save();alpha(z);let y=1008+58*(1-z);shot(a,75,y,800,363,36,1,u);
 box(99,y+24,163,52,26,'#02111ae6');dot(122,y+50,6,lime);txt('姿态识别',141,y+51,26,white,600);
 end()
 }end()
 }
 if(scroll>0){
 save();alpha(scroll);message(prompt2,207,1434,776,49);
 save();alpha(E(t,3.32,3.59));avatar(112,1640);txt('正在检索 JSBA 手册',390,1642,37,gray,500);
 for(let j=0;j<3;j++)dot(752+27*j,1640+7*sin(21*t-j*1.1),6,lime);
 end();end()
 }
 end();appbar();
 if(v<1){
 let x=70*v,y=402*v,w=mix(W,940,v),h=mix(H,785,v);
 save();alpha(1-S(v,.945,1));photo(f,x,y,w,h,mix(1.48,1.04,v),.54-.04*v,37*v,.46+.04*v);end();
 save();alpha(1-S(t,.54,.76));title(t);end()
 }
 save();alpha(S(v,.60,.95));move(0,(1-v)*360);
 let typing=t>2.41&&t<3.26,t0=t<2.39;
 sendbox(t,t0?prompt1:prompt2,t0?norm(t,.83,1.32):norm(t,2.42,2.99),t0?t-1.35:t-3.01,t0?t>1.57:!typing);
 end()
}
function citation(page,x,y){
 save();move(x,y);box(0,0,785,83,26,'#132f34','#42725f',2);move(28,41);
 path([[0,-17],[20,-11],[40,-17],[40,15],[20,20],[0,15],[0,-17]],lime,3);path([[20,-11],[20,20]],lime,3);
 txt('JSBA《技术滑行手册》 · 第 '+page+' 页',64,2,38,lime,600);end()
}
function response(t,f){
 base(t);appbar();let u=t-7.9;
 shot(f,75,267,806,394,35,0,norm(u,0,2.74));clockTag(f,99,288);
 message(prompt2,195,692,785,50);avatar(113,898);
 for(let [j,line] of ['身体向弯心倾倒时，','用反弓把上身调回板上方。','下一趟，试试双手离雪。'].entries()){
 save();let q=E(u,.04+j*.125,.27+j*.125);alpha(q);txt(line,76,1006+j*91+30*(1-q),j==2?56:60,j===2?lime:white,600,cn,'left',-.7);end()
 }
 save();alpha(E(u,.31,.61));citation(24,74,1266);end();
 sendbox(t,'',0,-1,true)
}
function replay(f,u,k=1,extended=false){
 const arm=k===1;
 let p=photo(f,0,0,W,H,arm?1.51+.037*sin(u*2):1.22+.32*norm(f,274,313),arm?.538:.490,0,.47);
 rect(0,0,W,760,grad(0,760,'#020e1cfa','#052038b4','#0a214400'));rect(0,1125,W,795,grad(1125,795,'#08152200','#031120ed','#010712'));brandBar();
 let a=E(u,0,.25);save();alpha(a);move(0,40*(1-a));
 big(arm?'弯中 · 看肩线':'入弯 · 看屈伸',78,323,103,white);label('IMG_1788    /    '+(f/50).toFixed(2)+' s',84,445);end();
 marks(p,E(u,.03,.34),k);
 save();alpha(E(u,.10,.31));avatar(110,1357);
 if(arm){
 txt('手套靠近雪面时，',77,1463,63,white,600);
 txt('肩线也向同侧倾斜。',77,1559,67,lime,700)
 }else{
 txt('膝盖弯曲，髋位降低。',77,1463,62,white,600);
 txt('体会髋、膝、踝一起屈伸。',77,1550,58,lime,600);
 if(extended)citation(27,77,1640)
 }
 end()
}
function sweep(t,times){
 for(let c of times){
 let dt=t-c;if(abs(dt)>.114)continue;
 save();move(540-dt*15600,960);g.rotate(.255);
 let w=172+830*(1-S(abs(dt),0,.05));rect(-w,-1250,2*w,2500,grad(-1250,2500,'#173040','#030f1a','#0b2038'));rect(-w,-1250,34,2500,lime);rect(w,-1250,12,2500,aqua);mark(0,0,1.76);end()
 }
}
async function shortCut(t){
 if(t<3.68){
 let f=round(732+21*norm(t,0,.66)+5*E(t,.66,1.03));await load(f);
 if(t>=1.92)await load(round(730+norm(t,1.92,3.5)*20));
 chat(t,f)
 }else if(t<5.08){
 let u=t-3.68,f=round(733+13*S(u,0,.78));await load(f);replay(f,u)
 }else if(t<6.64)corpus(4+(t-5.08)*1.52);
 else if(t<7.9)arch(4.25+(t-6.64)*1.415);
 else if(t<10.64){let f=round(292+27*norm(t,7.9,10.64));await load(f);response(t,f)}
 else{let f=round(688+39*(t-10.64));await load(f);finish(8.85+t-10.64,f)}
 sweep(t,[3.68,5.08,6.64,7.9,10.64])
}
async function paint(i){
 save();g.lineJoin='round';g.lineCap='round';g.imageSmoothingQuality='high';rect(0,0,W,H,ink);
 if(i===-1){await load(746);let p=photo(746,0,0,W,H,1.54,.555,0,.45);title(0);rect(0,1180,W,740,grad(1180,740,'#04132100','#031320ef','#020e18'));marks(p,1,1);big('AI 教练逐帧复盘',77,1480,89,white);label('AI4Snow   /   VIDEO ANALYSIS',82,1598)}
 else if(review)await coachCut(i/50);else await shortCut(i/50);
 end();return C.toDataURL('image/jpeg',.987).split(',')[1]
}
function reviewEnd(t,f){
 let u=t-9.62; base(t);appbar();
 shot(f,74,295,904,440,35,1,norm(u,0,3.8));clockTag(f,96,321);
 message('下一趟，我该练什么？',326,774,650,52);avatar(112,988);
 let lines=['双手离雪，别刻意压低肩膀。','向弯心倾倒时，用反弓把','上身调回雪板上方。','再看出弯能否顺畅回正。'];
 for(let i=0;i<4;i++){
 let q=E(u,.04+i*.11,.32+i*.11);save();alpha(q);txt(lines[i],75,1102+i*91+18*(1-q),58,i===3?lime:white,600,cn,'left',-1);end()
 }
 citation(24,75,1485)
}
async function coachCut(t){
 if(t<1.1){let f=round(732+26*norm(t,0,1.1));await load(f);photo(f,0,0,W,H,1.46,.54,0,.46);title(t*.37);
 rect(0,1280,W,640,grad(1280,640,'#01122200','#041321db','#03111c'));big('两段动作，逐帧看',74,1505,80,white)}
 else if(t<5.13){
 let u=t-1.1,f=round(256+19*S(u,0,.85)+17*S(u,.87,1.8)+20*S(u,1.85,3.4));
 await load(f);replay(f,u,0,true)
 }else if(t<8.07){
 let u=t-5.13,f=round(730+16*S(u,0,2.05));await load(f);replay(f,u,1,true)
 }else if(t<9.62){
 let u=t-8.07,f=round(775+15*norm(u,0,1.09));await load(f);
 let p=photo(f,0,0,W,H,1.47,.52,0,.47);
 rect(0,0,W,745,grad(0,745,'#010d1bfa','#07183298','#02112200'));brandBar();
 big('出弯 · 看起身',77,325,103,white);label('IMG_1788    /    '+(f/50).toFixed(2)+' s',84,445);
 rect(0,1140,W,780,grad(1140,780,'#05102000','#021329f4','#020912'));
 boneLine(p,[6,12,14,16],lime,7);
 leader(176,824,p[12],'髋部');leader(831,863,p[6],'肩部',aqua);
 avatar(114,1360);txt('出弯时，双腿逐渐伸展，',77,1460,60,white,600);
 txt('髋部也随之抬高。',77,1553,65,lime,600)
 }else if(t<13.23){
 let f=round(732+19*norm(t,9.62,12.85));await load(f);reviewEnd(t,f)
 }else{let f=round(686+45*(t-13.23));await load(f);finish(8.85+t-13.23,f)}
 sweep(t,[1.1,5.13,8.07,9.62,13.23])
}
