// Conversation cut. Shot coordinates are pixels in the 1080 x 1920 master.
function appbar(){
 rect(0,0,W,253,grad(0,253,'#04101bf7','#071421f9'));path([[62,251],[1017,251]],'#a4d6ef34',2);
 for(let j=0;j<2;j++)path([[76,149+j*22],[131-j*16,149+j*22]],white,6);
 brand(378,156,1.15);dot(708,157,8,lime);
 box(919,131,54,54,14,null,white,5);path([[943,160],[979,124]],ink,19);path([[943,160],[979,124]],white,6)
}
function tapRing(t,x,y){
 if(t<=0||t>.31)return;
 let k=t/.31;
 save();alpha(1-k);dot(x,y,48+81*ease(k),null,white,5);dot(x,y,39,'#ffffff82');end()
}
function sendbox(t,str,v,press,muted=false){
 save();let y=1505;box(64,y-97,940,194,72,'#1a2c3a','#576c7c',2);
 dot(150,y,43,'#2e4352');path([[129,y],[171,y]],white,4);path([[150,y-21],[150,y+21]],white,4);
 let n=str.slice(0,Math.ceil(v*str.length));
 if(muted)txt('给 AI4Snow 发消息',226,y,45,'#94a9bb',500);
 else{
 let w=txt(n,222,y,48,white,600,cn,'left',-1.5);rect(227+w,y-29,4,58,lime);
 }
 save();move(910,y);zoom(1-.14*sin(PI*norm(press,0,.23)));dot(0,0,63,muted?'#40535f':lime);
 path([[0,28],[0,-28]],muted?gray:ink,8);path([[-23,-4],[0,-28],[23,-4]],muted?gray:ink,8);end();
 tapRing(press,910,y);end()
}
function avatar(x,y){
 dot(x,y,40,'#1b3540','#45616e',2);mark(x,y,.53);
 txt('AI4Snow',x+61,y,43,white,800,latin,'left',-1);
}
function chatVid(f,x,y,w,h,r,track=0,progress=-1){
 let p=photo(f,x,y,w,h,track?1.165:1.10,.536,r);
 save();box(x,y,w,h,r);g.clip();
 if(track){
 rect(x,y,w,h,'#04214335');
 let X=p.slice(5).map(pt=>pt[0]),Y=p.slice(5).map(pt=>pt[1]);
 save();alpha(track);
 for(let [a,da] of [[min(...X)-35,1],[max(...X)+35,-1]])for(let [b,db] of [[min(...Y,p[0][1])-32,1],[max(...Y)+36,-1]]){
 path([[a+da*25,b],[a,b],[a,b+db*25]],lime,4)}
 skeleton(p,1,.71);end();
 box(x+22,y+21,192,52,26,'#02111ae6');dot(x+49,y+47,7,lime);txt('姿态识别',x+71,y+48,30,white,600);
 let scan=clip(track*1.1);if(scan<1)rect(x,y+h*scan,w,4,lime);
 }
 if(progress>=0){
 rect(x+27,y+h-26,w-54,4,'#03152d66');rect(x+27,y+h-26,(w-54)*progress,4,lime);dot(x+27+(w-54)*progress,y+h-24,7,lime);
 }
 end();box(x,y,w,h,r,null,'#d3eeff50',2);
}
function openChat(t,f){
 base(t);let v=B(t,.48,1.04),send=B(t,1.51,1.99),reveal=E(t,1.78,2.19),scroll=B(t,3.37,3.85);
 save();box(0,253,W,1135,0);g.clip();move(0,-395*scroll);
 let x=70+247*send,y=402-69*send,w=940-263*send,h=785-456*send;
 if(v>.89){save();alpha(S(v,.89,1));
 save();alpha(S(send,.19,.72));box(x-12,y-12,w+24,h+119,[42,42,9,42],lime);
 txt('帮我看看这次换刃。',x+30,y+h+54,49,ink,600);end();
 chatVid(f,x,y,w,h,37);
 box(x+24,y+25,161,51,26,'#02121cce');path([[x+45,y+40],[x+45,y+61],[x+64,y+50]],null,0,lime);code('00:25',x+81,y+52,24);
 save();alpha(1-S(send,0,.43));
 txt('已添加滑雪视频',78,330,43,gray,500);path([[941,327],[954,340],[978,315]],lime,6);
 txt('单板滑行.mp4',84,1261,43,white,600);txt('25 秒',978,1261,35,gray,500,cn,'right');end();end();
 }
 if(reveal>0){
 save();alpha(reveal);move(0,96*(1-reveal));avatar(112,866);
 txt('慢放看这次换刃。'.slice(0,Math.ceil(E(t,1.91,2.32)*10)),74,975,59,white,600);
 if(t>=2){
 let z=E(t,2,2.3);save();alpha(z);chatVid(round(492+norm(t,2,4.12)*92),75,1040+65*(1-z),792,337,36,E(t,2.02,2.5),norm(t,2.02,4.11));end()
 }
 end()
 }
 if(scroll>0){
 save();alpha(scroll);box(340,1441,637,117,[47,47,8,47],lime);txt('CASI 怎么讲换刃？',660,1503,54,ink,600,cn,'center');
 save();alpha(E(t,3.69,3.97));avatar(112,1652);txt('正在检索教材',387,1654,37,gray,500);
 for(let j=0;j<3;j++)dot(646+27*j,1652+7*sin(21*t-j*1.1),6,lime);
 end();end();
 }
 end();appbar();
 if(v<1){
 let x=70*v,y=402*v,w=mix(W,940,v),h=mix(H,785,v);
 save();alpha(1-S(v,.945,1));photo(f,x,y,w,h,mix(1.48,1.1,v),.554-.018*v,37*v,.465+.035*v);end();
 save();alpha(1-S(t,.51,.75));
 rect(0,0,W,885,grad(0,885,'#010c1be8','#00183298','#071a3500'));brandBar();
 move(80+18*t-650*B(t,.46,.77),0);g.rotate(-.043);
 big('换刃',0,415,216,white);big('怎么更顺',0,646,162,lime);big('?',659,638,179,lime);end()
 }
 save();alpha(S(v,.60,.95));move(0,(1-v)*360);
 let typing=t>2.71&&t<3.55,t0=t<2.5;
 sendbox(t,t0?'帮我看看这次换刃。':'CASI 怎么讲换刃？',t0?norm(t,.86,1.38):norm(t,2.71,3.21),t0?t-1.423:t-3.30,t0?t>1.68:!typing);
 end()
}
function reply(t,f){
 base(t);appbar();let u=t-8,show=E(u,0,.26);
 save();box(0,253,W,1135,0);g.clip();
 chatVid(f,74,293,802,337,36,0,norm(t,8,9.8));
 box(345,681,632,119,[48,48,8,48],lime);txt('CASI 怎么讲换刃？',665,742,54,ink,600,cn,'center');
 avatar(113,894);
 save();alpha(show);move(0,50*(1-show));
 txt('两次用刃之间，板底会放平。'.slice(0,Math.ceil(norm(u,.02,.33)*13)),75,1002,58,white,600,cn,'left',-1);
 let x=74;
 for(let j=0;j<3;j++){
 let q=E(u,.16+j*.044,.38+j*.044);save();alpha(q);move(x+122+j*278,1129+20*(1-q));
 let c=j===1?lime:white;
 save();move(0,-abs(j-1)*20);g.rotate(.39*(1-j));box(-59,-8,118,16,8,c);end();
 path([[-72,12],[72,12]],gray,1.6);txt(['旧刃','平板','新刃'][j],0,66,42,c,600,cn,'center');
 if(j!==2)arrow(145,10);end()
 }
 save();alpha(E(u,.31,.59));box(74,1265,754,91,25,'#173437','#42725f',2);
 move(109,1309);path([[0,-18],[20,-12],[40,-18],[40,14],[20,20],[0,14],[0,-18]],lime,3);path([[20,-12],[20,20]],lime,3);
 txt('CASI《参考指南》 · 第 79 页',67,3,39,lime,600);
 end();end();end();
 sendbox(t,'',0,-1,true)
}
function corpus(t){
 base(t);terrain(t);let u=t-4,open=E(u,0,.45),blocks=E(u,.29,1.17),embed=E(u,.6,1.84);
 brandBar();save();move(0,(1-open)*-78);
 big('构建',75,346,103,white);big('RAG',302,346,112,lime);big('语料库',565,346,103,white);
 end();
 // Three manuals. Split pages are rendered as separate horizontal strips.
 for(let j=0;j<3;j++){
 let q=E(u,.033*j,.34+.056*j),x=236+j*292;
 save();alpha(q);move(x,635+(1-q)*240-25*blocks);g.rotate((j-1)*.045*(1-blocks));zoom(.67+.33*q-.07*blocks);
 for(let i=0;i<4;i++){
 save();move(0,(i-1.5)*18*blocks);
 box(-117,-144+i*72,234,72,0);g.clip();
 let color=j===2?lime:j===0?'#f4fdfd':'#91dff7';
 box(-117,-144,234,288,12,color);rect(-103,-144,2,288,'#08253b6e');
 txt(j===2?'JSBA':'CASI',-82,-104,53,ink,900,latin,'left',-2,1.1);
 txt(['中文教材','英文教材','技术手册'][j],-81,-29,36,ink,600);
 for(let l=0;l<9;l++){
 let pts=[];
 for(let k=-2;k<15;k++){let px=-120+k*21,py=95-67*Math.exp(-((px-31)**2)/2900)+19*sin(px/29+l*.109+j)+l*7;pts.push([px,py])}
 path(pts,ink,2.5)
 }
 end()
 }
 end()
 }
 if(u>.22&&u<.94){save();let p=norm(u,.22,.94);alpha(sin(PI*p));light(lime,26);rect(74,450+338*p,930,5,lime);end()}
 for(let j=0;j<58;j++){
 let p=(t*1.36+rng(j))%1,x=236+(j%3)*292+(rng(j*3)-.5)*161;
 save();alpha(sin(PI*p)*blocks);
 let y=797+424*p,X=mix(x,529+cos(17*j+t)*135,p);
 if(p<.51)box(X-24,y,48,9,3,j%3?white:aqua);
 else dot(X,y,3+rng(j)*3,j%2?lime:aqua);
 end()
 }
 save();alpha(E(u,.20,.59));box(133,854,814,112,56,'#071b2b','#477083',2);
 txt('解析',263,914,51,white,650,cn,'center');arrow(383,913);txt('切片',501,914,51,white,650,cn,'center');arrow(625,913);txt('向量化',779,914,51,lime,650,cn,'center');end();
 save();alpha(E(u,.35,.93));move(530,1210);glow(0,0,387,'#166da27b');
 // 1 dot per vector, projected to an illustrative orbit in 3D.
 for(let j=0;j<1232;j++){
 let h=(j+.5)/616-1,rad=sqrt(1-h*h),rot=j*2.399963+u*1.24,depth=cos(rot)*rad,dx=sin(rot)*rad,dy=h;
 let v=E(u,.34+.57*rng(j),1.38+.62*rng(j));
 let a=mix((rng(j+98)-.5)*977,dx*306,v),b=mix(-420+rng(j+65)*490,(dy*.85+depth*.33)*193,v);
 let k=.58+depth*.39;
 g.globalAlpha=clip(k*norm(u,.42,.91));dot(a,b,1.35+k*3.05,j%8===0||j%13===0?lime:aqua);
 }
 g.globalAlpha=E(u,.54,.91);
 for(let j=0;j<3;j++){g.beginPath();g.ellipse(0,0,350+j*26,90+j*5,-.17+.07*sin(t*2),0,tau);g.lineWidth=2;g.strokeStyle=j===1?'#cdfd3ac2':'#42dfff59';g.stroke()}
 end();
 save();alpha(E(u,.60,.91));let n=round(1232*E(u,.6,1.48));
 txt(n.toLocaleString('en-US'),500,1513,124,lime,900,latin,'right',-4,2);
 txt('个教材片段',542,1511,54,white,600);end()
}
async function conversationPaint(i){
 let t=i/50;
 if(i===-1){await load(542);cover();return C.toDataURL('image/jpeg',.99).split(',')[1]}
 let f=t<4?min(594,round(511+48*t)):t<8?573:t<9.7?round(553+(t-8)*25):round(451+(t-9.7)*58);
 if(t<4){await load(f);if(t>=2)await load(round(492+norm(t,2,4.12)*92))}
 else if(t>=8)await load(f);
 save();g.lineJoin='round';g.lineCap='round';g.imageSmoothingQuality='high';
 if(t<4)openChat(t,f);else if(t<6.4)corpus(t);else if(t<8)arch(4.25+(t-6.4)*1.165);else if(t<9.7)reply(t,f);else finish(8.75+t-9.7+.07,f);
 for(let [j,c] of [4,6.4,8,9.7].entries()){
 let dt=t-c;if(abs(dt)>.121)continue;
 let x=-dt*14600;
 save();move(540+x,960);g.rotate(.255);
 let w=195+776*(1-S(abs(dt),0,.055));rect(-w,-1260,2*w,2520,grad(-1260,2520,'#173040','#030f1a','#0b2038'));rect(-w,-1260,34,2520,lime);rect(w,-1260,12,2520,aqua);
 mark(0,0,1.87);
 end()
 }
 end();return C.toDataURL('image/jpeg',.987).split(',')[1]
}
paint=conversationPaint;
