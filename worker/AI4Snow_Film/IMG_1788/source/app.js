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
function corpus(t){
 base(t);terrain(t);let u=t-4,open=E(u,0,.45),blocks=E(u,.29,1.17),embed=E(u,.6,1.84);
 brandBar();save();move(0,(1-open)*-78);
 big('构建',75,346,103,white);big('RAG',302,346,112,lime);big('语料库',565,346,103,white);
 end();
 // Three JSBA pages. Split pages are rendered as separate horizontal strips.
 for(let j=0;j<3;j++){
 let q=E(u,.033*j,.34+.056*j),x=236+j*292;
 save();alpha(q);move(x,635+(1-q)*240-25*blocks);g.rotate((j-1)*.045*(1-blocks));zoom(.67+.33*q-.07*blocks);
 for(let i=0;i<4;i++){
 save();move(0,(i-1.5)*18*blocks);
 box(-117,-144+i*72,234,72,0);g.clip();
 let color=j===1?lime:j===0?'#f4fdfd':'#91dff7';
 box(-117,-144,234,288,12,color);rect(-103,-144,2,288,'#08253b6e');
 txt('JSBA',-82,-104,53,ink,900,latin,'left',-2,1.1);
 txt(['立刃','倾倒与反弓','屈伸'][j],-83,-32,31,ink,600);
 code(['P.12','P.24','P.27'][j],-80,35,26,ink);for(let l=0;l<9;l++){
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
 // Illustrative embedding cloud, independent of corpus size.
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
 save();alpha(E(u,.60,.91));let n=round(55*E(u,.6,1.40));
 txt(n.toLocaleString('en-US'),360,1513,124,lime,900,latin,'right',-4,2);
 txt('页 JSBA 教材入库',396,1511,54,white,600);end()
}
