const C=document.querySelector('canvas'),g=C.getContext('2d',{alpha:false,willReadFrequently:true}),W=1080,H=1920;
const lime='#ccff32',white='#f6fcff',ink='#040d16',aqua='#60ecff',gray='#acbfcb',mono='"Menlo"',latin='"Helvetica Neue",Arial',cn='"PingFang SC","Hiragino Sans GB",sans-serif';
const {PI,sin,cos,max,min,round,abs,pow,hypot,sqrt}=Math,tau=PI*2,clip=x=>min(1,max(0,x)),mix=(a,b,u)=>a+(b-a)*u,norm=(t,a,b)=>clip((t-a)/(b-a)),ease=x=>1-(1-clip(x))**4,E=(t,a,b)=>ease(norm(t,a,b)),S=(t,a,b)=>{let u=norm(t,a,b);return u*u*(3-2*u)},B=(t,a,b)=>{let u=norm(t,a,b);return u<.5?8*u**4:1-8*(1-u)**4};
const save=()=>g.save(),end=()=>g.restore(),alpha=u=>g.globalAlpha*=clip(u),move=(x,y)=>g.translate(x,y),zoom=x=>g.scale(x,x);
function box(x,y,w,h,r,fill,edge,l=2){g.beginPath();g.roundRect(x,y,w,h,r);if(fill){g.fillStyle=fill;g.fill()}if(edge){g.strokeStyle=edge;g.lineWidth=l;g.stroke()}}
function rect(x,y,w,h,c){g.fillStyle=c;g.fillRect(x,y,w,h)}
function dot(x,y,r,c,s,l=1){g.beginPath();g.arc(x,y,r,0,tau);if(c){g.fillStyle=c;g.fill()}if(s){g.strokeStyle=s;g.lineWidth=l;g.stroke()}}
function path(p,c,l=2,fill=null){g.beginPath();for(let [x,y] of p)g.lineTo(x,y);if(fill){g.closePath();g.fillStyle=fill;g.fill()}if(c){g.strokeStyle=c;g.lineWidth=l;g.stroke()}}
function txt(s,x,y,z,c=white,w=600,f=cn,align='left',spacing=0,stroke=0){
 g.font=w+' '+z+'px '+f;g.textAlign=align;g.textBaseline='middle';g.letterSpacing=spacing+'px';g.fillStyle=c;
 if(stroke){g.strokeStyle=c;g.lineWidth=stroke;g.strokeText(s,x,y)}g.fillText(s,x,y);return g.measureText(s).width;
}
function code(s,x,y,z=25,c=white,align='left',sp=1.4){return txt(s,x,y,z,c,600,mono,align,sp)}
function grad(y,h,...cols){let f=g.createLinearGradient(0,y,0,y+h);cols.forEach((col,i)=>f.addColorStop(i/(cols.length-1),col));return f}
function glow(x,y,r,c){let f=g.createRadialGradient(x,y,0,x,y,r);f.addColorStop(0,c);f.addColorStop(1,c.slice(0,7)+'00');rect(x-r,y-r,r*2,r*2,f)}
function light(color,blur=18){g.shadowBlur=blur;g.shadowColor=color}
function mark(x,y,k,c=lime){save();move(x,y);zoom(k);path([[-52,31],[-13,-34],[2,-9],[14,-27],[52,31],[12,31],[3,15],[23,15],[14,1],[-3,27],[-14,9],[-8,0],[-13,-8],[-36,31]],null,0,c);end()}
function brand(x,y,k=1,c=white){save();move(x,y);zoom(k);mark(32,-1,.62);move(74,0);g.transform(1,0,-.115,1,0,0);txt('AI4Snow',0,0,49,c,900,latin,'left',-2,1.1);end()}
function big(s,x,y,size,color,anchor='left'){save();move(x,y);g.transform(1,0,-.15,1,0,0);txt(s,0,0,size,color,800,cn,anchor,-size*.025,size*.046);end()}
function label(s,x,y,co=lime){save();move(x,y);for(let i=0;i<3;i++)path([[i*14,12],[i*14+9,-12]],co,6);code(s,58,2,24,co);end()}
let cache=new Map();
async function load(f){if(cache.has(f)){let hit=cache.get(f);cache.delete(f);cache.set(f,hit);return;}let im=new Image;im.src=f+'.jpg';await im.decode();cache.set(f,im);if(cache.size>42)cache.delete(cache.keys().next().value)}
function photo(f,x,y,w,h,m,cy=.5,rad=0,cx=.5){
 let p=poses[f],s=max(w/720,h/1280)*m,tx=min(x,max(x+w-720*s,x+cx*w-p.center[0]*s)),ty=min(y,max(y+h-1280*s,y+cy*h-p.center[1]*s));
 save();box(x,y,w,h,rad);g.clip();g.drawImage(cache.get(f),tx,ty,720*s,1280*s);end();
 return p.p.map(([X,Y])=>[X*s+tx,Y*s+ty]);
}
function brandBar(){brand(70,155,.96);save();alpha(.88);code('SNOWBOARD',985,155,23,white,'right',3);end()}
function base(t){rect(0,0,W,H,grad(0,H,'#071420','#05121f','#03090f'));glow(810,520+sin(t*4)*80,890,'#22688759');glow(130,1600,595,'#06404a44')}
const links=[[5,6],[5,7],[6,8],[7,9],[8,10],[5,11],[6,12],[11,12],[11,13],[12,14],[13,15],[14,16]];
function skeleton(p,u,k=1){
 save();alpha(u);g.lineJoin=g.lineCap='round';
 let head=p[0],a=p[5],b=p[6],neck=[(a[0]+b[0])/2,(a[1]+b[1])/2];
 path([p[5],p[6],p[12],p[11]],null,0,'#cfff3228');
 for(let w of [10,4]){
 for(let [i,j] of links)path([p[i],p[j]],w==10?'#001427ad':i>=11?lime:white,w*k);
 path([head,neck],w==10?'#001427ad':white,w*k);
 }
 for(let i of [0,5,6,7,8,9,10,11,12,13,14,15,16]){
 let [x,y]=p[i];dot(x,y,10*k,ink,i<11?white:lime,4*k);dot(x,y,3*k,white)}
 end()
}
function rng(n){let a=sin(n*234.678+4.77)*76855.321;return a-Math.floor(a)}
function terrain(t){
 for(let j=0;j<32;j++){
 let pts=[];
 for(let i=-1;i<=54;i++){
 let x=i*21+sin(j*.18+t)*45-50,d=(x/1080-.5),y=1500+j*10+70*sin(j*.13+d*5-t*.58)-450*pow(abs(d)*1.8,2)+40*sin(i*.25+t+j*.07);
 pts.push([x,y]);if(i%2==0)dot(x,y,1.4,'#6de1ff42')
 }
 path(pts,'#5ed7ff16',1.2)}
 for(let i=0;i<180;i++){
 let x=rng(i+79)*1080,y=((rng(i)*1920-70*t+1920)%1920);
 dot(x,y,.9+1.6*rng(i*15),i%5?'#a6d6f173':'#d8ff4580')
 }
}
function chip(t,k,Y,accent){
 let r=.38+.24*t+.105*k,dx=cos(r)*.96,dy=sin(r)*.43,ex=-sin(r)*.96,ey=cos(r)*.43;
 let size=194+k*5,cy=Y;const pt=(a,b,z=0)=>[395+dx*a+ex*b,cy+dy*a+ey*b-z];
 const tile=(s,h,edge,c,w=2)=>path([pt(-s,-s,h),pt(s,-s,h),pt(s,s,h),pt(-s,s,h),pt(-s,-s,h)],edge,w,c);
 let a=pt(-size,size),b=pt(size,size),c=pt(size,-size);
 save();light(accent,18);tile(size,-26,accent,'#041723',2);end();
 for(let j of [0,1]){
 let q=j?a:c;
 path([q,b,[b[0],b[1]+25],[q[0],q[1]+25]],'#a6fbff8a',1,grad(b[1]-115,150,'#4695a180','#0f3e52','#061524'));
 for(let i=0;i<48;i++){
 let v=i/48,x=mix(q[0],b[0],v),y=mix(q[1],b[1],v);
 path([[x,y+7],[x,y+18]],i%7===0?accent:'#a4e8ff7d',1.7)
 }}
 tile(size,0,'#cefcff',grad(cy-110,262,k===1?'#226371':'#103049','#06141dfc','#123351'),2.3);
 tile(size-10,1,accent,null,1.2);
 save();g.transform(dx,dy,ex,ey,395,cy);
 for(let j=0;j<4;j++){
 g.rotate(PI/2);
 for(let i=0;i<25;i++){
  let x=i*10-120,y=66+rng(29*i)*55,x2=x*1.36;
  path([[x,y],[x,130],[x2,130+abs(x-x2)],[x2,size-17]],i%6===1?accent:'#56cbef65',1.7);
  dot(x,y,3,i%6===1?accent:'#82deed82')
 }
 }
 for(let j=0;j<4;j++)box(-104-j*9,-104-j*9,208+j*18,208+j*18,13,null,j===0?accent:'#7fe0ff6c',1.6);
 end();
 if(k===2){
 save();light(lime,32);tile(97,23,lime,'#172f28',3);end();
 tile(91,26,lime,'#112923');
 save();g.transform(dx,dy,ex,ey,395,cy-27);mark(0,0,1.56);end();
 }else if(k===1){
 for(let z=0;z<4;z++){
 let h=cy-24-z*32-5*cos(t*6+z*.64);
 save();g.transform(dx,dy,ex,ey,395,h);
 if(z===3){light(lime,24);box(-100,-125,200,250,8,lime);g.shadowBlur=0}
 else box(-100,-125,200,250,8,'#16454df2','#88f8ff',3);
 for(let j=0;j<8;j++)rect(-78,-92+j*24,j===0?65:j===7?100:155,j===0?14:6,z===3?ink:aqua);
 end();
 }
 }else{
 save();light(aqua,14);
 for(let a=0;a<3;a++){g.beginPath();g.ellipse(395,cy-9,95+a*30,41+a*12,0,0,tau);g.strokeStyle=aqua;g.lineWidth=2;g.stroke()}
 end();
 let phase=round(730+21*norm(t,0,2));
 let p=poses[phase].p,mx=poses[phase].center[0],my=max(...p.map(q=>q[1]));
 p=p.map(([x,y])=>[395+(x-mx)*.87,cy-8+(y-my)*.87]);
 save();light(aqua,12);skeleton(p,1,.75);end();
 }
}
function arch(t){
 let u=t-4.25,enter=E(u,0,.46),leave=S(u,1.79,2);
 base(t);terrain(t);save();move(0,-80*leave);brandBar();
 save();alpha(E(u,0,.22));big('AI 教练架构',77,333,108,white);end();
 move(465,985);zoom(.985+.36*(1-enter)+.023*sin(u*2.1)+.24*leave);move(-465,-985);
 let open=E(u,.02,.57)*(1-.9*leave);
 const ys=[709,1060,1411].map((v,i)=>mix(1120,v,open)+8*cos(u*4+i));
 let active=norm(u,.23,1.73);
 glow(390,ys[1],570,'#16698259');
 for(let k=2;k>=0;k--){
 let Y=ys[k],ac=k===0?aqua:lime;
 if(k>0){
 for(let j=-7;j<=7;j++){
 let x=371+j*24,y=ys[k-1],v=(u*1.55+rng(j))%1,d=mix(y,Y,v);
 path([[x,y-55],[x,Y]],j%2===0?'#7fe6fc69':'#7fe6fc31',1.15);
 rect(x-1,d-78,2,78,grad(d-78,78,ac+'00',ac));dot(x,d,3,ac);
 }
 }
 save();move(-24,0);chip(u,k,Y,ac);end();
 }
 for(let k=0;k<3;k++){
 let Y=ys[k],ac=k===0?aqua:lime,show=E(u,.08+k*.13,.39+k*.13)*(1-leave);
 save();alpha(show);move(90*(1-show),0);
 let x=654,y=Y-142;
 path([[550,Y-40],[618,Y-108],[x+8,Y-108]],ac,2);dot(550,Y-40,7,ac);dot(550,Y-40,13,null,ac,1);
 code('0'+(k+1),x+33,y+33,25,ac);rect(x+96,y+31,125,2,ac+'78');
 txt(['姿态追踪','JSBA 检索','教练回答'][k],x+22,y+105,59,k===1?lime:white,800,cn,'left',-1,1.7);
 txt(['RTMPose-X','BM25 + 向量','LangGraph'][k],x+24,y+176,36,gray,600,cn);
 end()
 }
 end();
}
function finish(t,f){
 let u=t-8.75,e=E(u,0,.28);
 photo(f,0,0,W,H,1.21+.025*sin(u*2.4),.68,0,.5);
 rect(0,0,W,H,grad(0,H,'#041223aa','#021121ba','#00152645','#0513289c'));
 save();move(530,530+70*(1-e));zoom(1+.4*(1-e));alpha(e);
 mark(0,-237,2.58);
 save();g.transform(1,0,-.126,1,0,0);txt('AI4Snow',-2,0,208,white,900,latin,'center',-9,6);end();
 save();alpha(E(u,.08,.34));txt('每一弯，都能复盘',0,185,63,lime,700,cn,'center',7,1.5);end();end();
}

function arrow(x,y){path([[x-10,y-10],[x,y],[x-10,y+10]],'#7894a6',4)}
