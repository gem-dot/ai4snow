/* Original vector artwork for AI4Snow. All layers are local, including the rider. */
(function(root){
  'use strict';
  let seed=42;
  const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
  const f=v=>+v.toFixed(1);
  const path=(d,c,more='')=>'<path d="'+d+'" fill="'+c+'" '+more+'/>';
  const line=(d,c,w,o=1)=>path(d,'none','stroke="'+c+'" stroke-width="'+w+'" opacity="'+o+'" stroke-linecap="round" stroke-linejoin="round"');
  const group=(a,s)=>'<g '+a+'>'+s+'</g>';
  const spot=(x,y,r,c)=>'<circle cx="'+f(x)+'" cy="'+f(y)+'" r="'+f(r)+'" fill="'+c+'"/>';
  const P=(x,y)=>f(x)+' '+f(y);
  const tr=(x,y,s=1)=>'transform="translate('+P(x,y)+') scale('+s+')"';
  function trees(x1,x2,y,step,hue,scale) {
    let out='';
    for(let x=x1;x<x2;){
      const height=(.57+rand()*.86)*scale, w=height*(.11+rand()*.11);
      const yy=y(x);
      let d='M'+P(x,yy-height);
      for (let dir of [1,-1]){
        const pts=[];
        for(let i=1;i<=5;i++){
          const yh=yy-height+i*height/5;
          pts.push(P(x+dir*w*(.12+i*.19),yh),P(x+dir*w*.1,yh-height*.105));
        }
        if(dir===1)d+='L'+pts.join(' ');
        else d+='L'+pts.reverse().join(' ');
      }
      out+=path(d+'Z',hue);
      x+=step*(.34+rand());
    }
    return out;
  }
  function crag(points,base,lit,shade,deep,ice){
    // Broken ridgelines, alternating faces and narrow snow couloirs.
    let crest=[points[0]];
    for(let i=1;i<points.length;i++){
      const [a,b]=points[i-1], [x,y]=points[i], m=Math.max(1,Math.floor((x-a)/14));
      for(let j=1;j<=m;j++)crest.push([a+(x-a)*j/m,b+(y-b)*j/m+(j===m?0:(rand()-.45)*14)]);
    }
    const ridge='M'+crest.map(p=>P(...p)).join(' L');
    const mass=ridge+'L'+P(crest.at(-1)[0]+60,base)+' H'+f(crest[0][0]-60)+'Z';
    let out=path(mass,lit);
    for(let i=1;i<crest.length;i++){
      const [x,y]=crest[i-1],[a,b]=crest[i],dx=a-x,dy=b-y;
      const slope=y<b, h=(base-Math.max(b,y))*(.27+.66*rand()), fl=(.1+.75*rand())*h;
      if(slope || rand()<.23){
        out+=path('M'+P(x,y)+'L'+P(a,b)+' '+P(a+fl*.31,b+h*.33)+' '+P(a+fl*.24,b+h*.31)+' '+P(a+fl*.62,b+h*.73)+' '+P(x+fl,y+h)+' '+P(x+fl*.32,y+h*.54)+' '+P(x+fl*.38,y+h*.57)+' '+P(x+fl*.12,y+h*.32)+'Z',slope?(rand()>.58?shade:deep):ice);
        if(dy>6)out+=path('M'+P(x+dx*.2,y+dy*.2)+'l'+P(dx*.5,dy*.5)+' '+P(fl*.32,h*.39)+'Z',shade);
      } else if(rand()<.86) {
        out+=path('M'+P(a,b)+'l'+P(-fl*.45,h*.43)+' '+P(fl*.03,-h*.14)+' '+P(-fl*.74,h*.57)+'Z',ice);
      }
    }
    return out;
  }
  function backdrop(){
    seed=635;
    let s='<defs>'+
      '<linearGradient id="sky" x1=".2" x2=".42" y1="0" y2="1"><stop stop-color="#77ccf1"/><stop offset=".6" stop-color="#e8f7ff"/><stop offset="1" stop-color="white"/></linearGradient>'+
      '<linearGradient id="haze"><stop stop-color="#e3f6ff"/><stop offset=".37" stop-color="#e3f6ff" stop-opacity=".68"/><stop offset=".7" stop-color="#e3f6ff" stop-opacity="0"/></linearGradient>'+
      '<linearGradient id="snow" x2=".28" y2="1"><stop stop-color="#d7eefb"/><stop offset=".3" stop-color="#fdfefe"/><stop offset=".78" stop-color="#f5fcff"/><stop offset="1" stop-color="#d9ecff"/></linearGradient>'+
      '<linearGradient id="jacket" x1=".28" x2=".8" y1="0" y2="1"><stop stop-color="#ff8d37"/><stop offset=".42" stop-color="#ff5c20"/><stop offset="1" stop-color="#e7360e"/></linearGradient>'+
      '<linearGradient id="glass" x1=".2" x2=".38" y1="0" y2="1"><stop stop-color="#fff7b2"/><stop offset=".23" stop-color="#ffc646"/><stop offset=".52" stop-color="#ff6b23"/><stop offset=".9" stop-color="#9b2e31"/></linearGradient>'+
      '<linearGradient id="board"><stop stop-color="#0d2442"/><stop offset=".55" stop-color="#27588b"/><stop offset="1" stop-color="#071d3a"/></linearGradient>'+
      '</defs><rect width="1440" height="600" fill="url(#sky)"/>';
    s+=spot(1222,102,68,'#fff4c5')+spot(1222,102,78,'#fff4c526');
    s+=group('fill="white" opacity=".66"', '<path d="M590 106l228 -24 -52 10 179 -6 -172 17 19 -6zM1080 119l286 -35 -122 23 193 -6 -80 14zM904 142l158 -4 -233 17 69 -10 -185 11zM415 49l180 -20 -81 12 147 -4 -192 15z"/>');
    s+=crag([[-40,231],[112,224],[207,265],[257,247],[346,263],[425,203],[468,220],[612,126],[647,150],[686,125],[710,143],[794,78],[823,107],[843,100],[920,159],[1007,206],[1102,132],[1140,160],[1238,126],[1262,151],[1369,118],[1510,141]],420,'#f5fcff','#a5d4ef','#8bbde3','#d1e9fb');
    s+=crag([[-40,228],[28,249],[82,236],[188,297],[254,279],[374,314],[442,229],[473,253],[534,202],[568,235],[617,218],[681,267],[723,224],[886,319],[1017,221],[1060,229],[1113,160],[1142,181],[1185,151],[1246,219],[1316,187],[1353,213],[1422,150],[1510,138]],458,'#f6fcff','#639bd0','#487fb7','#b3d3ef');
    s+=path('M-30 242L97 266 213 310 283 307 446 350 586 330 721 354 890 389 1094 305 1198 311 1312 260 1498 275V493H-30Z','#74a8ce');
    s+=trees(-10,1455,x=>351+40*Math.cos((x-822)/235)-Math.abs(x-720)*.055,11,'#76a9cf',21);
    s+=path('M-50 325Q182 312 358 366T684 398L855 422 1079 369 1153 389 1465 300V550H-50Z','#4579a7');
    s+=trees(930,1450,x=>436-(x-930)*.23+Math.sin(x*.021)*8,13,'#386c97',42);
    s+=path('M-12 338C208 313 464 420 703 432S1219 365 1450 301L1450 490H-12Z','#315c83');
    s+=trees(-10,573,x=>364+x*.15+Math.sin(x*.018)*11,13,'#254e74',42);
    s+=trees(1142,1456,x=>398-(x-1142)*.22,22,'#24567d',70);
    s+=path('M0 0H1440V475H0Z','url(#haze)');
    s+=path('M0 312 Q295 391 575 390 T981 406 Q1140 382 1440 330 V602H0Z','url(#snow)');
    s+=path('M0 327Q302 386 457 384Q247 396 82 365L348 421Q102 402 0 375Z','#c3e1f5');
    s+=path('M1440 338Q1140 395 965 425Q1327 381 1440 369ZM1440 394L1267 423 1440 408Z','#bcdcf4');
    s+=path('M0 478Q265 508 765 449C505 505 351 542 0 570Z','#dfedf9');
    s+=path('M1440 546Q1125 506 815 554L1166 542 897 579Q1046 563 1440 589Z','#bedcf3');
    for(let i=0;i<110;i++){
      const x=rand()*1520-120,y=417+rand()*218,w=rand()*140;
      s+=line('M'+P(x,y)+'l'+P(w,-w*.12),i%2?'#95c6e8':'#fff',rand()*1.6+.4,.12+rand()*.46);
    }
    return s;
  }
  function rider(hip,bend,keypoints,hidden,frame){
    const navy='#0b2340',dark='#071b30',mid='#254568',lit='#426994',blue='#8ebde2',orange='#ff6625',red='#bd270e',warm='#ffc76a',white='#f6fbff';
    const h=hip, y=-134+bend*.44;
    const front=[-79+h*.38-bend*.2,-88+bend*.13],back=[24+h*.35,-77+bend*.18];
    // A two-segment leg with an articulated, tapered trouser shape.
    function leg(knee,foot,x,near){
      const a=P(x,y),b=P(...knee),c=P(foot,-14);
      let s=line('M'+a+'L'+b+' '+c,dark,53);
      s+=line('M'+a+'L'+b+' '+c,near?mid:navy,48);
      s+=path('M'+P(x-15,y-13)+'L'+P(knee[0]-23,knee[1]-14)+' l-3 15 18 15 9 -13 15 -4Z',near?lit:mid);
      s+=path('M'+P(x+8,y+15)+'L'+P(knee[0]+20,knee[1]+6)+' '+P(foot+25,-21)+' l-39 -2 15 -23 -20 -12Z',navy);
      s+=line('M'+P(knee[0]-18,knee[1]+1)+'L'+P(foot-17,-31),near?lit:mid,7);
      s+=path('M'+P(foot-28,-17)+' l7 -26 39 -1 4 30Z',dark);
      s+=group(tr(foot,-12),
        path('M-22 -16L24 -16 25 9 15 15 -36 13 Q-44 4 -32 -3Z',navy)+
        path('M-21 -9l5 -4 20 1 -12 14 -22 1Z',white)+
        path('M18 -21l7 1 7 25 -11 3Z',orange)+
        line('M-36 10L24 9',blue,4)+line('M-11 -15l-9 11M-3 -15l-8 11',dark,4));
      return s;
    }
    let s='';
    s+=path('M-195 -6Q-177 2 -144 5L130 -5Q164 -6 176 -19L172 -7Q170 1 143 7L-155 27Q-190 27 -195 -6Z','url(#board)');
    s+=path('M-183 1L-113 7 61 -1 -56 15 -165 17Z','#77c3e4');
    s+=path('M-195 -6Q-185 25 -156 23L146 4Q167 0 176 -19Q177 5 142 11L-154 31Q-192 31 -195 -6Z',orange);
    s+=line('M-171 30L-126 32M-100 27L70 16',white,3);
    s+=leg(back,71,h+19,false)+leg(front,-69,h-19,true);
    s+=group(tr(h,y),
      path('M-50 -24L30 -27 44 2 31 26 13 31 -47 19 -68 4Z',navy)+
      path('M-51 1Q-7 9 38 -9L42 3Q4 24 -44 14Z',dark)+
      // Rear arm sweeping out to the right.
      path('M-19 -108Q6 -117 29 -102L74 -82 119 -91 132 -67 83 -44Q68 -37 45 -45L1 -61Z',red)+
      path('M-20 -110Q6 -118 30 -107L74 -87 113 -95 124 -75 72 -54 16 -69Z',orange)+
      path('M-11 -108Q12 -118 32 -103L79 -86 113 -95 116 -88 71 -76Z','#ffaf54')+
      path('M112 -95l18 -4 9 23 -16 9Z',navy)+
      path('M126 -92l14 -11 23 -4q9 1 0 7l-13 3 20 -2q9 0 6 8l-18 10 -21 4Z',dark)+
      path('M139 -99l22 -5 -10 8 -15 5Z',lit)+
      // Jacket and collar.
      path('M-83 -121L-36 -134Q7 -118 18 -84L36 -37 51 -11Q19 15 -58 2L-69 -6 -62 -40 -98 -81Z',red)+
      path('M-92 -117Q-76 -136 -37 -137L-20 -121 6 -105 20 -69 17 -51 35 -25 42 -12Q10 3 -39 -3L-56 -12 -50 -52 -104 -90Z','url(#jacket)')+
      path('M-84 -124L-60 -135 -38 -138 -24 -123 -46 -117 -71 -92Z',warm)+
      path('M-21 -112L-24 -72 3 -48 -22 -50 16 -14 4 -13 -37 -50 -56 -73Z','#d8360f')+
      path('M-46 -137L-10 -148Q9 -140 12 -117L9 -103 -7 -97Z','#ce310c')+
      path('M-44 -138L-9 -151Q12 -143 11 -128L-4 -133Z','#ff9141')+
      line('M-39 -116L-12 -63 18 -18',navy,3)+
      line('M-41 -114L-14 -60 15 -20','#ffb364',1.5)+
      line('M-4 -90l10 12',navy,3)+
      path('M-31 -101l10 -3 8 8 -6 -1 -3 4Z',white)+
      path('M-52 -136L-26 -126 -37 -113 -78 -108 -99 -116 -102 -136Z',navy)+
      path('M-86 -125L-51 -131 -66 -119 -94 -119Z',lit)+
      // Helmet, goggle band, mirrored lens and buff.
      path('M-111 -166L-41 -169 -50 -133 -84 -119 -104 -130Z',dark)+
      path('M-118 -161Q-121 -195 -86 -202Q-45 -209 -37 -169L-38 -151 -49 -143 -66 -147 -72 -161Z',navy)+
      path('M-117 -164Q-119 -194 -89 -201Q-60 -207 -46 -182L-75 -189 -88 -184 -93 -174Z',mid)+
      path('M-111 -183Q-93 -207 -62 -194L-84 -193 -103 -184Z',blue)+
      path('M-119 -166L-97 -176 -51 -172 -42 -177 -40 -169 -86 -160Z',lit)+
      path('M-120 -168L-115 -145Q-108 -137 -94 -141L-74 -145 -60 -162Q-62 -180 -92 -178Z',dark)+
      path('M-117 -165L-111 -148Q-109 -144 -98 -145L-77 -149 -66 -162Q-70 -176 -92 -173Z','url(#glass)')+
      path('M-113 -164L-94 -171 -101 -157 -96 -160 -100 -150Z',warm)+
      path('M-115 -151L-106 -155 -100 -151 -89 -161 -83 -157 -73 -160 -79 -151 -104 -145Z','#95342f')+
      line('M-112 -166l20 -6 13 1',white,2.6)+line('M-63 -164l21 -2',orange,4.5)+
      spot(-54,-155,4,lit)+
      // Leading arm, folded cuff and glove.
      path('M-71 -115Q-94 -122 -111 -101L-128 -69 -181 -55 -177 -23 -113 -28Q-102 -28 -92 -41L-62 -75Z',red)+
      path('M-74 -118Q-98 -123 -111 -103L-133 -70 -178 -56 -173 -32 -116 -40 -105 -45 -73 -83Z','url(#jacket)')+
      path('M-73 -117Q-95 -122 -106 -103L-129 -70 -151 -61 -125 -62 -111 -80 -96 -87Z','#ffb15d')+
      path('M-113 -78L-96 -66 -101 -59 -123 -64Z','#ce2a09')+
      path('M-101 -99L-89 -95 -96 -78 -110 -82Z',navy)+
      line('M-101 -94l7 3M-103 -90l6 3',white,1.5)+
      path('M-184 -55l14 -3 7 32 -16 5Z',navy)+
      path('M-179 -51L-203 -49 -224 -34Q-229 -28 -222 -25L-206 -29 -193 -26 -205 -18Q-209 -10 -201 -11L-179 -21 -174 -33Z',dark)+
      path('M-185 -46l-16 3 -13 10 23 -4Z',mid));
    if(hidden){
      s+=group('opacity=".89"',path('M-156 -260L-110 -275H129V-36L-8 -37 -96 -59Z','#dceaef')+
        '<text x="-10" y="-137" font-size="17" text-anchor="middle" fill="#1c3f5e" font-weight="700">关键信号缺失</text>');
    }
    if(keypoints&&!hidden){
      const pts=[[-69,-12],front,[h,y],[...back],[71,-12],[h-59,y-105],[h-90,y-163],[h-117,y-57],[h-184,y-38],[h+67,y-66],[h+139,y-88]];
      const skeleton='M'+[0,1,2,3,4].map(i=>P(...pts[i])).join('L')+'M'+[2,5,6].map(i=>P(...pts[i])).join('L')+'M'+[8,7,5,9,10].map(i=>P(...pts[i])).join('L');
      s+=line(skeleton,'#061835',6,.7)+line(skeleton,'#99f6ff',3);
      for(const [x1,y1] of pts)s+=spot(x1,y1,6,navy)+spot(x1,y1,3.9,'white');
      s+=line('M0 10V'+f(y)+'H'+f(h),'#fff',2.1);
      s+=spot(0,10,10,navy)+spot(0,10,7,'#36dfff')+spot(h,y,10,navy)+spot(h,y,7,'#ff822e');
    }
    return s;
  }
  function draw(row,toggle){
    seed=221;
    const x=1015+row.board, phase=row.frame%100, y=478+10*Math.sin(phase*.0314);
    const local=(row.hip??row.board)-row.board;
    const sign=1-2*(Math.floor(row.frame/100)%2===0?1:0);
    const amount=Math.abs(local)/54, lean=amount*54;
    let s='';
    let trail=path('M-133 18Q110 44 387 -52L449 -103 671 -115Q292 52 -91 34Z','#bcdaf1');
    trail+=line('M-144 24Q192 54 526 -123','#4e8dc5',4,.68)+line('M-112 29Q201 57 523 -114','white',4);
    trail+=path('M-214 37L-51 19 216 -2 100 25 -129 52Z','#96bdda');
    trail+=path('M-171 32L-7 31 62 42 -27 43 61 51 -230 81 -98 51Z','#c1def2');
    trail+=path('M75 -2Q192 -28 255 -103L198 -51 341 -136 295 -94 444 -147 363 -105 403 -112 252 -23 286 -29 222 -8 311 -19 112 11Z','#faffff');
    trail+=path('M83 3Q261 -45 357 -102L288 -50 404 -84 233 -7Z','#dceffc');
    for(let i=0;i<100;i++){
      const pct=(rand()+row.frame*.017)%1,xx=103+pct*356,yy=3-pct*(35+rand()*135);
      trail+=spot(xx,yy,.75+rand()*3.5,rand()>.08?'white':'#a3cce8');
    }
    const board=group('transform="rotate('+f(3-amount*7)+')"',rider(lean,(amount-.5)*25,toggle,row.hip===null,row.frame));
    for(let i=0;i<28;i++){
      const pct=(rand()+row.frame*.025)%1;s+=spot(-107+pct*302,48-pct*(8+rand()*48),.75+rand()*3.7,'white');
    }
    return group('transform="translate('+P(x,y)+') scale('+sign+' 1)"',trail+board+s);
  }
  const art={backdrop,draw};
  if(typeof module!=='undefined'&&module.exports)module.exports=art;else root.Powder=art;
})(globalThis);
