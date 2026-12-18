// Use the original finish() layer for all 150 added frames, moving only the footage.
photo = function(f,x,y,w,h,m,cy,rad,cx){
 const img=cache.get(f),[px,py]=poses[f].center;
 const s=1.5*(m+.13*S(f,777,835)),left=min(0,max(W-720*s,W/2-px*s));
 const dy=(1215-py*s)*S(f,720,734);
 // Extend the plain ceiling behind the fixed watermark while keeping the rider unwarped.
 const band=112;
 if(dy>0){
  const seam=Math.ceil(dy+band*s);
  g.drawImage(img,0,0,1440,2*band,left,0,720*s,seam);
  g.drawImage(img,0,2*band,1440,2560-2*band,left,seam,720*s,(1280-band)*s);
 }else g.drawImage(img,left,dy,720*s,1280*s);
};
paint=async function(i){
 const f=721+i;
 await load(f);
 save();g.lineJoin='round';g.lineCap='round';g.imageSmoothingQuality='high';rect(0,0,W,H,ink);
 finish(8.85+(review ? .77 : .86)+i/50,f);
 end();return C.toDataURL('image/jpeg',.987).split(',')[1];
};
