import cv2 as cv,numpy as np,os,subprocess
from pathlib import Path
for name,base in [('AI4Snow_1788',575),('IMG_1788_Coach',700)]:
 file='../'+name+'_Plus3s.mp4'
 before=cv.VideoCapture('../'+name+'.mp4');after=cv.VideoCapture(file)
 assert (after.get(3),after.get(4),after.get(5),after.get(7))==(1080,1920,50,base+150)
 meta=subprocess.run([os.environ['FF'],'-hide_banner','-i',file],capture_output=True,text=True).stderr
 print([ln for ln in meta.splitlines() if 'Duration:' in ln or 'Stream #' in ln])
 assert 'Audio:' not in meta
 imgs=[];pts=[]
 for j in range(base+150):
  ok,img=after.read(); assert ok
  pts.append(after.get(cv.CAP_PROP_POS_MSEC))
  if j<base:
   ok2,old=before.read();assert ok2 and np.array_equal(old,img),j
  if j-base in [-1,0,8,25,41,59,80,99,116,127,138,149]:imgs.append(cv.resize(img,(198,352),interpolation=cv.INTER_AREA))
 print(name,'original frames identical',base,'time steps',min(np.diff(pts)),max(np.diff(pts)))
 assert not after.read()[0]
 assert np.allclose(np.diff(pts),20,atol=.1)
 cv.imwrite(str(Path(os.environ['A4WORK'])/(name+'-new.jpg')),np.vstack([np.hstack(imgs[k:k+4]) for k in range(0,12,4)]))
