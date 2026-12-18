from pathlib import Path
import cv2 as cv,numpy as np,os,subprocess
wd=Path(os.environ.get('A4WORK','/tmp/ai4snow-1788/master'))
for name,n,frames in [('AI4Snow_1788',575,[0,58,116,179,230,315,374,423,473,525,553,574]),('IMG_1788_Coach',700,[10,60,123,231,277,360,413,459,540,625,675,699])]:
 f=Path('..')/(name+'.mp4')
 meta=subprocess.run([os.environ['FF'],'-hide_banner','-i',str(f)],capture_output=True,text=True).stderr
 assert 'Audio:' not in meta and 'location.ISO6709' not in meta and 'Video: h264' in meta
 cap=cv.VideoCapture(str(f));assert (cap.get(3),cap.get(4),cap.get(5),cap.get(7))==(1080,1920,50,n)
 images=[];sd=[];i=0
 while True:
  ok,im=cap.read()
  if not ok:break
  if i in frames:images.append(cv.resize(im,(243,432),interpolation=cv.INTER_AREA))
  sd.append(im[::14,::14].std());i+=1
 assert i==n and min(sd)>10
 print(name,n,round(min(sd),1),[x.strip() for x in meta.splitlines() if 'Duration:' in x or 'Stream #' in x])
 cv.imwrite(str(wd/(name+'.jpg')),np.vstack([np.hstack(images[j:j+4]) for j in range(0,len(images),4)]))
