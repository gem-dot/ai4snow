from pathlib import Path
import os,cv2 as c,numpy as n,json
root=Path(os.environ['A4WORK'])
p=json.loads((root/'pose.json').read_text()); frames=[]
for i in [216,231,246,259,267,272,278,284,288,292,297,302,307,312,317,320,689,699,709,718,725,730,735,740,745,749,753,760,775,781,785,790,798,802,807,812,817,822,827,831]:
 im=c.resize(c.imread(str(root/f'{i}.jpg')),(720,1280),interpolation=3)
 d=p[str(i)]; a=n.array(d['p']).astype(int)
 for j,k in [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(12,14),(13,15),(14,16)]:c.line(im,a[j],a[k],(22,30,230) if j%2 else (15,200,28),3)
 for j,(x,y) in enumerate(a):
  if j<5:continue
  c.circle(im,(x,y),6,(150,100,0),-1)
  c.putText(im,str(j),(x+2,y-5),0,.44,(40,150,200),2)
 x,y=n.clip(n.array(d['center']).astype(int),[241,221],[479,1059]); im=im[y-220:y+220,x-240:x+240]
 c.putText(im,str(i),(4,32),0,.93,(20,180,240),3);frames.append(c.resize(im,(324,297)))
for j in range(2):c.imwrite(str(root/f'check{j}.jpg'),n.vstack([n.hstack(frames[i:i+4]) for i in range(j*20,j*20+20,4)]))
