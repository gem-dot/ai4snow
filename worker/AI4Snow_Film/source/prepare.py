"""Read the cached test2 joints and original 50 fps frames without touching the project."""
import cv2 as cv, numpy as np, json, torch, os
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
os.chdir(Path(__file__).parent)
work=Path(os.getenv('A4WORK','/tmp/a4snow-cut'))
work.mkdir(exist_ok=True,parents=True)
root=Path('../../ai4snow')
d=torch.load(root/'stage2A/output/test2/foundation/pose_sequence.pt',map_location='cpu',weights_only=False)
f=d['source_frame_index'].numpy()
p=d['keypoints'].numpy()
p[:,:,:2]*=[720/608,1280/1080]
poses=np.stack([np.interp(np.arange(1260),f,col) for col in p.reshape(len(p),51).T],axis=1).reshape(1260,17,3)
poses=gaussian_filter1d(poses,1.05,axis=0)
center=gaussian_filter1d(poses[:,5:,:2].mean(1),4,axis=0)
data={}; cap=cv.VideoCapture(str(root/'input/test2.MP4'))
sheet=[]
for i in range(1260):
 if not cap.grab(): break
 if not (190<=i<=260 or 425<=i<=650 or 1130<=i<=1224):continue
 _,img=cap.retrieve()
 data[i]=dict(p=poses[i,:,:2].round(2).tolist(),center=center[i].round(1).tolist())
 # Cool shadows, brighter snow and a little detail recovery for a portrait crop.
 slope=np.arange(256)/255.
 lut=np.stack([np.interp(slope,[0,.13,.55,.84,1],v) for v in [[14,43,164,235,255],[8,29,147,225,254],[3,18,119,209,252]]],1).astype(np.uint8)
 img=cv.LUT(img,lut[None,:,:])
 img=cv.addWeighted(img,1.36,cv.GaussianBlur(img,(5,5),1.15),-.36,0)
 cv.imwrite(str(work/f'{i}.jpg'),img,[cv.IMWRITE_JPEG_QUALITY,98])
 if i in range(480,600,5):
  for x,y in poses[i,5:,:2]:cv.circle(img,(round(x),round(y)),4,(0,255,244),-1)
  x,y=np.clip(center[i].astype(int),[210,165],[510,1115]); b=img[y-165:y+165,x-210:x+210]
  cv.putText(b,str(i),(5,24),0,.8,(0,255,255),2);sheet.append(cv.resize(b,(315,248)))
cv.imwrite(str(work/'tracking.jpg'),np.vstack([np.hstack(sheet[i:i+4]) for i in range(0,len(sheet),4)]))
(work/'pose.json').write_text(json.dumps(data,separators=(',',':')))
