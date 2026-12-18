from pathlib import Path
import sys,os,cv2,numpy as np,json
from scipy.ndimage import gaussian_filter1d,median_filter
root=Path(__file__).resolve().parents[3]/'ai4snow'
sys.path.insert(0,str(root))
from video_keypoint_tracker import load_detector,load_pose_model
work=Path(os.environ.get('A4WORK','/tmp/ai4snow-1788/master'))
det=load_detector(root/'model/checkpoints/yolo/yolov8x.pt')
model=load_pose_model(str(next((root/'model/rtmlib_cache/hub/checkpoints').glob('rtmpose-x*.onnx'))))
def image(i):
 return cv2.resize(cv2.imread(str(work/f'{i}.jpg')),(720,1280),interpolation=cv2.INTER_AREA)
data={}
for low,high in [(201,356),(651,924)]:
 boxes=[]; span=np.arange(low,high+1)
 for i in range(low,high+1,5):
  im=image(i); dets=det.predict(im,imgsz=832,classes=[0],conf=0.16,verbose=False)[0].boxes.data.cpu().numpy()
  if len(dets):
   box=max(dets,key=lambda b:(b[2]-b[0])*(b[3]-b[1])*b[4])
   boxes.append([i,*box[:4]])
  else:print('miss',i,flush=True)
 b=np.asarray(boxes);bb=np.stack([np.interp(span,b[:,0],c) for c in b.T[1:]],axis=1)
 print('range',low,bb.shape,flush=True)
 pts=[]
 for i,box in zip(span,bb):
  x,y,r,s=box; dx=(r-x)*.055;dy=(s-y)*.05
  p,c=model(image(i),bboxes=[[x-dx,y-dy,r+dx,s+dy]])
  pts.append(np.c_[p[0],c[0]])
 pts=np.array(pts);np.savez(work/f'raw{low}.npz',p=pts,b=bb)
 smooth=gaussian_filter1d(median_filter(pts,size=(3,1,1)),1.15,axis=0)
 center=gaussian_filter1d((bb[:,:2]+bb[:,2:])/2,3,axis=0)
 for i,kp,ctr,box in zip(span,smooth,center,bb):
  data[int(i)]=dict(p=kp[:,:2].round(2).tolist(),confidence=kp[:,2].round(3).tolist(),center=ctr.round(2).tolist(),box=box.round(1).tolist())
 (work/'pose.json').write_text(json.dumps(data,separators=(',',':')))
