import cv2,numpy as np,json,os,subprocess,shutil
from PIL import Image,ImageDraw
from skimage.metrics import structural_similarity
root="/quality-fp8"
a=cv2.VideoCapture(root+"/bf16/smoke.mp4");b=cv2.VideoCapture(root+"/sage/smoke.mp4")
fps=a.get(cv2.CAP_PROP_FPS)
psnrs=[];ssims=[];temporal=[];thumbs=[]
lastx=lasty=None
idx=0
while True:
 ok,x=a.read();ok2,y=b.read()
 if not ok or not ok2:break
 d=x.astype(np.float32)-y.astype(np.float32)
 mse=np.mean(d*d);psnrs.append(float(10*np.log10(255**2/max(mse,1e-12))))
 gx=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY);gy=cv2.cvtColor(y,cv2.COLOR_BGR2GRAY)
 ssims.append(float(structural_similarity(gx,gy,data_range=255)))
 if lastx is not None:
  dx=x.astype(np.float32)-lastx;dy=y.astype(np.float32)-lasty
  temporal.append(float(np.sqrt(np.mean((dx-dy)**2))))
 if idx in [0,24,48,72,96,123]:
  ix=Image.fromarray(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)).resize((448,256))
  iy=Image.fromarray(cv2.cvtColor(y,cv2.COLOR_BGR2RGB)).resize((448,256))
  thumbs.append((idx,ix,iy))
 lastx=x.astype(np.float32);lasty=y.astype(np.float32);idx+=1
a.release();b.release()
result=dict(frames_compared=idx,fps=fps,psnr_mean_db=float(np.mean(psnrs)),psnr_min_db=float(min(psnrs)),ssim_grayscale_mean=float(np.mean(ssims)),ssim_min=float(min(ssims)),temporal_difference_rmse_mean=float(np.mean(temporal)),note="Pairwise decoded-output similarity, not a perceptual quality or audio-sync guarantee")
canvas=Image.new("RGB",(896,40+len(thumbs)*280),"white");draw=ImageDraw.Draw(canvas)
draw.text((10,10),"BF16 baseline",fill="black");draw.text((458,10),"Sage INT8/FP8",fill="black")
for j,(idx,x,y) in enumerate(thumbs):
 yy=40+j*280;draw.text((10,yy),"frame %d"%idx,fill="black");canvas.paste(x,(0,yy+20));canvas.paste(y,(448,yy+20))
canvas.save(root+"/comparison.png")
ff=shutil.which("ffmpeg")
if not ff:
 try:
  import imageio_ffmpeg
  ff=imageio_ffmpeg.get_ffmpeg_exe()
 except:pass
if ff:
 audio=[]
 for name in ['bf16','sage']:
  p=subprocess.run([ff,'-v','error','-i',root+'/'+name+'/smoke.mp4','-vn','-f','f32le','-ac','2','-ar','48000','-'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  audio.append(np.frombuffer(p.stdout,dtype=np.float32).copy())
 if all(x.size for x in audio):
  n=min(map(len,audio));x,y=[z[:n] for z in audio];d=x-y
  result['audio']=dict(samples_compared=n,correlation=float(np.corrcoef(x,y)[0,1]),rmse=float(np.sqrt(np.mean(d*d))),relative_l2=float(np.linalg.norm(d)/max(np.linalg.norm(x),1e-12)))
json.dump(result,open(root+"/quality.json","w"),indent=2);print(json.dumps(result,indent=2))
