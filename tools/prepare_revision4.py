"""Register supplied blink drawings and clean backing; preserve source files and panel pixels."""
from pathlib import Path
import json,hashlib,cv2,numpy as np
R=Path(__file__).resolve().parents[1];M=R/'character_materials/mukachi_kachi/revision4_originals';P=R/'projects/mukachi_kachi';D=R/'docs/verification/repair_0.4.0';D.mkdir(parents=True,exist_ok=True)
(P/'aligned').mkdir(parents=True,exist_ok=True)
base=cv2.imread(str(R/'character_materials/mukachi_kachi/base.png'),-1);H,W=base.shape[:2]
sift=cv2.SIFT_create(nfeatures=5000);mask=np.zeros((H,W),np.uint8);mask[35:260,540:810]=255
kb,db=sift.detectAndCompute(cv2.cvtColor(base,cv2.COLOR_BGRA2GRAY),mask)
manifest={}
blink_source=M/'144293AF-BF17-45E0-9F65-2D0D24772930.PNG'
backing_source=M/'3ED546B9-763F-4477-A112-0E897A623EE3.PNG'
blink=cv2.imread(str(blink_source),-1)
backing=cv2.imread(str(backing_source),-1)
if blink is None or blink.shape[1]!=blink.shape[0]*3:
 raise ValueError(f'Expected the supplied three-panel blink sheet: {blink_source}')
if backing is None:raise FileNotFoundError(backing_source)
step=blink.shape[0]
raw={}
for i,name in enumerate(['blink_open','blink_half','blink_closed']):
 raw[name]=(blink[:,i*step:(i+1)*step].copy(),blink_source,[i*step,0,(i+1)*step,step])
raw['clean_backing']=(backing,backing_source,None)
for name,(im,file,crop) in raw.items():
 ki,di=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGRA2GRAY),None)
 matches=cv2.BFMatcher().knnMatch(db,di,k=2);good=[a for a,b in matches if a.distance<.72*b.distance]
 src=np.float32([ki[m.trainIdx].pt for m in good]);dst=np.float32([kb[m.queryIdx].pt for m in good])
 A,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=10000)
 assert A is not None and inliers.sum()>=15,name
 aligned=cv2.warpAffine(im,A,(W,H),flags=cv2.INTER_LANCZOS4)
 cv2.imwrite(str(P/'aligned'/f'{name}.png'),aligned)
 error=float(np.median(np.linalg.norm((src@A[:,:2].T+A[:,2]-dst)[inliers.ravel()>0],axis=1)))
 manifest[name]={'source':str(file.relative_to(R)),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'panel_crop':crop,'transform_to_base':A.tolist(),'inliers':int(inliers.sum()),'median_error_px':error}
 print(name,int(inliers.sum()),round(error,3),A.tolist())
(P/'revision4_materials.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
from PIL import Image,ImageDraw
sheet=Image.new('RGB',(600*3,360),(60,60,70));draw=ImageDraw.Draw(sheet)
for i,name in enumerate(['blink_open','blink_half','blink_closed']):
 im=Image.open(P/'aligned'/f'{name}.png').crop((550,255,810,395)).resize((600,323));sheet.paste(im,(i*600,0),im);draw.text((i*600+5,330),name,fill='white')
sheet.save(D/'supplied_eyes_aligned.jpg')
