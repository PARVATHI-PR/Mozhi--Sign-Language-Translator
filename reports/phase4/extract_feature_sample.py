from pathlib import Path
import csv,json,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from isl_model import FEATURES,SEQ_LEN,make_landmarkers,video_sequence,frame_features
OUT=Path(__file__).parent; manifest=list(csv.DictReader((OUT/'master_manifest.csv').open(encoding='utf-8-sig',newline='')))
# Fixed diagnostic subset, not a train/dev/test sample. Use 3 labels and 3 distinct clips.
chosen=[]
for row in manifest:
 if row['label'] not in [x['label'] for x in chosen]:chosen.append(row)
 if len(chosen)==3:break
cache=ROOT/'data'/'features'/'mediapipe_258_audit_v1';cache.mkdir(parents=True,exist_ok=True)
class Proxy:
 def __init__(self,inner,kind):self.inner=inner;self.kind=kind;self.count=0;self.left=0;self.right=0;self.unknown=0;self.pose=0
 def detect_for_video(self,image,ts):
  r=self.inner.detect_for_video(image,ts);self.count+=1
  if self.kind=='hand':
   for h in r.handedness:
    cat=h[0].category_name.lower()
    if cat=='left':self.left+=1
    elif cat=='right':self.right+=1
    else:self.unknown+=1
  elif r.pose_landmarks:self.pose+=1
  return r
 def close(self):self.inner.close()
extract=[];run_arrays=[]
for idx,row in enumerate(chosen):
 p=Path(row['video_path']); runs=[];stats=None
 for rep in range(2):
  hand0,pose0=make_landmarkers(ROOT/'models');hand=Proxy(hand0,'hand');pose=Proxy(pose0,'pose')
  try:x=video_sequence(p,hand,pose)
  finally:hand.close();pose.close()
  runs.append(x)
  if rep==0:stats={'sampled_frames':hand.count,'left_hand_detections':hand.left,'right_hand_detections':hand.right,'unknown_handedness_detections':hand.unknown,'pose_frames_detected':pose.pose}
 same=np.array_equal(runs[0],runs[1]);arr=runs[1];finite=bool(np.isfinite(arr).all())
 np.save(cache/(row['clip_id']+'.npy'),arr)
 meta={'clip_id':row['clip_id'],'source_sha256':row['file_sha256'],'feature_version':'mediapipe_258_audit_v1','shape':list(arr.shape),'dtype':str(arr.dtype),'sample_fps':12,'sequence_length':SEQ_LEN,'input_resize':[640,360],'feature_channels':FEATURES,'repeat_exact':same,'all_finite':finite,**stats}
 (cache/(row['clip_id']+'.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
 extract.append({'clip_id':row['clip_id'],'label':row['label'],'video_path':str(p),'feature_path':str(cache/(row['clip_id']+'.npy')),'feature_shape':str(arr.shape),'dtype':str(arr.dtype),'finite':finite,'repeat_exact':same,**stats})
 run_arrays.append(arr)
with (OUT/'feature_extraction_sample.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=extract[0].keys());w.writeheader();w.writerows(extract)
# Direct identical-frame test through shared frame_features, fresh VIDEO trackers each time.
p=Path(chosen[0]['video_path']);cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS) or 25;frames=[]
for i in range(10):
 ok,bgr=cap.read()
 if not ok:break
 frames.append(cv2.cvtColor(cv2.resize(bgr,(640,360)),cv2.COLOR_BGR2RGB))
cap.release();outputs=[]
for _ in range(2):
 h,pz=make_landmarkers(ROOT/'models');seq=[]
 try:
  for i,rgb in enumerate(frames):seq.append(frame_features(rgb,h,pz,1000+i*40))
 finally:h.close();pz.close()
 outputs.append(np.asarray(seq))
direct={'frame_count':len(frames),'shape':list(outputs[0].shape),'all_finite':bool(np.isfinite(outputs[0]).all()),'exact_match':bool(np.array_equal(outputs[0],outputs[1])),'max_abs_difference':float(np.max(np.abs(outputs[0]-outputs[1]))) if outputs[0].size else None}
(OUT/'train_live_consistency_result.json').write_text(json.dumps(direct,indent=2),encoding='utf-8')
print(json.dumps({'feature_samples':extract,'same_frame_shared_extractor':direct},indent=2),flush=True)
