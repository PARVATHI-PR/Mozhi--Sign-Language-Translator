from pathlib import Path
import csv,hashlib,json,sys,time
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=Path(__file__).parent; SRC=Path('reports/phase2/data_manifest.csv')
rows=list(csv.DictReader(SRC.open(encoding='utf-8-sig',newline='')))
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
master=[];video=[];miss=[]
for i,r in enumerate(rows,1):
 p=Path(r['video_path']); h=filehash(p) if p.is_file() else ''
 cap=cv2.VideoCapture(str(p));opened=cap.isOpened();n=0;empty=0;first=None
 if opened:
  while True:
   ok,frame=cap.read()
   if not ok:break
   n+=1
   if frame is None or frame.size==0:empty+=1
   if first is None and frame is not None:first=frame.shape
 fps=cap.get(cv2.CAP_PROP_FPS) if opened else 0
 w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
 hgt=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
 cap.release();duration=n/fps if fps>0 else ''
 status='PASS' if opened and n>0 and empty==0 else 'FAIL'
 video.append({'clip_id':r['clip_id'],'video_path':str(p),'decode_status':status,'frame_count':n,'reported_fps':fps,'measured_duration_seconds':duration,'resolution':f'{w}x{hgt}' if w and hgt else '', 'empty_frame_count':empty,'error_message':'' if status=='PASS' else 'Open/decode failure or empty frames','processing_decision':'eligible for further audit' if status=='PASS' else 'preserve source; HOLD pending review'})
 master.append({**r,'file_sha256':h,'original_filename':p.name,'normalized_label':r['label'].strip(),'signer_id':'UNKNOWN','session_id':'UNKNOWN','source_video_id':'UNKNOWN','derivative_of':'UNKNOWN','annotation_validator':'UNKNOWN','annotation_validation_status':'PENDING','video_duration_seconds':duration,'actual_fps':fps,'frame_count':n,'resolution':f'{w}x{hgt}' if w and hgt else '', 'processing_status':status})
 if status!='PASS':miss.append(r['clip_id'])
 if i%50==0:print('video audit',i,'/',len(rows),flush=True)
def write(name,arr):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(arr[0].keys()));w.writeheader();w.writerows(arr)
write('master_manifest.csv',master);write('video_validation.csv',video)
print('done',len(master),'video failures',len(miss),'missing',len(miss),flush=True)
