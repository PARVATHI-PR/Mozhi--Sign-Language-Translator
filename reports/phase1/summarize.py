from pathlib import Path
import csv, json
from collections import defaultdict
import torch
OUT=Path(__file__).parent
pred=list(csv.DictReader((OUT/'predictions.csv').open(encoding='utf-8-sig',newline='')))
labels=json.loads(Path('artifacts/labels.json').read_text(encoding='utf-8'))
by=defaultdict(list)
for p in pred: by[p['expected_label']].append(p)
fields=['class_name','support','correct','incorrect','top1_accuracy','precision','recall','f1']
with (OUT/'classification_report.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for label in labels:
  items=by[label]; tp=sum(p['predicted_label']==label for p in items); sup=len(items)
  predicted=sum(p['predicted_label']==label for p in pred); precision=tp/predicted if predicted else 0
  recall=tp/sup if sup else 0; f1=2*precision*recall/(precision+recall) if precision+recall else 0
  w.writerow(dict(class_name=label,support=sup,correct=tp,incorrect=sup-tp,
    top1_accuracy=tp/sup if sup else '',precision=precision if sup else '',recall=recall if sup else '',f1=f1 if sup else ''))
err=[]
for p in pred:
 if p['correct'].lower()=='false':
  err.append({'error_id':f"E{len(err)+1:03d}",'affected_clip_class':p['clip_id']+' / '+p['expected_label'],
   'expected_output':p['expected_label'],'actual_output':p['predicted_label'],'category':'Model (provisional; source not isolated)',
   'evidence':'Fixed-sample checkpoint inference; one clip/class; signer unknown','root_cause_status':'Unconfirmed',
   'diagnosis_confidence':'Low','severity':'High for demo correctness','suggested_investigation':'Inspect clip, landmark coverage, timing, and label/reference with fluent signer.'})
with (OUT/'error_register.csv').open('w',newline='',encoding='utf-8-sig') as f:
 fields=['error_id','affected_clip_class','expected_output','actual_output','category','evidence','root_cause_status','diagnosis_confidence','severity','suggested_investigation']
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(err)
