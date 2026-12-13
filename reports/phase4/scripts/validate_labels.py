from pathlib import Path
import csv,json,sys
root=Path(__file__).resolve().parents[3]
labels=json.loads((root/'artifacts/labels.json').read_text(encoding='utf-8'))
ck=__import__('torch').load(root/'artifacts/isl_gru.pt',map_location='cpu',weights_only=False)
rows=list(csv.DictReader((root/'reports/phase4/master_manifest.csv').open(encoding='utf-8-sig',newline='')))
errors=[]
if len(labels)!=len(set(labels)):errors.append('duplicate label strings')
if ck.get('classes')!=labels:errors.append('checkpoint class order differs')
for i,label in enumerate(labels):
 if labels[i]!=label:errors.append('roundtrip failed at '+str(i))
for r in rows:
 if int(r['label_id'])<0 or int(r['label_id'])>=len(labels) or labels[int(r['label_id'])]!=r['label']:errors.append('manifest mapping failed '+r['clip_id'])
if errors:print('FAIL',errors[:20]);sys.exit(1)
print('PASS',len(labels),'ordered labels roundtrip; manifest mappings',len(rows),'checkpoint output indices in range 0..',len(labels)-1)
