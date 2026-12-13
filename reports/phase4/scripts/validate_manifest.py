from pathlib import Path
import csv,json,sys
root=Path(__file__).resolve().parents[3];base=root/'reports/phase4'
rows=list(csv.DictReader((base/'master_manifest.csv').open(encoding='utf-8-sig',newline='')))
labels=json.loads((root/'artifacts/labels.json').read_text(encoding='utf-8'))
errors=[]
ids=[r['clip_id'] for r in rows]
if len(ids)!=len(set(ids)):errors.append('duplicate clip IDs')
for r in rows:
 if not Path(r['video_path']).is_file():errors.append('missing file '+r['clip_id'])
 if not r['label']:errors.append('empty label '+r['clip_id'])
 if not r['file_sha256']:errors.append('missing SHA-256 '+r['clip_id'])
 try:
  if labels[int(r['label_id'])]!=r['label']:errors.append('label ID mismatch '+r['clip_id'])
 except Exception:errors.append('invalid label ID '+r['clip_id'])
if errors:print('FAIL',len(errors),errors[:20]);sys.exit(1)
print('PASS rows',len(rows),'unique IDs',len(set(ids)),'labels',len(set(r['label'] for r in rows)),'splits',sorted(set(r['split'] for r in rows)))
