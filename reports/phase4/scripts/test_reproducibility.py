from pathlib import Path
import csv,hashlib,numpy as np,sys
root=Path(__file__).resolve().parents[3];audit=root/'data/features/mediapipe_258_audit_v1'
rows=list(csv.DictReader((root/'reports/phase4/feature_extraction_sample.csv').open(encoding='utf-8-sig',newline='')))
errors=[]
for r in rows:
 arr=np.load(r['feature_path']);meta=__import__('json').loads((audit/(r['clip_id']+'.json')).read_text(encoding='utf-8'))
 h=hashlib.sha256(Path(r['video_path']).read_bytes()).hexdigest()
 if h!=meta['source_sha256']:errors.append(r['clip_id']+' source hash mismatch')
 if not meta['repeat_exact']:errors.append(r['clip_id']+' extraction repeats differ')
 if list(arr.shape)!=meta['shape'] or str(arr.dtype)!=meta['dtype']:errors.append(r['clip_id']+' metadata mismatch')
if errors:print('FAIL',errors);sys.exit(1)
print('PASS',len(rows),'cached outputs match source hashes, shapes, dtype, and repeat-extraction metadata')
