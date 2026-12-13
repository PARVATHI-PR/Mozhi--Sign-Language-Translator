from pathlib import Path
import csv,numpy as np,sys
root=Path(__file__).resolve().parents[3];rows=list(csv.DictReader((root/'reports/phase4/feature_extraction_sample.csv').open(encoding='utf-8-sig',newline='')))
errors=[]
for r in rows:
 x=np.load(r['feature_path'])
 if x.shape!=(48,258):errors.append(r['clip_id']+' wrong shape '+str(x.shape))
 if x.dtype!=np.float32:errors.append(r['clip_id']+' wrong dtype')
 if not np.isfinite(x).all():errors.append(r['clip_id']+' nonfinite')
 if r['repeat_exact'].lower()!='true':errors.append(r['clip_id']+' repeat mismatch')
if errors:print('FAIL',errors);sys.exit(1)
print('PASS',len(rows),'arrays; shape=(48,258), dtype=float32, finite, repeated exactly')
