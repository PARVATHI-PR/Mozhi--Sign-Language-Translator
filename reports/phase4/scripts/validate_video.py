from pathlib import Path
import csv,sys
root=Path(__file__).resolve().parents[3];rows=list(csv.DictReader((root/'reports/phase4/video_validation.csv').open(encoding='utf-8-sig',newline='')))
bad=[r for r in rows if r['decode_status']!='PASS' or int(r['frame_count'])<=0 or int(r['empty_frame_count'])>0]
print(('FAIL' if bad else 'PASS'),len(rows),'videos; failures',len(bad))
if bad:print(bad[:10]);sys.exit(1)
