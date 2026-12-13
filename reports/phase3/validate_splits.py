"""Integrity/leakage validator for Phase 3; exits nonzero on blocking split defects."""
from pathlib import Path
import csv, hashlib, sys
import cv2
OUT=Path(__file__).parent
DATA=list(csv.DictReader((Path('reports/phase2/data_manifest.csv')).open(encoding='utf-8-sig',newline='')))
SPLITS={name:list(csv.DictReader((OUT/f'{name}_manifest.csv').open(encoding='utf-8-sig',newline=''))) for name in ['train','dev','test']}
issues=[]; results=[]
def record(test,ok,details):
 results.append((test,ok,details)); print(('PASS' if ok else 'FAIL')+' '+test+': '+details)
ids=[r['clip_id'] for rows in SPLITS.values() for r in rows]
record('split_manifests_populated',bool(ids),'rows='+str(len(ids)))
record('duplicate_clip_ids',len(ids)==len(set(ids)),'duplicate_count='+str(len(ids)-len(set(ids))))
path_missing=[r['clip_id'] for r in DATA if not Path(r['video_path']).is_file()]
record('phase2_manifest_files_exist',not path_missing,'missing_count='+str(len(path_missing)))
unknown=[r['clip_id'] for r in DATA if r['signer_id'] in ('','UNKNOWN')]
record('signer_metadata_known',not unknown,'unknown_signer_rows='+str(len(unknown)))
for field in ['session_id','source_video_id']:
 values=[r.get(field,'') for r in DATA]
 record(field+'_known',bool(values) and all(v and v!='UNKNOWN' for v in values),'known_rows='+str(sum(bool(v and v!='UNKNOWN') for v in values))+'/'+str(len(values)))
all_paths=[Path(r['video_path']) for r in DATA if Path(r['video_path']).is_file()]
hashmap={}; sizegroups={}
for i,p in enumerate(all_paths,1):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 hashmap.setdefault(h.hexdigest(),[]).append(str(p));sizegroups.setdefault(p.stat().st_size,[]).append(str(p))
dupes=[g for g in hashmap.values() if len(g)>1]
with (OUT/'duplicate_audit.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['duplicate_type','group_id','clip_paths','review_status'])
 for i,g in enumerate(dupes,1):w.writerow(['exact_sha256',f'EXACT-{i:03d}',' | '.join(g),'CONFIRMED_IDENTICAL_BYTES'])
 for size,g in sizegroups.items():
  if len(g)>1 and not any(set(g)<=set(d) for d in dupes):w.writerow(['same_file_size_candidate',str(size),' | '.join(g),'NOT_A_DUPLICATE_PROOF; manual review needed'])
record('exact_duplicate_scan',True,'hashed_files='+str(len(all_paths))+'; exact_duplicate_groups='+str(len(dupes)))
# Near-duplicate screening: compare perceptual frame signatures at first/middle/last frames.
def dhash(frame):
 gray=cv2.cvtColor(cv2.resize(frame,(9,8)),cv2.COLOR_BGR2GRAY); bits=(gray[:,1:]>gray[:,:-1]).flatten(); v=0
 for b in bits:v=(v<<1)|int(b)
 return v
signatures={}
for p in all_paths:
 cap=cv2.VideoCapture(str(p)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); sig=[]
 for pos in sorted(set([0,max(0,n//2),max(0,n-1)])):
  cap.set(cv2.CAP_PROP_POS_FRAMES,pos);ok,frame=cap.read()
  if ok:sig.append(dhash(frame))
 cap.release();signatures[str(p)]=sig
near=[]; items=list(signatures.items())
for i,(pa,sa) in enumerate(items):
 for pb,sb in items[i+1:]:
  if len(sa)==len(sb)==3 and max((a^b).bit_count() for a,b in zip(sa,sb))<=2:near.append((pa,pb))
with (OUT/'duplicate_audit.csv').open('a',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 for i,(a,b) in enumerate(near,1):w.writerow(['near_duplicate_dhash',f'NEAR-{i:03d}',a+' | '+b,'CANDIDATE; visual adjudication required'])
record('near_duplicate_screen',True,'screened='+str(len(items))+'; candidate_pairs='+str(len(near))+'; dhash threshold <=2 bits/frame')
record('class_coverage',False,'all selected classes have zero train/dev/test examples because no signer split can be established')
record('split_leakage',False,'no splits assigned; cannot establish signer/session/source/derivative disjointness')
record('reference_provenance',False,'no test examples; fluent signer reference validation unavailable')
record('test_lock',False,'split is not eligible to lock')
overall=all(ok for _,ok,_ in results)
with (OUT/'validation_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['check','result','details']);w.writerows((n,'PASS' if ok else 'FAIL',d) for n,ok,d in results);w.writerow(['OVERALL','PASS' if overall else 'FAIL','split validation requires known signer/session/source IDs and nonempty partitions'])
print('OVERALL '+('PASS' if overall else 'FAIL'))
sys.exit(0 if overall else 1)
