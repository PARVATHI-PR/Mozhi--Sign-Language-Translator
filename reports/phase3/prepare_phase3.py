from pathlib import Path
import csv
OUT=Path(__file__).parent
source=Path('reports/phase2/class_annotation_inventory.csv')
rows=list(csv.DictReader(source.open(encoding='utf-8-sig',newline='')))
with (OUT/'selected_vocabulary.csv').open('w',newline='',encoding='utf-8-sig') as f:
 fields=['class_id','original_label','clip_count','signer_count','examples_per_signer','inclusion_status','inclusion_exclusion_reason']
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in rows:
  w.writerow({'class_id':r['label_id'],'original_label':r['class_name'],'clip_count':r['indexed_video_count'],'signer_count':'UNKNOWN','examples_per_signer':'UNKNOWN','inclusion_status':'NOT_SELECTED','inclusion_exclusion_reason':'Signer distribution unavailable; cannot verify coverage or assign a signer-disjoint split.'})
manifest_fields=['clip_id','dataset','dataset_version','video_path','label','label_id','signer_id','session_id','source_video_id','derivative_of','annotation_source','split']
for name in ['train_manifest.csv','dev_manifest.csv','test_manifest.csv']:
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f: csv.DictWriter(f,fieldnames=manifest_fields).writeheader()
with (OUT/'split_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['split','signer_count','clip_count','class_count','status']);
 for s in ['train','dev','test']:w.writerow([s,'UNKNOWN',0,0,'BLOCKED: no reliable signer/session/source metadata'])
case_fields=['test_clip_id','original_annotation','expected_gloss','expected_english','validator_id','validation_date','validation_status','disagreement_notes']
for name in ['gold_reference_provenance.csv','test_case_sheet.csv']:
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:csv.DictWriter(f,fieldnames=case_fields).writeheader()
