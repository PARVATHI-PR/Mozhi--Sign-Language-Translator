from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import csv, json, hashlib, statistics
import cv2

OUT=Path(__file__).parent
DATA=Path(r"C:\Users\PARVATHI PR\.cache\kagglehub\datasets\drblack00\isl-csltr-indian-sign-language-dataset\versions\1")
BASE=DATA/'ISL_CSLRT_Corpus'/'ISL_CSLRT_Corpus'
VIDROOT=BASE/'Videos_Sentence_Level'
CSV=BASE/'corpus_csv_files'/'ISL Corpus sign glosses.csv'
DETAILS=BASE/'corpus_csv_files'/'ISL_CSLRT_Corpus details.xlsx'
NS={'a':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def sheet_rows(path):
 with ZipFile(path) as z:
  ss=[]
  if 'xl/sharedStrings.xml' in z.namelist():
   for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('a:si',NS): ss.append(''.join(t.text or '' for t in si.findall('.//a:t',NS)))
  wb=ET.fromstring(z.read('xl/workbook.xml')); rel=ET.fromstring(z.read('xl/_rels/workbook.xml.rels')); targets={x.attrib['Id']:x.attrib['Target'] for x in rel}
  for sh in wb.findall('a:sheets/a:sheet',NS):
   target=targets[sh.attrib['{'+NS['r']+'}id']]; target=target if target.startswith('xl/') else 'xl/'+target
   root=ET.fromstring(z.read(target)); rows=[]
   for row in root.findall('.//a:sheetData/a:row',NS):
    vals=[]
    for c in row.findall('a:c',NS):
     v=c.find('a:v',NS); val=v.text if v is not None else ''
     if c.attrib.get('t')=='s' and val: val=ss[int(val)]
     vals.append(val)
    rows.append(vals)
   yield sh.attrib['name'],rows
with CSV.open(encoding='utf-8-sig',newline='') as f: gloss_rows=list(csv.DictReader(f))
gloss={r['Sentence'].strip().casefold():r['SIGN GLOSSES'].strip() for r in gloss_rows}
_,sheet=next(sheet_rows(DETAILS)); header=sheet[0]
detail=[]
for r in sheet[1:]:
 if len(r)>=2 and r[0].strip() and r[1].strip(): detail.append((r[0].strip(),r[1].strip()))
indexed={}
missing_refs=[]
for label,rel in detail:
 path=DATA/Path(rel)
 if not path.exists(): path=DATA/'ISL_CSLRT_Corpus'/Path(rel)
 if path.exists(): indexed[str(path.resolve())]=(label,rel)
 else: missing_refs.append((label,rel))
dirs=sorted(p for p in VIDROOT.iterdir() if p.is_dir())
allvideos=sorted(p for d in dirs for p in d.rglob('*') if p.suffix.lower() in {'.mp4','.mov','.avi'})
folder_labels={p.name for p in dirs}; labels_path=Path('artifacts/labels.json'); model_labels=json.loads(labels_path.read_text(encoding='utf-8'))
all_counts={d.name:sum(1 for p in d.rglob('*') if p.suffix.lower() in {'.mp4','.mov','.avi'}) for d in dirs}
class_rows=[]
for name in model_labels:
 class_rows.append({'class_name':name,'label_id':model_labels.index(name),'all_folder_video_count':all_counts.get(name,0),
   'indexed_video_count':sum(1 for v,(lab,_) in indexed.items() if lab.casefold()==name.casefold()),
   'gloss_sequence':gloss.get(name.casefold(),'UNKNOWN'),'gloss_available':name.casefold() in gloss})
with (OUT/'class_annotation_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=class_rows[0].keys());w.writeheader();w.writerows(class_rows)
manifest=[]; unread=[]; durations=[]; fps_values=[]; resolutions=set()
for i,(pathstr,(label,rel)) in enumerate(sorted(indexed.items()),1):
 if label.casefold() not in gloss: continue
 path=Path(pathstr); cap=cv2.VideoCapture(str(path)); opened=cap.isOpened()
 fps=cap.get(cv2.CAP_PROP_FPS) if opened else 0; n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
 width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0; height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0; cap.release()
 if not opened or fps<=0 or n<=0: unread.append(str(path))
 else: durations.append(n/fps); fps_values.append(fps); resolutions.add(f'{width}x{height}')
 label_id=model_labels.index(label) if label in model_labels else ''
 manifest.append({'clip_id':'CSLTR-'+hashlib.sha1(rel.encode('utf-8')).hexdigest()[:12], 'dataset':'ISL-CSLTR','dataset_version':'Mendeley V1 / local KaggleHub cache version 1',
  'video_path':str(path),'label':label,'label_id':label_id,'annotation_type':'sentence label; unaligned gloss sequence in separate CSV',
  'signer_id':'UNKNOWN','duration_seconds':round(n/fps,4) if opened and fps else '', 'fps':fps,'resolution':f'{width}x{height}' if width and height else '',
  'split':'UNASSIGNED_PHASE3','annotation_source':f'{DETAILS.name} + {CSV.name}','validation_status':'PENDING fluent ISL signer',
  'permission_status':'CC BY 4.0 per Mendeley record; retain attribution; confirm any additional terms'})
with (OUT/'data_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=manifest[0].keys());w.writeheader();w.writerows(manifest)
from collections import Counter
size_counts=Counter(p.stat().st_size for p in allvideos)
print(json.dumps({'folders':len(dirs),'folder_labels':len(folder_labels),'unique_gloss_sentences':len(gloss),'videos_total':len(allvideos),
 'details_rows_nonempty':len(detail),'details_unique_indexed_paths':len(indexed),'missing_workbook_references':missing_refs,
 'eligible_manifest_rows':len(manifest),'unindexed_videos':len(allvideos)-len(set(Path(x) for x in indexed)),
 'classes_with_gloss':sum(1 for r in class_rows if r['gloss_available']),'unreadable_indexed':unread,
 'duration_min_sec':min(durations) if durations else None,'duration_max_sec':max(durations) if durations else None,
 'duration_mean_sec':statistics.mean(durations) if durations else None,'fps_values':sorted(set(fps_values)),'resolutions':sorted(resolutions),
 'duplicate_size_groups_gt1':sum(1 for n in size_counts.values() if n>1),'class_file_discrepancies':[r for r in class_rows if r['all_folder_video_count']!=r['indexed_video_count']]},indent=2))
