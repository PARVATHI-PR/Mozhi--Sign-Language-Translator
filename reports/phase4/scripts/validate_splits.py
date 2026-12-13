from pathlib import Path
import csv,sys
root=Path(__file__).resolve().parents[3];p=root/'reports/phase3'
lock=(p/'LOCKED_TEST_SET.md').read_text(encoding='utf-8')
files=[p/(s+'_manifest.csv') for s in ['train','dev','test']]
rows=[list(csv.DictReader(f.open(encoding='utf-8-sig',newline=''))) for f in files]
if 'NOT LOCKED' in lock or not sum(map(len,rows)):
 print('FAIL Phase 3 split is not locked or partitions are empty; Phase 4 split validation BLOCKED')
 sys.exit(1)
signers=[{r['signer_id'] for r in part} for part in rows]
overlap=(signers[0]&signers[1])|(signers[0]&signers[2])|(signers[1]&signers[2])
print('FAIL signer overlap',sorted(overlap) if overlap else 'none')
sys.exit(bool(overlap))
