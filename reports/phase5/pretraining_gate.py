from pathlib import Path
import csv,json,sys
root=Path(__file__).resolve().parents[2]
p3=root/'reports/phase3';p4=root/'reports/phase4'
checks=[]
lock=(p3/'LOCKED_TEST_SET.md').read_text(encoding='utf-8')
checks.append(('phase3_locked','NOT LOCKED' not in lock and 'BLOCKED' not in lock,'Phase 3 lock status'))
splits=[]
for s in ('train','dev','test'):
 f=p3/f'{s}_manifest.csv'
 rows=list(csv.DictReader(f.open(encoding='utf-8-sig',newline=''))) if f.exists() else []
 splits.append((s,len(rows)))
checks.append(('nonempty_train_dev_test',all(n>0 for _,n in splits),str(splits)))
feat=(p4/'feature_layout_spec.md').read_text(encoding='utf-8')
checks.append(('left_right_order_resolved','not guaranteed left/right' not in feat and 'detector return order' not in feat,'feature semantics'))
temporal=(p4/'train_live_consistency_test.md').read_text(encoding='utf-8')
checks.append(('offline_live_parity','PARTIAL' not in temporal and 'differs' not in temporal,'temporal parity'))
split_report=(p4/'manifest_validation.md').read_text(encoding='utf-8')
checks.append(('split_integrity','BLOCKED' not in split_report,'split integrity'))
print('PRETRAINING GATE')
for name,ok,detail in checks:print(('PASS' if ok else 'BLOCKED')+' '+name+': '+detail)
ready=all(x[1] for x in checks)
print('DECISION', 'GO' if ready else 'STOP — DO NOT TRAIN')
sys.exit(0 if ready else 2)
