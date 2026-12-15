"""Consolidate train histories and dev evaluations into CSV and research plots."""
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
 records=[]
 for metric_path in sorted((ROOT/'results').glob('*_dev.json')):
  metrics=json.loads(metric_path.read_text(encoding='utf-8'));eid=metrics['experiment_id'];expdir=ROOT/'results'/eid
  history=json.loads((expdir/'history.json').read_text(encoding='utf-8'));config=json.loads((expdir/'config.json').read_text(encoding='utf-8'));best=history['history'][history['best_epoch']-1]
  clean=eid.endswith('_dedup') or eid.startswith('ablation_norm')
  train_metric_path=ROOT/'results'/f'{eid}_train.json'
  train_metric=json.loads(train_metric_path.read_text(encoding='utf-8')) if train_metric_path.exists() else None
  train_acc=train_metric['greedy']['gloss_accuracy_1_minus_wer'] if train_metric else None
  dev_acc=metrics['greedy']['gloss_accuracy_1_minus_wer']
  records.append({'experiment_id':eid,'architecture':config['architecture'],'feature_configuration':config['feature_set'],
   'hyperparameters':json.dumps({k:v for k,v in config.items() if k not in ('experiment_id','architecture','feature_set','feature_column','input_dim')},sort_keys=True),
   'dataset_split':'deduplicated train/dev; clip split; signer unknown; test not evaluated' if clean else 'initial train/dev; exact-video duplicates not removed; signer unknown; pilot only',
   'training_loss':train_metric.get('training_ctc_loss') if train_metric else best['train_ctc_loss'],'validation_loss':metrics['development_ctc_loss'],'WER_greedy_dev':metrics['greedy']['wer'],'CER_greedy_dev':metrics['greedy']['cer'],
   'WER_beam10_dev':metrics['prefix_beam_width_10']['wer'],'CER_beam10_dev':metrics['prefix_beam_width_10']['cer'],
   'sequence_accuracy_dev':metrics['greedy']['sequence_accuracy'],'gloss_accuracy_1_minus_WER_train':train_acc,'gloss_accuracy_1_minus_WER_dev':dev_acc,
   'train_dev_gloss_accuracy_gap_pp':(train_acc-dev_acc)*100 if train_acc is not None else None,
   'edit_aligned_precision_dev':metrics['greedy'].get('precision_micro_edit_aligned'),'edit_aligned_recall_dev':metrics['greedy'].get('recall_micro_edit_aligned'),'edit_aligned_f1_dev':metrics['greedy'].get('f1_micro_edit_aligned'),
   'training_time_seconds':history['training_seconds'],'inference_time_ms_per_sample':metrics['inference_ms_per_sample_mean'],'parameters':metrics['parameters'],
   'best_epoch':history['best_epoch'],'observations':'Candidate gloss references are unvalidated. No test metrics; no signer-independent claim.' if clean else 'Preliminary run before exact-video de-duplication; exclude from model selection.'})
 if not records:raise RuntimeError('No *_dev.json evaluations found.')
 fields=list(records[0]);
 with (ROOT/'experiment_results.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
 clean=[r for r in records if r['dataset_split'].startswith('deduplicated')]
 clean.sort(key=lambda r:r['validation_loss'])
 (ROOT/'results'/'experiment_summary.json').write_text(json.dumps({'selection_metric':'development CTC loss','ranked_experiments':clean},indent=2),encoding='utf-8')
 # Development metric plot: rates only, explicitly not test performance.
 labels=[r['experiment_id'].replace('_dedup','') for r in clean];x=list(range(len(clean)));w=.26
 fig,ax=plt.subplots(figsize=(12,5));ax.bar([i-w for i in x],[r['WER_greedy_dev'] for r in clean],w,label='Greedy WER');ax.bar(x,[r['CER_greedy_dev'] for r in clean],w,label='Greedy CER');ax.bar([i+w for i in x],[r['sequence_accuracy_dev'] for r in clean],w,label='Exact sequence accuracy');ax.set_ylim(0,1.05);ax.set_ylabel('Development error / exact-match rate');ax.set_xticks(x,labels,rotation=35,ha='right');ax.set_title('Development-only CTC results (candidate references)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'plots'/'development_comparison.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4));ax.bar(labels,[r['inference_time_ms_per_sample'] for r in clean],color='#4776a8');ax.set_ylabel('Mean inference time (ms/sample)');ax.set_title('Development inference timing (CPU; model forward only)');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(ROOT/'plots'/'inference_comparison.png',dpi=180);plt.close(fig)
 # Clear architecture schematic for validation-selected candidate.
 svg='''<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="260" viewBox="0 0 1160 260"><style>text{font-family:Arial,sans-serif;fill:#18324a}.box{fill:#eef5fb;stroke:#3b6f96;stroke-width:2}.arrow{stroke:#456;stroke-width:2;marker-end:url(#m)}</style><defs><marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#456"/></marker></defs><text x="20" y="28" font-size="22" font-weight="bold">Validation-selected compact CNN–BiGRU–CTC candidate (not signer-validated)</text><g font-size="16" text-anchor="middle"><rect class="box" x="20" y="85" width="155" height="85" rx="10"/><text x="97" y="118">Input sequence</text><text x="97" y="143">48 × 258</text><rect class="box" x="215" y="85" width="170" height="85" rx="10"/><text x="300" y="118">Conv1D + BN + ReLU</text><text x="300" y="143">256 channels, k=5</text><rect class="box" x="425" y="85" width="170" height="85" rx="10"/><text x="510" y="118">Conv1D + BN + ReLU</text><text x="510" y="143">256 channels, k=5</text><rect class="box" x="635" y="85" width="165" height="85" rx="10"/><text x="717" y="118">One-layer BiGRU</text><text x="717" y="143">hidden 256 / direction</text><rect class="box" x="840" y="85" width="135" height="85" rx="10"/><text x="907" y="118">Linear</text><text x="907" y="143">167 gloss logits</text><rect class="box" x="1010" y="85" width="130" height="85" rx="10"/><text x="1075" y="118">CTC decode</text><text x="1075" y="143">greedy / beam 10</text></g><path class="arrow" d="M175 127 H210"/><path class="arrow" d="M385 127 H420"/><path class="arrow" d="M595 127 H630"/><path class="arrow" d="M800 127 H835"/><path class="arrow" d="M975 127 H1005"/><text x="20" y="218" font-size="15">Selected by lowest dev CTC loss among tested settings; dev WER ties the 2-layer baseline. No test set was touched in this experiment.</text></svg>'''
 (ROOT/'plots'/'optimized_architecture.svg').write_text(svg,encoding='utf-8')
 print(f'Wrote {len(records)} experiment rows; validation-best={clean[0]["experiment_id"] if clean else "none"}')

if __name__=='__main__':main()
