"""Generate CSV/Markdown comparison and research plots from two test metric files."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser(); p.add_argument('--baseline',required=True); p.add_argument('--proposed',required=True); p.add_argument('--output',default='results'); a=p.parse_args()
 b=json.loads(Path(a.baseline).read_text()); q=json.loads(Path(a.proposed).read_text()); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); plots=Path(__file__).resolve().parents[1]/'plots'; plots.mkdir(parents=True,exist_ok=True)
 bp=Path(a.baseline).with_name(Path(a.baseline).stem+'_predictions.csv').read_text(encoding='utf-8').splitlines()[1:]
 qp=Path(a.proposed).with_name(Path(a.proposed).stem+'_predictions.csv').read_text(encoding='utf-8').splitlines()[1:]
 if {line.split(',',1)[0] for line in bp}!={line.split(',',1)[0] for line in qp}:
  raise ValueError('Comparison refused: test sample IDs differ between models.')
 keys=['accuracy','precision','recall','f1','training_seconds','inference_ms_per_sample_mean']
 metric_keys={
  'accuracy':('accuracy',),
  'precision':('precision_macro_test_supported_classes','precision_macro'),
  'recall':('recall_macro_test_supported_classes','recall_macro'),
  'f1':('f1_macro_test_supported_classes','f1_macro'),
  'training_seconds':('training_seconds',),
  'inference_ms_per_sample_mean':('inference_ms_per_sample_mean',),
 }
 def value(obj,key):
  for candidate in metric_keys[key]:
   if candidate in obj:return obj[candidate]
  raise KeyError(f"Metric {key!r} missing. Available keys: {sorted(obj)}")
 with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f); w.writerow(['Parameter','Siddiqui reproduced baseline','Our proposed model']);
  for k in keys:w.writerow([k,value(b,k),value(q,k)])
 names={'accuracy':'Accuracy','precision':'Precision (macro, test-supported classes)','recall':'Recall (macro, test-supported classes)','f1':'F1-score (macro, test-supported classes)','training_seconds':'Training time (s)','inference_ms_per_sample_mean':'Inference time (ms/sample)'}
 md=['| Parameter | Siddiqui et al. (2024) Reproduced Baseline | Our Proposed Model |','|---|---:|---:|']
 for k in keys:md.append(f"| {names[k]} | {value(b,k)} | {value(q,k)} |")
 md.extend([f"| Test samples | {b.get('samples')} | {q.get('samples')} |",'| WER | N/A (phrase class) | N/A (phrase class) |']); (out/'comparison.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
 for title,ks,file in [('Accuracy',['accuracy'],'accuracy_comparison.png'),('Precision, recall, F1',['precision','recall','f1'],'prf_comparison.png'),('Inference time',['inference_ms_per_sample_mean'],'inference_time.png')]:
  fig,ax=plt.subplots(figsize=(7,4)); width=.75/len(ks)
  for j,k in enumerate(ks):ax.bar([j*width,.75+j*width],[value(b,k),value(q,k)],width,label=names[k])
  ax.set_xticks([.25,.25+.75],['Siddiqui LSTM','Proposed GRU']); ax.set_title(title); ax.set_ylabel(title); ax.legend(); fig.tight_layout(); fig.savefig(plots/file,dpi=180); plt.close(fig)
 for kind,path in [('siddiqui',Path(a.baseline)),('proposed',Path(a.proposed))]:
  cm=np.loadtxt(path.with_name(path.stem+'_confusion.csv'),delimiter=','); fig,ax=plt.subplots(figsize=(8,7)); ax.imshow(cm,cmap='Blues',interpolation='nearest'); ax.set(title=f'{kind} confusion matrix',xlabel='Predicted class',ylabel='True class'); fig.tight_layout(); fig.savefig(plots/f'{kind}_confusion.png',dpi=180); plt.close(fig)
if __name__=='__main__':main()
