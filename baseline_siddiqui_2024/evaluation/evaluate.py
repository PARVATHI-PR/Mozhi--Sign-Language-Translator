"""Held-out evaluation for shared phrase-classification partitions."""
import argparse,json,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from training.train import Samples
from models.lstm import SiddiquiLSTM,ProposedSentenceGRU
from models.proposed_v2 import load_ensemble
from preprocessing.landmark_norm import transform

MODELS=['siddiqui','proposed','proposed_v2']

def build(kind,ck):
 labels=ck['labels']
 if kind=='siddiqui':
  m=SiddiquiLSTM(len(labels),hidden_sizes=tuple(ck['config']['hidden_sizes'])); m.load_state_dict(ck['state_dict']); return m.eval(),'hand_features',None
 if kind=='proposed':
  m=ProposedSentenceGRU(len(labels)); m.load_state_dict(ck['state_dict']); return m.eval(),'proposed_features',None
 return load_ensemble(ck),'proposed_features',transform

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--model',choices=MODELS,required=True); p.add_argument('--output',required=True); a=p.parse_args()
 root=Path(a.data); rows=[json.loads(s) for s in (root/'test.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]; ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); labels=ck['labels']
 model,key,feat=build(a.model,ck); truth=[]; pred=[]; top5=[]; times=[]
 with torch.no_grad():
  for r in rows:
   x=np.load(root/r[key]).astype('float32'); t=time.perf_counter()
   if feat is not None: x=feat(x)
   z=model(torch.from_numpy(x)[None]); times.append((time.perf_counter()-t)*1000)
   truth.append(int(r['class_id'])); pred.append(int(z.argmax(1))); top5.append(int(r['class_id']) in z[0].topk(5).indices.tolist())
 supported=sorted(set(truth)); pr,re,f1,_=precision_recall_fscore_support(truth,pred,labels=supported,average='macro',zero_division=0); cm=confusion_matrix(truth,pred,labels=list(range(len(labels))))
 hist=json.loads(Path(a.checkpoint).with_suffix('.history.json').read_text()); result={'model':a.model,'checkpoint':str(a.checkpoint),'samples':len(rows),'classes_in_label_map':len(labels),'classes_with_test_support':len(supported),'classes_without_test_support':[labels[i] for i in range(len(labels)) if i not in supported],'accuracy':accuracy_score(truth,pred),'top5_accuracy':float(np.mean(top5)),'precision_macro_test_supported_classes':pr,'recall_macro_test_supported_classes':re,'f1_macro_test_supported_classes':f1,'training_seconds':hist['training_seconds'],'inference_ms_per_sample_mean':float(np.mean(times)),'wer':None,'wer_reason':'Phrase-class output is not a token sequence.'}
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); np.savetxt(out.with_name(out.stem+'_confusion.csv'),cm,delimiter=',',fmt='%d')
 with out.with_name(out.stem+'_predictions.csv').open('w',encoding='utf-8') as f:
  f.write('id,label_true,label_pred\n')
  for r,t,q in zip(rows,truth,pred): f.write(f"{r['id']},\"{labels[t]}\",\"{labels[q]}\"\n")
 print(json.dumps({k:result[k] for k in ('model','samples','accuracy','top5_accuracy','f1_macro_test_supported_classes')}))
if __name__=='__main__': main()
