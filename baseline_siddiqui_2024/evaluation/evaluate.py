"""Held-out evaluation for shared phrase-classification partitions."""
import argparse,json,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from torch.utils.data import DataLoader
from training.train import Samples
from models.lstm import SiddiquiLSTM,ProposedSentenceGRU

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--model',choices=['siddiqui','proposed'],required=True); p.add_argument('--output',required=True); a=p.parse_args()
 root=Path(a.data); rows=[json.loads(s) for s in (root/'test.jsonl').read_text().splitlines() if s.strip()]; ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); labels=ck['labels']
 model=SiddiquiLSTM(len(labels),hidden_sizes=tuple(ck['config']['hidden_sizes'])) if a.model=='siddiqui' else ProposedSentenceGRU(len(labels)); model.load_state_dict(ck['state_dict']); model.eval()
 key='hand_features' if a.model=='siddiqui' else 'proposed_features'; loader=DataLoader(Samples(root,rows,key),batch_size=1); truth=[]; pred=[]; times=[]
 with torch.no_grad():
  for x,y in loader:
   t=time.perf_counter(); z=model(x); times.append((time.perf_counter()-t)*1000); truth.append(int(y)); pred.append(int(z.argmax(1)))
 supported=sorted(set(truth)); pr,re,f1,_=precision_recall_fscore_support(truth,pred,labels=supported,average='macro',zero_division=0); cm=confusion_matrix(truth,pred,labels=list(range(len(labels))))
 hist=json.loads(Path(a.checkpoint).with_suffix('.history.json').read_text()); result={'model':a.model,'samples':len(rows),'classes_in_label_map':len(labels),'classes_with_test_support':len(supported),'classes_without_test_support':[labels[i] for i in range(len(labels)) if i not in supported],'accuracy':accuracy_score(truth,pred),'precision_macro_test_supported_classes':pr,'recall_macro_test_supported_classes':re,'f1_macro_test_supported_classes':f1,'training_seconds':hist['training_seconds'],'inference_ms_per_sample_mean':float(np.mean(times)),'wer':None,'wer_reason':'Phrase-class output is not a token sequence.'}
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); np.savetxt(out.with_name(out.stem+'_confusion.csv'),cm,delimiter=',',fmt='%d')
 with out.with_name(out.stem+'_predictions.csv').open('w',encoding='utf-8') as f:
  f.write('id,label_true,label_pred\n')
  for r,t,q in zip(rows,truth,pred): f.write(f"{r['id']},{labels[t]},{labels[q]}\n")
if __name__=='__main__': main()
