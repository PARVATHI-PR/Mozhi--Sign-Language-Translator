"""Evaluate a saved model on development only; the historical test is intentionally disabled."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np,torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models import CNNBiGRUCTC,SiddiquiLSTMCTC
from metrics import greedy_decode,prefix_beam_decode,score_sequences,aligned_gloss_confusion
from train import GlossDataset,collate

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',default='data');p.add_argument('--output',required=True);p.add_argument('--split',choices=['train','dev'],default='dev');a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=ck['config'];vocab=ck['vocab'];arch=cfg['architecture']
 model=CNNBiGRUCTC(len(vocab),input_dim=cfg['input_dim'],channels=cfg.get('conv_channels',256),conv_depth=cfg.get('conv_depth',2),kernel=cfg.get('kernel_size',5),hidden=cfg.get('hidden_size',256),layers=cfg.get('recurrent_layers',2),dropout=cfg.get('dropout',.25)) if arch=='cnn_bigru_ctc' else SiddiquiLSTMCTC(len(vocab),input_dim=cfg['input_dim'],units=tuple(cfg['lstm_units']))
 model.load_state_dict(ck['state_dict']);model.eval();dataset=GlossDataset(a.data,a.split,cfg['feature_column']);loader=DataLoader(dataset,batch_size=1,shuffle=False,collate_fn=collate);id2={v:k for k,v in vocab.items()}
 refs=[];greedy=[];beam=[];elapsed=[];devloss=[];lossfn=torch.nn.CTCLoss(blank=0,zero_infinity=False,reduction='mean')
 with torch.no_grad():
  for x,lens,targets,tl,texts in loader:
   t=time.perf_counter();logits=model(x);elapsed.append((time.perf_counter()-t)*1000)
   lp=logits.log_softmax(-1);devloss.append(float(lossfn(lp.transpose(0,1),targets,lens,tl)))
   refs.append(texts[0]);greedy.append([id2[i] for i in greedy_decode(logits[0],int(lens[0]))]);beam.append([id2[i] for i in prefix_beam_decode(lp[0],int(lens[0]),beam_width=10)])
 loss_key='development_ctc_loss' if a.split=='dev' else 'training_ctc_loss'
 result={'experiment_id':cfg['experiment_id'],'split':a.split,'samples':len(refs),'classes':len(vocab)-1,'parameters':sum(p.numel() for p in model.parameters()),loss_key:float(np.mean(devloss)),
  'greedy':score_sequences(refs,greedy),'prefix_beam_width_10':score_sequences(refs,beam),'inference_ms_per_sample_mean':float(np.mean(elapsed)),'inference_ms_per_sample_median':float(np.median(elapsed)),
  'signer_independent':False,'reference_status':'unvalidated candidate glosses; exploratory only'}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2),encoding='utf-8')
 classes,cm=aligned_gloss_confusion(refs,greedy,vocab);np.savetxt(out.with_name(out.stem+'_gloss_confusion.csv'),np.asarray(cm,dtype=int),delimiter=',',fmt='%d')
 with out.with_name(out.stem+'_gloss_confusion_labels.txt').open('w',encoding='utf-8') as f:f.write('\n'.join(classes)+'\n')
 matrix=np.asarray(cm);fig,ax=plt.subplots(figsize=(8,7));ax.imshow(matrix,interpolation='nearest',cmap='Blues',aspect='auto');ax.set(title=f'{a.split.title()} gloss confusion (edit-aligned)',xlabel='Predicted token; final column = deletion',ylabel='Reference token; final row = insertion');ax.set_xticks([]);ax.set_yticks([]);fig.tight_layout();fig.savefig(out.with_name(out.stem+'_gloss_confusion.png'),dpi=160);plt.close(fig)
 with out.with_name(out.stem+'_classification_report.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['gloss','precision','recall','f1','support'])
  for i,token in enumerate(classes):
   tp=matrix[i,i];support=matrix[i,:].sum();predicted=matrix[:,i].sum();prec=tp/max(predicted,1);rec=tp/max(support,1);f1=2*prec*rec/max(prec+rec,1e-12);w.writerow([token,prec,rec,f1,support])
 with out.with_name(out.stem+'_predictions.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['sample_id','reference_glosses','greedy_hypothesis','beam10_hypothesis'])
  for i,(r,g,b) in enumerate(zip(refs,greedy,beam)):w.writerow([i,' '.join(r),' '.join(g),' '.join(b)])
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
