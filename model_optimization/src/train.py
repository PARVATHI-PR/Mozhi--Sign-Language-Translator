"""Train an isolated CTC experiment using train/dev only; never reads test data."""
import argparse,json,random,time,sys
from pathlib import Path
import numpy as np,torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import Dataset,DataLoader
from models import CNNBiGRUCTC,SiddiquiLSTMCTC,parameter_count
from metrics import greedy_decode,score_sequences

ROOT=Path(__file__).resolve().parents[1]
class GlossDataset(Dataset):
 def __init__(self,root,split,feature):
  self.root=Path(root);self.feature=feature;self.rows=[json.loads(s) for s in (self.root/f'{split}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()];self.vocab=json.loads((self.root/'vocab.json').read_text(encoding='utf-8'))
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];x=np.load(self.root/r[self.feature]).astype(np.float32);y=[self.vocab[t] for t in r['glosses']]
  return torch.from_numpy(x),torch.tensor(y,dtype=torch.long),r['glosses']

def collate(batch):
 xs,ys,refs=zip(*batch);lens=torch.tensor([len(x) for x in xs],dtype=torch.long);tl=torch.tensor([len(y) for y in ys],dtype=torch.long)
 return torch.stack(xs),lens,torch.cat(ys),tl,list(refs)

def epoch(model,loader,opt,device,blank=0,clip=5.):
 training=opt is not None;model.train(training);lossfn=nn.CTCLoss(blank=blank,zero_infinity=False,reduction='mean');losses=[];refs=[];hyps=[]
 context=torch.enable_grad() if training else torch.no_grad()
 with context:
  for x,lengths,targets,target_lengths,texts in loader:
   x=x.to(device);targets=targets.to(device);logits=model(x);lp=logits.log_softmax(-1).transpose(0,1)
   il=lengths.cpu();tl=target_lengths.cpu()
   loss=lossfn(lp,targets,il,tl)
   if not torch.isfinite(loss):raise RuntimeError('Non-finite CTC loss; target/input length or data contract invalid.')
   if training:
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),clip);opt.step()
   losses.append(float(loss.detach()))
   if not training:
    id2={v:k for k,v in loader.dataset.vocab.items()};offset=0
    for j,n in enumerate(target_lengths.tolist()):
     refs.append(texts[j]);ids=greedy_decode(logits[j].detach().cpu(),int(lengths[j]),blank);hyps.append([id2[k] for k in ids]);offset+=n
 scores=score_sequences(refs,hyps) if not training else None
 return float(np.mean(losses)),scores

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--data',default='data');p.add_argument('--output',required=True);a=p.parse_args()
 cfg=json.loads(Path(a.config).read_text(encoding='utf-8'));seed=int(cfg.get('seed',42));random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(min(4,torch.get_num_threads()));data=Path(a.data);vocab=json.loads((data/'vocab.json').read_text(encoding='utf-8'));arch=cfg['architecture'];feature=cfg['feature_column'];classes=len(vocab)
 train=GlossDataset(data,'train',feature);dev=GlossDataset(data,'dev',feature);batch=int(cfg.get('batch_size',8));tl=DataLoader(train,batch_size=batch,shuffle=True,collate_fn=collate);vl=DataLoader(dev,batch_size=batch,shuffle=False,collate_fn=collate)
 if arch=='cnn_bigru_ctc':model=CNNBiGRUCTC(classes,input_dim=cfg['input_dim'],channels=cfg['conv_channels'],conv_depth=cfg['conv_depth'],kernel=cfg['kernel_size'],hidden=cfg['hidden_size'],layers=cfg['recurrent_layers'],dropout=cfg['dropout'])
 elif arch=='siddiqui_lstm_ctc_adaptation':model=SiddiquiLSTMCTC(classes,input_dim=cfg['input_dim'],units=tuple(cfg['lstm_units']))
 else:raise ValueError(f'Unsupported architecture {arch}')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=float(cfg['learning_rate']),weight_decay=float(cfg.get('weight_decay',0.)))
 epochs=int(cfg['epochs']);sched=None
 if cfg.get('scheduler')=='linear_decay_to_0.01':sched=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=.01,total_iters=epochs)
 clip=float(cfg.get('gradient_clip_norm',5.));dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():raise FileExistsError(f'Refusing to overwrite checkpoint {dest}; choose a new experiment output.')
 exp_id=cfg['experiment_id'];expdir=ROOT/'results'/exp_id
 if expdir.exists():raise FileExistsError(f'Refusing to overwrite result directory {expdir}.')
 expdir.mkdir(parents=True);(expdir/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
 best=float('inf');history=[];start=time.perf_counter();best_epoch=0
 for ep in range(1,epochs+1):
  tr,_=epoch(model,tl,opt,device,clip=clip);dv,metrics=epoch(model,vl,None,device,clip=clip)
  if sched:sched.step()
  row={'epoch':ep,'train_ctc_loss':tr,'dev_ctc_loss':dv,'dev_wer_greedy':metrics['wer'],'dev_cer_greedy':metrics['cer'],'dev_sequence_accuracy_greedy':metrics['sequence_accuracy'],'lr':opt.param_groups[0]['lr']};history.append(row);print(json.dumps(row),flush=True)
  if dv<best:
   best=dv;best_epoch=ep;torch.save({'state_dict':model.state_dict(),'config':cfg,'vocab':vocab,'seed':seed,'best_epoch':ep},dest)
 elapsed=time.perf_counter()-start
 hist={'experiment_id':exp_id,'training_seconds':elapsed,'parameters':parameter_count(model),'device':str(device),'best_epoch':best_epoch,'history':history}
 (expdir/'history.json').write_text(json.dumps(hist,indent=2),encoding='utf-8');(dest.with_suffix('.history.json')).write_text(json.dumps(hist,indent=2),encoding='utf-8')
 fig,axes=plt.subplots(1,2,figsize=(10,4));xs=[r['epoch'] for r in history]
 axes[0].plot(xs,[r['train_ctc_loss'] for r in history],label='train');axes[0].plot(xs,[r['dev_ctc_loss'] for r in history],label='dev');axes[0].set(title='CTC loss',xlabel='Epoch',ylabel='Loss');axes[0].legend()
 axes[1].plot(xs,[r['dev_wer_greedy'] for r in history],label='dev greedy WER');axes[1].plot(xs,[r['dev_cer_greedy'] for r in history],label='dev greedy CER');axes[1].set(title='Development error',xlabel='Epoch',ylabel='Error rate');axes[1].legend()
 fig.tight_layout();fig.savefig(ROOT/'plots'/f'{exp_id}_curves.png',dpi=170);plt.close(fig)
 bestrow=history[best_epoch-1]
 print(json.dumps({'checkpoint':str(dest),'best_epoch':best_epoch,'training_seconds':elapsed,'parameters':hist['parameters'],'dev':bestrow},indent=2))

if __name__=='__main__':main()
