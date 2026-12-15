"""Train either model on the shared train partition; checkpoint paths are no-overwrite."""
import argparse,json,random,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import matplotlib.pyplot as plt
from models.lstm import SiddiquiLSTM,ProposedSentenceGRU

class Samples(Dataset):
    def __init__(self,root,rows,key): self.root,self.rows,self.key=root,rows,key
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return torch.from_numpy(np.load(self.root/r[self.key]).astype('float32')),int(r['class_id'])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--model',choices=['siddiqui','proposed'],required=True); p.add_argument('--config',default='config/experiment.json'); p.add_argument('--output'); a=p.parse_args()
    c=json.loads(Path(a.config).read_text()); seed=int(c['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    root=Path(a.data); rows=[json.loads(s) for s in (root/'train.jsonl').read_text().splitlines() if s.strip()]
    order=np.random.default_rng(seed).permutation(len(rows)); n=max(1,round(len(rows)*c['validation_fraction_of_train'])); dev=[rows[i] for i in order[:n]]; train=[rows[i] for i in order[n:]]
    key='hand_features' if a.model=='siddiqui' else 'proposed_features'; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr=DataLoader(Samples(root,train,key),batch_size=c['batch_size'],shuffle=True); dv=DataLoader(Samples(root,dev,key),batch_size=c['batch_size'])
    labels=json.loads((root/'labels.json').read_text()); model=(SiddiquiLSTM(len(labels),hidden_sizes=tuple(c['hidden_sizes'])) if a.model=='siddiqui' else ProposedSentenceGRU(len(labels))).to(device)
    if a.model=='proposed':
        epochs=35; opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-3)
    else:
        epochs=int(c['epochs']); opt=torch.optim.Adam(model.parameters(),lr=float(c['learning_rate']))
    lossfn=nn.CrossEntropyLoss(); dest=Path(a.output or f'checkpoints/{a.model}.pt'); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}; choose another output.')
    # Checkpoint selection: highest validation accuracy, ties broken by lower loss.
    # (Selecting on validation loss alone picked epoch 1-3 models, because with
    # ~1 validation clip per class the loss rises as soon as the model becomes
    # confident, long before accuracy peaks.)
    best=(-1.0,float('inf')); hist=[]; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); ls=[]; cor=tot=0
        for x,y in tr:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); z=model(x); loss=lossfn(z,y); loss.backward(); opt.step(); ls.append(loss.item()); cor+=(z.argmax(1)==y).sum().item(); tot+=len(y)
        model.eval(); vl=[]; vc=vt=0
        with torch.no_grad():
            for x,y in dv:
                x,y=x.to(device),y.to(device); z=model(x); vl.append(lossfn(z,y).item()); vc+=(z.argmax(1)==y).sum().item(); vt+=len(y)
        rec={'epoch':epoch,'train_loss':float(np.mean(ls)),'train_accuracy':cor/tot,'validation_loss':float(np.mean(vl)),'validation_accuracy':vc/vt}; hist.append(rec); print(json.dumps(rec))
        if rec['validation_accuracy']>best[0] or (rec['validation_accuracy']==best[0] and rec['validation_loss']<best[1]):
            best=(rec['validation_accuracy'],rec['validation_loss']); torch.save({'state_dict':model.state_dict(),'labels':labels,'model':a.model,'config':c,'epoch':epoch},dest)
    record={'training_seconds':time.perf_counter()-start,'seed':seed,'selection':'max validation_accuracy, tie -> min validation_loss','best_validation_accuracy':best[0],'history':hist}
    dest.with_suffix('.history.json').write_text(json.dumps(record,indent=2))
    plotdir=Path('plots'); plotdir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4)); epochs_x=[r['epoch'] for r in hist]
    axes[0].plot(epochs_x,[r['train_accuracy'] for r in hist],label='train'); axes[0].plot(epochs_x,[r['validation_accuracy'] for r in hist],label='validation'); axes[0].set(title='Accuracy',xlabel='Epoch',ylabel='Accuracy'); axes[0].legend()
    axes[1].plot(epochs_x,[r['train_loss'] for r in hist],label='train'); axes[1].plot(epochs_x,[r['validation_loss'] for r in hist],label='validation'); axes[1].set(title='Loss',xlabel='Epoch',ylabel='Cross entropy'); axes[1].legend()
    fig.suptitle(a.model); fig.tight_layout(); fig.savefig(plotdir/f'{a.model}_training_curves.png',dpi=180); plt.close(fig)

if __name__=='__main__': main()
