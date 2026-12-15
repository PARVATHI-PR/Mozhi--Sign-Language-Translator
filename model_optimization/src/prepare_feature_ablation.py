"""Build train/dev-only feature variants with train-fitted masked normalization."""
import argparse, json
from pathlib import Path
import numpy as np

GROUPS=((0,63),(63,126),(126,258))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='data_v3');p.add_argument('--output',required=True);a=p.parse_args()
    src=Path(a.source);dst=Path(a.output)
    if dst.exists() and any(dst.iterdir()): raise FileExistsError(f'{dst} must be empty or absent')
    dst.mkdir(parents=True,exist_ok=True);(dst/'features').mkdir(exist_ok=True)
    manifests={s:[json.loads(x) for x in (src/f'{s}.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()] for s in ('train','dev')}
    sums=np.zeros(258);sq=np.zeros(258);counts=np.zeros(258)
    for r in manifests['train']:
        x=np.load(src/r['features_hp']).astype(np.float64)
        valid=np.stack([np.any(x[:,lo:hi]!=0,axis=1) for lo,hi in GROUPS],axis=1)
        mask=np.concatenate([valid[:,0:1].repeat(63,axis=1),valid[:,1:2].repeat(63,axis=1),valid[:,2:3].repeat(132,axis=1)],axis=1)
        sums+=(x*mask).sum(0);sq+=(x*x*mask).sum(0);counts+=mask.sum(0)
    mean=sums/np.maximum(counts,1);var=np.maximum(sq/np.maximum(counts,1)-mean*mean,1e-8);std=np.sqrt(var)
    (dst/'normalization_stats.json').write_text(json.dumps({'fit_split':'train','mean':mean.tolist(),'std':std.tolist(),'groups':GROUPS},indent=2),encoding='utf-8')
    for split,rows in manifests.items():
        out=[]
        for r in rows:
            x=np.load(src/r['features_hp']).astype(np.float32)
            present=np.stack([np.any(x[:,lo:hi]!=0,axis=1) for lo,hi in GROUPS],axis=1).astype(np.float32)
            m=np.concatenate([present[:,0:1].repeat(63,axis=1),present[:,1:2].repeat(63,axis=1),present[:,2:3].repeat(132,axis=1)],axis=1)
            z=np.where(m>0,(x-mean.astype(np.float32))/std.astype(np.float32),0).astype(np.float32)
            # normalized feature variant and normalized + three detection indicators
            for suffix,val in (('norm',z),('normmask',np.concatenate([z,present],axis=1))):
                name=f"{r['id']}_{suffix}.npy";np.save(dst/'features'/name,val)
                r[f'features_{suffix}']=f'features/{name}'
            out.append(r)
        (dst/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out),encoding='utf-8')
    (dst/'vocab.json').write_text((src/'vocab.json').read_text(encoding='utf-8'),encoding='utf-8')
    (dst/'README.md').write_text('Train/dev-only feature ablation. Per-channel mean/std fit only on present train frames; missing blocks remain zero. normmask adds hand-left-slot, hand-right-slot, and pose presence indicators. No test data included.\n',encoding='utf-8')
    print(json.dumps({'train':len(manifests['train']),'dev':len(manifests['dev']),'normalization_fit':'train only','variants':['norm','normmask']}))
if __name__=='__main__':main()
