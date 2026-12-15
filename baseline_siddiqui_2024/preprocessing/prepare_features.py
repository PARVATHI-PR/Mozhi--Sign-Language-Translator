"""Prepare shared hand-only and proposed-model arrays from a reviewed JSONL manifest."""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit


def resample(x, n):
    if len(x) == 1: return np.repeat(x, n, axis=0).astype(np.float32)
    old=np.linspace(0.,1.,len(x)); new=np.linspace(0.,1.,n)
    return np.stack([np.interp(new,old,x[:,j]) for j in range(x.shape[1])],axis=1).astype(np.float32)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--output',default='data/prepared')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--allow-verified-split',action='store_true')
    a=p.parse_args()
    if not a.allow_verified_split: p.error('Refusing split creation without explicit label/split review acknowledgement.')
    rows=[json.loads(s) for s in Path(a.manifest).read_text(encoding='utf-8').splitlines() if s.strip()]
    if not rows or any(not all(k in r for k in ('id','label','features')) for r in rows): p.error('Rows require id,label,features.')
    ids=[str(r['id']) for r in rows]
    if len(ids)!=len(set(ids)): p.error('Duplicate sample IDs.')
    labels=sorted({str(r['label']) for r in rows}); y=np.array([labels.index(str(r['label'])) for r in rows])
    counts=np.bincount(y,minlength=len(labels)); singleton_classes=np.flatnonzero(counts==1).tolist()
    all_idx=np.arange(len(rows)); signer_ok=all(r.get('signer_id') for r in rows)
    if all(r.get('split') in ('train','test') for r in rows):
        tr=np.array([i for i,r in enumerate(rows) if r['split']=='train']); te=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
        if not len(tr) or not len(te): p.error('Explicit split must include train and test samples.')
    elif signer_ok:
        eligible=np.flatnonzero(counts>1); pool=all_idx[np.isin(y,eligible)]
        candidates=GroupShuffleSplit(n_splits=128,test_size=.3,random_state=a.seed).split(pool,y[pool],[str(rows[i]['signer_id']) for i in pool])
        valid=[]
        for ti,ei in candidates:
            train_pool,test_pool=pool[ti],pool[ei]
            if set(y[train_pool])==set(eligible) and set(y[test_pool])==set(eligible): valid.append((train_pool,test_pool))
        if not valid: p.error('Could not find a signer-disjoint split covering every class with at least two samples.')
        tr,te=min(valid,key=lambda pair:abs(len(pair[1])-.3*len(pool)))
        tr=np.concatenate([tr,all_idx[counts[y]==1]])
    else:
        rng=np.random.default_rng(a.seed); train_parts=[]; test_parts=[]
        for class_id in range(len(labels)):
            group=all_idx[y==class_id].copy(); rng.shuffle(group)
            n_test=max(1,min(len(group)-1,round(.3*len(group)))) if len(group)>1 else 0
            test_parts.extend(group[:n_test]); train_parts.extend(group[n_test:])
        target_test=round(.3*len(rows))
        # Keep the requested overall ratio exact where possible while retaining
        # at least one train and one test sample for every multi-sample class.
        while len(test_parts)<target_test:
            tr_counts=np.bincount(y[np.asarray(train_parts,dtype=int)],minlength=len(labels))
            te_counts=np.bincount(y[np.asarray(test_parts,dtype=int)],minlength=len(labels))
            candidates=[c for c in range(len(labels)) if tr_counts[c]>1]
            if not candidates: break
            c=max(candidates,key=lambda k:(.3*counts[k]-te_counts[k],tr_counts[k]))
            positions=[j for j,i in enumerate(train_parts) if y[i]==c]
            j=int(rng.choice(positions)); test_parts.append(train_parts.pop(j))
        while len(test_parts)>target_test:
            tr_counts=np.bincount(y[np.asarray(train_parts,dtype=int)],minlength=len(labels))
            te_counts=np.bincount(y[np.asarray(test_parts,dtype=int)],minlength=len(labels))
            candidates=[c for c in range(len(labels)) if te_counts[c]>1]
            if not candidates: break
            c=max(candidates,key=lambda k:(te_counts[k]-.3*counts[k],te_counts[k]))
            positions=[j for j,i in enumerate(test_parts) if y[i]==c]
            j=int(rng.choice(positions)); train_parts.append(test_parts.pop(j))
        tr=np.asarray(train_parts,dtype=int); te=np.asarray(test_parts,dtype=int)
    if set(y[tr])!=set(range(len(labels))): p.error('Every class must be present in training.')
    if not len(te): p.error('No test samples were assigned.')
    if signer_ok and not {str(rows[i]['signer_id']) for i in tr}.isdisjoint(str(rows[i]['signer_id']) for i in te): p.error('Signer leakage across train and test.')
    out=Path(a.output)
    if out.exists() and any(out.iterdir()): p.error(f'Output directory is not empty: {out}. Choose a new --output to avoid overwriting files.')
    (out/'features').mkdir(parents=True,exist_ok=True); parts={'train':[],'test':[]}
    train_ids=set(tr.tolist())
    for i,r in enumerate(rows):
        x=np.load(r['features']).astype(np.float32)
        if x.ndim!=2 or x.shape[1]<258 or not np.isfinite(x).all(): p.error(f"{r['id']}: expected finite [T,258] features.")
        name=f'{i:05d}'; np.save(out/'features'/f'{name}_hand.npy',resample(x[:,:126],30)); np.save(out/'features'/f'{name}_proposed.npy',resample(x[:,:258],48))
        split='train' if i in train_ids else 'test'
        parts[split].append({'id':ids[i],'label':str(r['label']),'class_id':int(y[i]),'hand_features':f'features/{name}_hand.npy','proposed_features':f'features/{name}_proposed.npy'})
    for split,items in parts.items(): (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items),encoding='utf-8')
    (out/'labels.json').write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding='utf-8')
    test_classes=sorted(set(y[te].tolist()))
    (out/'split_info.json').write_text(json.dumps({'seed':a.seed,'train_fraction':len(tr)/len(rows),'train':len(tr),'test':len(te),'classes':len(labels),'classes_with_test_support':len(test_classes),'classes_without_test_support':[labels[i] for i in range(len(labels)) if i not in test_classes],'singleton_classes_kept_train_only':[labels[i] for i in singleton_classes],'split_status':'signer-disjoint' if signer_ok else 'clip-stratified; signer status unknown'},indent=2),encoding='utf-8')


if __name__=='__main__': main()
