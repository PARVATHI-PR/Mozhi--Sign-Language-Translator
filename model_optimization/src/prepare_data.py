"""Create isolated, corrected 258D/126D train-dev caches; never copy the test split."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def resample(x,n):
    if len(x)==0: raise ValueError('Empty input feature sequence')
    if len(x)==1:return np.repeat(x,n,axis=0).astype(np.float32)
    old=np.linspace(0,1,len(x)); new=np.linspace(0,1,n)
    return np.stack([np.interp(new,old,x[:,j]) for j in range(x.shape[1])],axis=1).astype(np.float32)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser(); p.add_argument('--cache',default='../kd_mslrt_experiment/_run_data'); p.add_argument('--output',default='data'); a=p.parse_args()
 cache=Path(a.cache).resolve(); out=Path(a.output)
 if out.exists() and any(out.iterdir()):p.error(f'Output directory not empty: {out}. Select a fresh directory.')
 (out/'features').mkdir(parents=True,exist_ok=True); vocab=json.loads((cache/'vocab.json').read_text(encoding='utf-8'))
 (out/'vocab.json').write_text(json.dumps(vocab,indent=2),encoding='utf-8')
 seen_hashes=set();removed=[]
 for split in ('train','dev'):
  rows=[]
  for i,line in enumerate((cache/f'{split}.jsonl').read_text(encoding='utf-8').splitlines()):
   if not line.strip():continue
   item=json.loads(line); video=cache/item['video']; video_hash=sha(video)
   if video_hash in seen_hashes:
    removed.append({'source_split':split,'source_index':i,'phrase_label':item['label'],'video':item['video'],'reason':'exact sampled-video duplicate of earlier retained train/dev item'});continue
   seen_hashes.add(video_hash)
   source=cache/item['features']; x=np.load(source,allow_pickle=False).astype(np.float32)
   if x.ndim!=2 or x.shape[1]!=276 or not np.isfinite(x).all():raise ValueError(f'Unexpected data array {source}: {x.shape}')
   stem=f'{split}_{i:04d}'; np.save(out/'features'/f'{stem}_hp.npy',x[:,:258]); np.save(out/'features'/f'{stem}_hand30.npy',resample(x[:,:126],30)); np.save(out/'features'/f'{stem}_hand48.npy',resample(x[:,:126],48))
   rows.append({'id':stem,'phrase_label':item['label'],'features_hp':f'features/{stem}_hp.npy','features_hand30':f'features/{stem}_hand30.npy','features_hand48':f'features/{stem}_hand48.npy','glosses':item['glosses']})
  (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 (out/'data_status.json').write_text(json.dumps({'source':str(cache),'included_splits':['train','dev'],'held_out_test_copied':False,'input_channels_original':276,'real_channels_retained':258,'hand_channels':126,'signer_ids':'unavailable','gloss_annotation_status':'unvalidated candidate labels','exact_video_duplicates_removed':removed},indent=2),encoding='utf-8')
 (out/'removed_duplicates.json').write_text(json.dumps(removed,indent=2),encoding='utf-8')
 print(f"Prepared train/dev only. Exact duplicate sampled videos removed={len(removed)}. Train={len((out/'train.jsonl').read_text(encoding='utf-8').splitlines())}; dev={len((out/'dev.jsonl').read_text(encoding='utf-8').splitlines())}; test not copied.")
if __name__=='__main__':main()
