"""Read-only audit of the cached CTC data; writes reports only in model_optimization."""
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np

def read_jsonl(path): return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',default='../kd_mslrt_experiment/_run_data'); p.add_argument('--output',default='results'); a=p.parse_args()
    cache=Path(a.cache).resolve(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    parts={s:read_jsonl(cache/f'{s}.jsonl') for s in ('train','dev','test')}
    vocab=json.loads((cache/'vocab.json').read_text(encoding='utf-8'))
    allrows=[]; class_counts=collections.Counter(); gloss_counts=collections.Counter(); hashes=collections.defaultdict(list)
    missing={'hand_all_zero_frames':0,'pose_all_zero_frames':0,'all_zero_frames':0}; frames=0; nonfinite=0
    ctc_invalid=[]; pooled_invalid=[]; token_repeats=0; max_target=0; max_target_plus_repeats=0; signer_present=0; video_hashes=collections.defaultdict(list)
    for split,rows in parts.items():
        for ix,row in enumerate(rows):
            row=dict(row); row['_split']=split; allrows.append(row); class_counts[row['label']]+=1
            gloss=row.get('glosses',[]); gloss_counts.update(gloss)
            ids=[vocab.get(t,-1) for t in gloss]
            max_target=max(max_target,len(ids))
            if not ids or -1 in ids or 0 in ids: ctc_invalid.append((split,ix,'empty/OOV/blank-target'))
            repeats=sum(a==b for a,b in zip(ids,ids[1:]))
            token_repeats+=repeats
            min_frames=len(ids)+repeats; max_target_plus_repeats=max(max_target_plus_repeats,min_frames)
            if len(ids)+repeats>48: ctc_invalid.append((split,ix,'target exceeds 48-frame CTC minimum'))
            if min_frames>24: pooled_invalid.append((split,ix,'target exceeds 24-frame pooled student CTC minimum'))
            if row.get('signer_id'): signer_present+=1
            fp=cache/row['features']; raw=np.load(fp,allow_pickle=False)
            if raw.ndim!=2 or raw.shape[1]!=276: ctc_invalid.append((split,ix,f'feature shape {raw.shape}'))
            if raw.ndim==2 and raw.shape[1]>=258:
                nonfinite+=int((~np.isfinite(raw[:,:258])).sum()); n=len(raw); frames+=n
                missing['hand_all_zero_frames']+=int(np.all(raw[:,:126]==0,axis=1).sum())
                missing['pose_all_zero_frames']+=int(np.all(raw[:,126:258]==0,axis=1).sum())
                missing['all_zero_frames']+=int(np.all(raw[:,:258]==0,axis=1).sum())
                if raw.shape[1]>258 and not np.all(raw[:,258:]==0): ctc_invalid.append((split,ix,'expected channels 258:276 all zero'))
            hashes[sha(fp)].append((split,ix,row['label']))
            if row.get('video'):
                vp=cache/row['video']
                if vp.exists(): video_hashes[sha(vp)].append((split,ix,row['label']))
    dup_feat=[v for v in hashes.values() if len(v)>1]
    dup_video=[v for v in video_hashes.values() if len(v)>1]
    cross_feat=[v for v in dup_feat if len({x[0] for x in v})>1]
    cross_video=[v for v in dup_video if len({x[0] for x in v})>1]
    summary={'samples':{k:len(v) for k,v in parts.items()},'total_samples':len(allrows),'phrase_labels':len(class_counts),
      'gloss_vocab_size':len(vocab)-1,'train_classes':len({r['label'] for r in parts['train']}),'dev_classes':len({r['label'] for r in parts['dev']}),'test_classes':len({r['label'] for r in parts['test']}),
      'signer_ids_present':signer_present,'signer_independence':'UNKNOWN; signer IDs absent from all cached rows',
      'feature_shapes_observed':'all arrays expected [48,276]; channels 258:276 are zero padding; 258 real channels are hands+pose',
      'finite_feature_values':not bool(nonfinite),'nonfinite_count':nonfinite,'frame_count':frames,'zero_landmark_frame_counts':missing,
      'feature_hash_duplicate_groups':len(dup_feat),'feature_hash_cross_split_groups':len(cross_feat),'video_array_hash_duplicate_groups':len(dup_video),'video_array_hash_cross_split_groups':len(cross_video),
      'ctc_target_invalid_count':len(ctc_invalid),'pooled_student_target_invalid_count':len(pooled_invalid),'adjacent_repeated_target_tokens':token_repeats,'max_target_tokens':max_target,'max_target_plus_repeats':max_target_plus_repeats,'blank_token_id':vocab.get('<blank>'),
      'min_phrase_samples':min(class_counts.values()),'max_phrase_samples':max(class_counts.values()),
      'top_glosses':gloss_counts.most_common(20),'labels_reviewed_by_signer':False,'test_previously_used':True}
    (out/'dataset_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    imbalance=['| Phrase label | Clips |','|---|---:|']+ [f'| {k.replace("|","\\|")} | {v} |' for k,v in sorted(class_counts.items(),key=lambda x:(x[1],x[0]))]
    md=['# Dataset and pipeline audit','',f"Generated from `{cache}`. This audit reads cached arrays/manifests only; it does not modify source data.",'',
      '## Split and signer metadata','',f"- Samples: train {len(parts['train'])}, dev {len(parts['dev'])}, test {len(parts['test'])} (total {len(allrows)}).",'- The manifests contain no reliable signer/session/source identifiers; signer-disjointness is unknown.','- The historical 98-sample test split has existing reported CTC metrics, so it is not untouched and is excluded from optimization.','- The separate 204-sample phrase-classification split is not this CTC test task.', '',
      '## Inputs, labels, and CTC checks','',f"- {len(class_counts)} English phrase folder labels, {len(vocab)-1} gloss tokens.", '- Input cache arrays are 48x276: 258 MediaPipe hand+pose channels plus 18 adapter zeros. No face landmarks are included.',f"- Non-finite values among real 258 channels: {nonfinite}.",f"- Hand-all-zero frames: {missing['hand_all_zero_frames']}/{frames}; pose-all-zero frames: {missing['pose_all_zero_frames']}/{frames}; whole-feature-zero frames: {missing['all_zero_frames']}/{frames}.",f"- Base CTC target validity failures at 48 steps: {len(ctc_invalid)}; the 24-step pooled KD student would have {len(pooled_invalid)} too-long targets. Maximum target plus repeated-token minimum is {max_target_plus_repeats}; adjacent repeated token pairs total {token_repeats}. Blank ID is {vocab.get('<blank>')}.", '- Gloss strings are candidate sentence-level annotations with no timing; no fluent signer review was found. These are not validated ground truth.', '',
      '## Duplicate and imbalance audit','',f"- Exact feature-array duplicate groups: {len(dup_feat)}; groups crossing train/dev/test: {len(cross_feat)}.",f"- Exact sampled-video-array duplicate groups: {len(dup_video)}; groups crossing splits: {len(cross_video)}.", '- Existing source audit found five exact duplicate groups and five near-duplicate candidate pairs among the 487 eligible source clips; derivative/source relationships remain unresolved.', '- Similar-but-not-identical videos are not ruled out by exact hashes. Perceptual near-duplicate review is still needed.', '', '## Per-phrase counts','',*imbalance,'',
      '## Assessment','', 'The cache can support exploratory train/dev optimization of a phrase-to-gloss CTC pipeline, but not a defensible unseen-signer estimate. We retain the supplied test set without evaluating it because it has already been used in historical reporting. Split leakage through signer overlap or unresolved derivatives cannot be excluded. Data audit should be treated as provisional until the source videos, annotations, signers, and duplicate lineage are reviewed.']
    (out/'dataset_audit.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
