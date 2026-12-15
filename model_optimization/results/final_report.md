# Final report — Mozhi optimization study

## 1. Objective and task identity

The goal was to improve continuous sign-to-gloss recognition while preserving the original Mozhi application and its checkpoints. The 204-clip comparison recently discussed (Siddiqui 0.98, proposed 0.49) is a **phrase-classification** comparison. The metric JSON values are 0.0098039 and 0.0049020: **0.98% and 0.49%**, respectively. It did not evaluate CTC and cannot establish performance for the CNN-BiGRU-CTC recognizer. The root Mozhi app is a 101-way whole-phrase bidirectional GRU; the sequence CTC model resides separately in `existing_baseline_model/model.py`.

## 2. Audited architecture and pipeline

The selected CTC architecture was two Conv1d/BatchNorm/ReLU blocks (kernel 5, 256 channels), two-layer bidirectional GRU (hidden 256/direction, dropout 0.25), linear 167-token logits, and CTC loss. The historical training recipe used AdamW, LR 1e-4, weight decay 1e-4, batch 8, gradient clipping 5, linear LR decay, and a reported 10-epoch CPU pilot. CTCLoss in the legacy script uses `zero_infinity=True`, which can hide invalid examples. Its greedy decoder correctly collapses adjacent repeated tokens only when not separated by blank; no beam decoder was included.

The root extractor uses MediaPipe Tasks Hands + Pose, **not Holistic**: 126 hand coordinates plus 132 pose x/y/z/visibility values = 258 dimensions. Missing detections are zero-filled. The CTC adapter appends 18 zeros, yielding 276D, but no face channel is present. This optimization's CTC baseline keeps the original architecture while removing those non-informative zeros. The KD experiment is a separate four-convolution + pooled BiLSTM/CTC/distillation student, not the CNN-BiGRU model.

The Siddiqui comparison in this folder uses a three-layer 64/128/64 hand-only LSTM, final per-frame logits and CTC. This is an **executable sequence-task adaptation**, not an exact reproduction: the paper does not specify enough of the final model or sequence loss/decoder for exact reproduction. Both CTC models use identical train/dev clip IDs and candidate gloss strings; the Siddiqui adaptation uses the paper-inspired 30-frame hand-only representation, while the proposed model uses 48-frame hand+pose inputs.

## 3. Dataset, preprocessing, leakage, and labels

The cached ISL-CSLRT source has 680 samples, 100 phrase folder labels, 167 gloss tokens, and partitions of 485 train / 97 dev / 98 test. It was split by clip within labels; signer/session/source identities are absent. The sample counts per phrase range from 1 to 9. Candidate glosses are unaligned sentence-level strings and have not been reviewed by fluent signers.

Read-only dataset audit found: 0 non-finite values in real feature channels; 7,626/32,640 frames with both hand blocks all-zero (23.4%); one pose-all-zero frame; zero exact landmark-array duplicate groups; five exact sampled-video-array duplicate groups, two crossing the supplied partitions. Existing local source audit also identified five near-duplicate candidates among 487 eligible clips, unresolved derivative lineage. The isolated experiment copy removed four exact duplicate samples from train/dev (three within train and one train/dev duplicate), resulting in 482 train / 96 dev. The historical 98-sample test was not copied or read by training/evaluation; it already has a CTC report, so it is not an untouched test. No signer-independent split could be constructed.

CTC audit: blank token ID 0; no blank/OOV/empty targets; maximum target plus required repeated-token steps is 8, fitting both 48-step base and 24-step pooled KD constraints; zero repeated adjacent token pairs observed. The new trainer uses `zero_infinity=False` and aborts on non-finite loss. Greedy and width-10 prefix-beam decoding were compared on dev. Feature+label details are in `results/dataset_audit.md` and `results/dataset_audit.json`.

## 4. Experiments and results

All main comparisons below use 482 train / 96 dev, fixed seed 42, 10 epochs, and the same candidate gloss sequences. WER/CER/sequence accuracy are **development** metrics. The referenced labels are not validated ground truth. “Gloss accuracy” is reported as 1−WER and is not frame accuracy. The Siddiqui LSTM is a sequence-model adaptation.

All runs used the available CPU-only PyTorch environment; latency is CPU model-forward time and excludes MediaPipe extraction and CTC decoding.

| Experiment | Input / architecture change | Dev CTC loss | Greedy WER | Greedy CER | Exact sequence | Train sec | Infer ms/sample | Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNN-BiGRU baseline | 258D; 2 conv x 256; 2-layer BiGRU x 256 | 4.3168 | 82.94% | 81.04% | 0% | 88.46 | 22.78 | 2,717,864 |
| Siddiqui LSTM-CTC adaptation | 126D hands, 30 frames; LSTM 64/128/64 | 5.6843 | 100.00% | 100.00% | 0% | 14.01 | 1.84 | 209,928 |
| Hands-only ablation | 126D; CNN-BiGRU unchanged | 4.4355 | 89.12% | 88.02% | 0% | 138.01 | 18.41 | 2,548,904 |
| Conv channels 128 | 258D; 2 conv x 128 | 4.4679 | 89.12% | 88.02% | 0% | 121.95 | 17.09 | 2,109,608 |
| Conv depth 1 | 258D; conv blocks 2→1 | 4.3849 | 89.12% | 88.02% | 0% | 124.39 | 18.89 | 2,389,416 |
| BiGRU hidden 128 | 258D; hidden 256→128/direction | 4.6087 | 89.12% | 88.02% | 0% | 86.57 | 21.21 | 1,295,528 |
| One-layer BiGRU | 258D; recurrent layers 2→1 | 4.3006 | 82.94% | 81.04% | 0% | 70.40 | 7.93 | 1,535,144 |
| Kernel 3 | 258D; conv kernel 5→3 | 4.4020 | 89.12% | 88.02% | 0% | 158.83 | 16.58 | 2,454,696 |
| Dropout 0.1 | 258D; dropout 0.25→0.1 | 4.3025 | 82.94% | 81.04% | 0% | 129.55 | 16.50 | 2,717,864 |
| One-layer BiGRU, LR 2e-4 | 258D; LR 1e-4→2e-4 | **4.1333** | **82.94%** | **81.04%** | 0% | 66.18 | 8.25 | 1,535,144 |

For the selected model and baseline, width-10 prefix beam search matched greedy WER/CER on this dev set. For Siddiqui LSTM-CTC it improved dev WER from 100.00% greedy to 99.71%, still with 0% exact sequence accuracy. Per-run beam metrics and inference timings are in `experiment_results.csv` and the JSONs under `results/`.

The best setting was selected by lowest development CTC loss: one BiGRU layer and LR 2e-4. Compared with the reproduced two-layer baseline it retained the same dev WER/CER and 0% exact-sequence accuracy, used 43.5% fewer parameters, reduced measured CPU forward time from 22.78 to 8.25 ms/sample, and reduced recorded training time from 88.46 to 66.18 s. **No recognition error-rate improvement was measured.** Loss is lower, but accuracy has not improved.

The older 204-clip phrase-class results and historical 98-clip CTC test result are kept separate. The historical report gives WER 88.83% (derived 1−WER gloss accuracy 11.17%) on its clip test using 276D inputs. It is not directly comparable with the new dev results because the split, data copy, feature width, duplicate treatment, and selection status differ.

## 5. Experiment design decisions and unrun options

- Compared hands-only vs hands+pose; face input was unavailable.
- Compared convolution depth, channels, kernel size, recurrent depth, recurrent hidden size, dropout, and learning rate individually.
- Reused the baseline linear LR schedule and gradient clip; did not sweep batch size or add early stopping in this fixed 10-epoch pilot.
- Did not use landmark flip/rotation augmentation: hand slots are detector-order rather than stable left/right, so horizontal flip semantics are unresolved. No augmentation result is claimed.
- Edit-aligned token confusion matrices and per-gloss reports are now saved for the selected candidate, baseline, and two feature ablations (for example `results/best_candidate_dev_detailed_gloss_confusion.png` and `*_classification_report.csv`). These are token-level edit alignments with insertion/deletion categories, **not** frame-level matrices; there are no frame-aligned gloss labels.
- Test WER/CER and signer-independent metrics are **not available**. The only cached test was already used historically and signer IDs are missing. It was not repeatedly tuned against or evaluated here.

## 6. Best candidate and architecture

The best validation-loss candidate is saved separately as `checkpoints/best_validation_candidate.pt` with its config. The architecture diagram is `plots/optimized_architecture.svg`; development comparison and inference plots are under `plots/`. Training/validation curves are saved per experiment. The checkpoint is a development-selected candidate, not a validated production model.

The selected model was not retrained on combined train+dev and no final test evaluation was run. The historical test is not untouched and signer IDs/references are unavailable; retraining and then scoring that test would not meet the stated final-evaluation criterion. Phase 6 is therefore blocked pending a new locked signer-disjoint dataset and validated references.

## 7. Follow-up targeted feature experiments

All follow-up runs use the same 482/96 train/dev cache, seed 42, one-layer 258D CNN-BiGRU-CTC starting configuration, LR 2e-4, batch 8, 10 epochs, AdamW, weight decay 1e-4, gradient clip 5, and the same linear decay schedule. The only changes are the feature representation. Mean/std are fitted over **present train frames only**; zero-filled missing blocks remain zero. The `normmask` variant additionally appends three per-frame detection flags (the two hand slots and pose). Both runs use unique configs, checkpoints, histories, and result artifacts.

| Follow-up run | Train derived 1-WER | Dev derived 1-WER | Train-dev gap (pp) | Dev WER | Dev CER | Exact sequence | Dev CTC loss | Top dev hypothesis pattern |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Selected raw-feature candidate | 17.00% | 17.06% | -0.06 | 82.94% | 81.04% | 0% | 4.1333 | `I YOU` for all 96 clips |
| Train-only masked normalization | 11.55% | 11.18% | +0.37 | 88.82% | 88.02% | 0% | 4.3594 | `YOU` for 95/96; `ME` for 1 |
| Normalization + presence flags | 11.55% | 10.88% | +0.67 | 89.12% | 88.02% | 0% | 4.4053 | `YOU` for all 96 |

Here train/dev “derived 1-WER” is sequence gloss-token accuracy derived from WER, **not** conventional class accuracy. The gaps are train minus dev in percentage points. The small gaps for the raw candidate do not show generalization because the prediction is constant. The normalization variants are worse than the raw candidate. New train/dev detailed JSONs include edit-aligned micro precision, recall, F1, insertions/deletions, per-token CSVs, confusion CSVs/plots, and predictions. Summary rows are in `experiment_results.csv`.

The class/token error pattern is dominated by blank/deletion behavior and frequent gloss substitutions. The raw selected candidate emits only `I YOU`, missing most reference tokens; normalization models output only `YOU` almost everywhere. Exact sequence accuracy is zero for every examined run. This is a CTC sequence failure, so reporting a phrase-level 98.5% “accuracy” would be false. Face features could not be evaluated because the extractor does not produce them; motion derivative features and attention were not run after the two controlled feature ablations failed to address the core target collapse and the ground-truth glosses/signer identities remained unverified. They remain candidate studies once better labels/splits exist.

The requested validation target **>98.5% is not achieved**. The best genuine reported dev statistic in this pilot is derived `1-WER` 17.06% (WER 82.94%), against unvalidated candidate glosses. No test score or unseen-signer claim is available. The actionable blocker is data/target quality and missing signer metadata, compounded by the current model's constant-output behavior. Further tuning against this dev partition cannot validate unseen-signer performance.

## 8. Integration and conclusion

No root model, source file, dataset, or original checkpoint was modified. For isolated inference, `src/predict.py` accepts a `[T,258]` array using the documented hand+pose layout, resamples to 48 frames, and returns greedy/beam gloss hypotheses. The existing `live_translate.py` expects a phrase classifier, so it cannot load this CTC model directly. A future integration needs a validated sequence vocabulary and gloss-to-English layer, a live temporal buffer matching training, and independent signer-held-out evaluation.

The tested one-layer 258D CNN-BiGRU has a validation-loss and efficiency advantage over the two-layer setting, but it did not reduce dev WER or CER. The Siddiqui sequence adaptation performed worse on this exploratory development set. No model can yet be said to generalize better to unseen signers. The necessary next step is signer metadata or newly consented signers, validated references, duplicate/derivative resolution, and a locked signer-disjoint train/dev/test protocol. Only then should the selected model be retrained and evaluated on a truly untouched test set.
