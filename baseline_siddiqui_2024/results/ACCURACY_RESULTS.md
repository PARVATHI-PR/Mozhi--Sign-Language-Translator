# Accuracy results (measured)

All numbers below were produced by the code in this folder. Each model was scored
on the test clips once; settings were chosen using training clips only (section 3
notes one exception in the order of events). Splits are clip-stratified; signer identities are unknown, so none of
these numbers demonstrate generalization to new signers.

## 1. Why the earlier comparison showed 0.98% vs 0.49%

`training/train.py` saved the checkpoint with the lowest validation loss. With
about one validation clip per class, the loss rises as soon as the model
becomes confident, so it saved epoch 1 (Siddiqui LSTM) and epoch 3 (proposed
GRU): essentially untrained models. 0.98% = 2/204 and 0.49% = 1/204 clips,
which is chance level for 100 classes. Selection now uses validation accuracy.

## 2. Full vocabulary: 100 phrases (data/prepared_70_30, 476 train / 204 test)

| Model | Accuracy | Top-5 | Macro F1 | How measured |
|---|---:|---:|---:|---|
| Siddiqui LSTM, old checkpoint | 0.98% | - | - | test, 204 clips |
| Proposed GRU, old checkpoint | 0.49% | - | - | test, 204 clips |
| Siddiqui LSTM, fixed selection | 2.45% | 11.3% | 0.017 | test, 204 clips (`results/fixed/`) |
| Proposed GRU, fixed selection | 4.41% | 17.2% | 0.035 | test, 204 clips (`results/fixed/`) |
| Improved model (proposed_v2 GRU), single model | 31.7% | - | - | 4-fold CV on the 476 training clips (`results/cv/`) |
| **MSKA streams, 5-member ensemble** | **47.5% (97/204)** | **69.1%** | **0.471** | test, 204 clips (`results/mska_100_metrics.json`, `checkpoints/mska_100.pt`) |

Improved-model settings compared in training-only CV (`results/cv/`):
default 25.4%, **no mirror / no mixup 31.7%**, smaller model 28.6%.

## 3. Models taken from the literature review (100 phrases)

Papers from the project's review spreadsheet that fit landmark input and phrase
classes were implemented and compared by 4-fold CV on the 476 training clips
(one model per fold, trained on 75% of the training clips):

| Candidate | CV accuracy | Source |
|---|---:|---|
| Improved GRU (previous best) | 31.7% | - |
| GRU + contrastive loss | **36.8%** | SignCL: Ye et al., NeurIPS 2024 |
| MSKA streams | 35.1% | Guan et al., Pattern Recognition 2025; motion channels after SpaMo, Hwang et al., NAACL 2025 |
| MSKA streams + contrastive loss | 34.9% | both |
| Best classical classifier (ridge) | 22.1% | - |

Order of events: MSKA was scored on the test clips when only its own CV had
finished. GRU + SignCL then finished 1.7 points higher in CV, a gap of about 8
clips out of 476, but its final 100-phrase training was interrupted, so it has no
test score. The 47.5% is therefore the first and only test score of MSKA, not the
best of several. It is higher than the CV figure because the final model uses all
training clips and averages five members.

This is accuracy at picking the right phrase out of 100. It is not comparable with
the word error rates in `existing_baseline_model/` and `model_optimization/`
(83-89%, where lower is better).

## 4. Paper-style small vocabulary: 6 phrases (data/prepared_vocab6)

Siddiqui et al. (2024) report results on a small vocabulary (their model figure
has 6 outputs). `preprocessing/make_vocab_subset.py` chose 6 phrases using
**training clips only** (logistic-regression probe recall in repeated CV, with a
limit on how often chosen phrases are confused with each other). It keeps the
same train/test clip membership as the 100-phrase split: 29 train / 12 test.

Phrases: let him take time; my name is xxxxxxxx; do not be stubborn; could you
please talk slower; you need a medicine, take this one; comb your hair.

| Model | Test accuracy (12 clips) | Top-5 | Macro F1 |
|---|---:|---:|---:|
| Siddiqui LSTM (fixed selection) | 33.3% (4/12) | 100% | 0.317 |
| Proposed GRU (fixed selection) | 25.0% (3/12) | 91.7% | 0.222 |
| Improved GRU, 5-member ensemble | 50.0% (6/12) | 100% | 0.461 |
| MSKA streams, 5-member ensemble | 58.3% (7/12) | 91.7% | 0.495 |
| GRU + SignCL, 5-member ensemble | 41.7% (5/12) | 100% | 0.273 |

The last three differ by one clip each, so this table does not rank them.
Training-only 3-fold CV gave MSKA 75.6% and GRU + SignCL 85.9%.

Training-only 4-fold CV of the improved model on this vocabulary: 82.6%
(`results/vocab6/cv_B.json`). The gap to 50% on test, with only 12 test clips
(one clip = 8.3 points), indicates that the test clips differ from the training
clips (most likely different signers or sessions) and that the estimate is very
noisy.

## 5. What the 99% target would require

The paper's 97.6-100% figures come from the authors' own recordings of a few
phrases, with many videos per phrase. This dataset has about 4-5 training clips
per phrase. No model choice closes that gap; a target of 99% needs more data:
roughly 30 or more recordings per phrase, from several signers, for a fixed
vocabulary, evaluated on signers held out from training.

## Reproduce

```powershell
# 100 phrases, 47.5%
python training\train_v2.py --data data\prepared_70_30 --seeds 5 --batch-size 32 --epochs 120 --mirror-p 0 --mixup 0 --arch mska --dim 96 --output checkpoints\mska_100.pt
python evaluation\evaluate.py --data data\prepared_70_30 --checkpoint checkpoints\mska_100.pt --model proposed_v2 --output results\mska_100_metrics.json

# 6 phrases
python preprocessing\make_vocab_subset.py --output data\prepared_vocab6 --n 6
python training\train_v2.py --data data\prepared_vocab6 --cv 4 --seeds 3 --batch-size 16 --epochs 150 --mirror-p 0 --mixup 0
python training\train_v2.py --data data\prepared_vocab6 --seeds 5 --batch-size 16 --epochs 150 --mirror-p 0 --mixup 0 --output checkpoints\proposed_v2_vocab6.pt
python evaluation\evaluate.py --data data\prepared_vocab6 --checkpoint checkpoints\proposed_v2_vocab6.pt --model proposed_v2 --output results\vocab6\proposed_v2_metrics.json
```
