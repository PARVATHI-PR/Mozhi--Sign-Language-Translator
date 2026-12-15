# Accuracy results (measured)

All numbers below were produced by the code in this folder. Test sets were
scored once, after model and vocabulary choices were fixed using training clips
only. Splits are clip-stratified; signer identities are unknown, so none of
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
| Improved model (proposed_v2), single model | 31.7% | - | - | 4-fold CV on the 476 training clips (`results/cv/`) |

Improved-model settings compared in training-only CV (`results/cv/`):
default 25.4%, **no mirror / no mixup 31.7%**, smaller model 28.6%. The final
100-phrase ensemble has not been trained or test-scored yet.

## 3. Paper-style small vocabulary: 6 phrases (data/prepared_vocab6)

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
| **Improved model, 5-member ensemble** | **50.0% (6/12)** | 100% | 0.461 |

Training-only 4-fold CV of the improved model on this vocabulary: 82.6%
(`results/vocab6/cv_B.json`). The gap to 50% on test, with only 12 test clips
(one clip = 8.3 points), indicates that the test clips differ from the training
clips (most likely different signers or sessions) and that the estimate is very
noisy.

## 4. What the 99% target would require

The paper's 97.6-100% figures come from the authors' own recordings of a few
phrases, with many videos per phrase. This dataset has about 4-5 training clips
per phrase. No model choice closes that gap; a target of 99% needs more data:
roughly 30 or more recordings per phrase, from several signers, for a fixed
vocabulary, evaluated on signers held out from training.

## Reproduce

```powershell
python preprocessing\make_vocab_subset.py --output data\prepared_vocab6 --n 6
python training\train_v2.py --data data\prepared_vocab6 --cv 4 --seeds 3 --batch-size 16 --epochs 150 --mirror-p 0 --mixup 0
python training\train_v2.py --data data\prepared_vocab6 --seeds 5 --batch-size 16 --epochs 150 --mirror-p 0 --mixup 0 --output checkpoints\proposed_v2_vocab6.pt
python evaluation\evaluate.py --data data\prepared_vocab6 --checkpoint checkpoints\proposed_v2_vocab6.pt --model proposed_v2 --output results\vocab6\proposed_v2_metrics.json
```
