# Continuous Indian Sign Language Recognition: Ablation Study

## Summary

This report compares the trained CNN + Bi-GRU + CTC baseline with the trained without-CNN and without-Bi-GRU ablations. It also reports a separate inference-only analysis for removing CTC. The first three experiments were trained for 10 epochs and evaluated on the same prepared train, dev, and test splits. The fourth experiment was not trained: its raw frame predictions came from the original CTC-trained checkpoint, with CTC decoding omitted.

All measured numbers below come from the saved experiment artifacts or the recorded training runs. Explanations about why results changed are interpretations, not additional measurements.

## Methodology

### Original architecture and task

The prepared landmark input has shape `[B, 48, 276]`: batch, frames, and channels. The two 1D convolution blocks operate on the transposed tensor `[B, 276, 48]`. Each block uses a kernel-5 Conv1D, 256 output channels, padding 2, batch normalization, and ReLU. The blocks preserve the 48-frame time dimension and output 256 features per frame.

The two-layer bidirectional GRU reads those frame features in both temporal directions, with 256 hidden units per direction and dropout 0.25. Its output has 512 features per frame. A linear classifier maps each frame to the 168 vocabulary classes (167 gloss tokens plus blank ID 0), producing `[B, 48, 168]` logits.

CTC supplies the training objective that aligns a frame-level output stream with a gloss sequence when frame-to-gloss boundaries are not annotated. At inference, the original greedy CTC decoder removes blank predictions and collapses repeated adjacent tokens.

### Ablation procedure

- **Without CNN:** the 276-dimensional landmarks feed the original Bi-GRU directly; its input size changes to 276. The Bi-GRU, vocabulary classifier, CTC objective, and evaluation method are retained.
- **Without Bi-GRU:** the original CNN blocks feed a linear classifier directly. Each frame’s 256-dimensional CNN feature is mapped to the vocabulary classes. CTC and the same decoder/evaluation method are retained.
- **Without CTC:** no new trained model was produced. The original trained checkpoint was run in inference mode and its raw frame-wise argmax classes were recorded without CTC loss or CTC decoding. No accuracy or WER was calculated for this condition.

The three trained conditions used 10 epochs. Their checkpoints were selected by best dev loss. Test WER and exact sentence accuracy were calculated with the existing evaluation definitions on 98 test clips. Training times are the recorded wall-clock durations.

## Results

| Architecture | Purpose of each component | Removed component | What happens after removal | Main problem | Training performed | Best validation CTC loss | Test WER | Exact sentence accuracy | Training time | Observation and conclusion |
|---|---|---|---|---|---|---:|---:|---:|---:|---|
| **Original:** Conv1D(276→256) + BN/ReLU ×2 → 2-layer Bi-GRU (256 per direction, dropout 0.25) → linear 168-class head → CTC | **CNN:** extracts local temporal patterns from landmark channels. **Bi-GRU:** models sequence context in both directions. **CTC:** learns a sequence alignment from frame predictions to gloss targets without frame-level boundaries; its decoder removes blanks and repeated labels. | None; reference condition | All three components are present. | Performance remains weak on this prepared dataset: 83.09% WER and no exactly correct test sentences. | Yes, 10 epochs | **4.3733867** | **83.09%** | **0/98 (0%)** | **101.4 s** | This is the comparison reference. Its measured WER is lower than the two trained component-removal variants, but exact sentence accuracy is still zero. |
| **Without CNN:** raw 276-channel frames → 2-layer Bi-GRU → linear 168-class head → CTC | **Bi-GRU:** retains bidirectional temporal context. **Linear head:** produces per-frame vocabulary logits. **CTC:** still aligns frame outputs with gloss targets. The CNN’s local feature extraction is absent. | Both Conv1D + BN + ReLU blocks | The Bi-GRU receives the original 276 features directly instead of 256 CNN features. | The recurrent encoder must model raw landmark channels without the CNN’s learned local temporal representation. | Yes, 10 epochs | **4.7004547** | **89.40%** | **0/98 (0%)** | **89.96 s** | Relative to baseline, measured validation CTC loss increased by 0.3271 and WER by 6.30 percentage points. This is consistent with the CNN helping on this setup; the result alone does not establish causation beyond this experiment. |
| **Without Bi-GRU:** Conv1D + BN/ReLU ×2 → linear 168-class head → CTC | **CNN:** retains local temporal feature extraction and produces 256 features per frame. **Linear head:** maps each frame independently to vocabulary logits. **CTC:** still provides the sequence objective and decoder. | Entire two-layer bidirectional GRU | CNN frame features go directly to the classifier; there is no recurrent bidirectional sequence-context layer. | The classifier has no Bi-GRU temporal context for relating features across frames. | Yes, 10 epochs | **12.0937935** | **91.40%** | **0/98 (0%)** | **25.56 s** | This had the highest validation CTC loss and WER among the trained models. WER increased by 8.31 percentage points relative to baseline. The shorter runtime reflects the smaller model, while the measured results are consistent with temporal recurrent context being important here. |
| **Without CTC analysis:** original trained CNN + Bi-GRU + linear head; raw frame-wise argmax only | The **CNN, Bi-GRU, and classifier** are unchanged from the original checkpoint. **No loss or sequence decoder** is applied in this analysis. | CTC loss and CTC decoding are omitted from analysis; no model component was retrained or replaced. | Raw class predictions are kept frame by frame, including blank IDs and repeats. The inspected checkpoint was trained previously with CTC. | There is no learning objective for supervised training under this condition, and raw frame classes are not a gloss sequence prediction method. | **No.** Original checkpoint used for inference only; no weights updated. | **N/A** | **N/A** | **N/A** | **N/A** | 4,508 of 4,704 frames (95.83%) were blank; the other frame predictions were 98 `I` and 98 `YOU`. This describes the original checkpoint’s raw output distribution only; it is not trained accuracy or comparable WER. |

### Detailed measured values

The saved test artifacts for the three trained models each cover 98 sentences and 349 reference gloss tokens:

- **Original:** 135 substitutions, 1 insertion, and 154 deletions; WER `290 / 349 = 0.8309456`.
- **Without CNN:** 59 substitutions, 0 insertions, and 253 deletions; WER `312 / 349 = 0.8939828`.
- **Without Bi-GRU:** 118 substitutions, 14 insertions, and 187 deletions; WER `319 / 349 = 0.9140401`.
- **Without CTC raw analysis:** 4,508 blank frames out of 4,704; the summary records no WER, accuracy, or loss.

The exact sentence accuracy was zero for all three trained models, meaning none of the 98 test gloss sequences matched its reference sequence exactly. The reported `accuracy` field in the evaluator is `1 - WER`; it is not exact sentence accuracy.

## Discussion: component roles and observed changes

### 1D CNN

The CNN applies local temporal filters across neighboring landmark frames and transforms each frame from 276 channels to a learned 256-channel representation. Removing it leaves the Bi-GRU to consume the raw 276-dimensional features. In the measured run, both best dev CTC loss and test WER were worse than baseline. One plausible interpretation is that the CNN’s local temporal feature extraction helps the sequence model. The experiment does not isolate why the result changed beyond the removed component and this training run.

### Bidirectional GRU

The Bi-GRU carries information across the clip in forward and reverse temporal directions, giving the classifier context beyond one frame. Removing it makes the CNN output go directly to a per-frame classifier. The measured validation loss and WER were worse than the baseline, while training time was shorter. This supports the usefulness of temporal context in this setup, though the small dataset and lack of repeated runs limit how broadly the result can be generalized.

### CTC

CTC is not merely a decoder; in the original model it is also the supervised training objective that connects unaligned frame logits to gloss sequences. Without CTC and without introducing another loss, supervised training cannot generate a scalar error signal and gradients for updating the weights. Accordingly, the no-CTC condition is an inference-only inspection of the original checkpoint, not an ablation checkpoint trained without CTC.

The raw framewise argmax stream is dominated by blank because the original checkpoint was trained to use blank as part of CTC alignment. Since the analysis deliberately does not remove blanks or collapse repeated labels, those raw outputs cannot be scored as a gloss sequence with the original WER method. The 95.83% blank-frame fraction is therefore descriptive of these raw checkpoint outputs, not a standalone model-quality metric.

## Dataset and evaluation limitations

- **Size and splits:** 680 prepared clips: 485 train, 97 dev, and 98 test. Test WER is based on 349 reference gloss tokens, and exact accuracy uses 98 test sequences.
- **Labels:** the preparation report and manifests contain 100 distinct sentence labels. These are sentence-class labels, distinct from the 167-token gloss vocabulary (plus blank).
- **Feature construction:** the extractor supplies 258 landmark values per frame. The preparation script appends 18 zero-valued channels to satisfy the model’s 276-channel input shape. Those appended channels provide no measured landmark information.
- **Split design:** clips were split randomly within sentence-label groups using a fixed seed; the split is not signer-independent. The test scores therefore do not establish performance on unseen signers.
- **Annotation granularity:** gloss sequences come from sentence-level annotations matched to sentence labels and are assigned to the clips. There are no frame-level gloss boundaries, which is why CTC is useful for the trained sequence models. The annotations may not capture timing or clip-specific variation.
- **Interpretation scope:** each trained configuration was run for 10 epochs and the report contains the available run results; repeated seeds, uncertainty intervals, or significance tests are not available. The absolute WERs are high and all exact sentence accuracies are zero, so differences should be treated as evidence from this dataset and run setup, not definitive general claims.

## Conclusion

In the measured 10-epoch experiments, the original CNN + Bi-GRU + CTC model performed better on test WER and best validation CTC loss than either trained architecture ablation. Removing the CNN was associated with a 6.30 percentage-point WER increase; removing the Bi-GRU was associated with an 8.31 percentage-point increase and the largest validation-loss increase. Both ablations also had zero exact sentence accuracy, as did the baseline.

The CTC-removal analysis cannot be compared numerically with those trained ablations. Without a replacement objective, it cannot be supervised-trained; its raw blank-heavy predictions come from the original CTC-trained checkpoint and are not accuracy or WER. The small, non-signer-independent dataset, zero-padded input channels, and sentence-level gloss labels all limit conclusions and motivate more representative data and signer-disjoint evaluation before making broader claims.

## Source artifacts inspected

- `existing_baseline_model/model.py`, `model_without_cnn.py`, `model_without_bigru.py`
- `existing_baseline_model/checkpoints/training_metrics.json`, `metrics.json`
- `existing_baseline_model/ablations/without_cnn/checkpoints/training_metrics.json`, `metrics.json`
- `existing_baseline_model/ablations/without_bigru/checkpoints/training_metrics.json`, `metrics.json`
- `existing_baseline_model/ablations/without_ctc_analysis/summary.json`
- `kd_mslrt_experiment/prepare_data.py` and the prepared split manifests
