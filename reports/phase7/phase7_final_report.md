# Phase 7 — architecture justification

## Final status: BLOCKED; hybrid not justified

The Phase 7 prerequisite gate fails. The repository contains a candidate gloss-sequence CSV, but the available evidence does not establish validated per-clip ISL gloss references. The existing phrase class labels are English whole-sentence labels and cannot be CTC targets. The only CTC feature preparation pads 258 real channels with 18 zeros to reach 276, and the train/dev/test split used in the old pilot is clip-random rather than signer-disjoint. Per the requested stop rule, no Phase 7 training or new model implementation was started.

This is a completed prerequisite decision, not a completed architecture comparison. Phase 7 cannot be marked COMPLETE.

## Repository inspection

| Area | Existing state |
|---|---|
| Root webcam application | `isl_model.py` extracts 258 values per frame and resamples a complete clip to 48 frames. `train_model.py` uses a 2-layer bidirectional GRU with mean pooling for 101-way English phrase classification. `live_translate.py` uses the existing checkpoint contract. No changes were made to this path. |
| CNN + BiGRU + CTC | `existing_baseline_model/model.py` implements two temporal Conv1d layers, a 2-layer bidirectional GRU, and gloss logits for CTC. It defaults to 276 inputs. This is an existing local pilot implementation, not evidence that its data contract is valid. |
| Other temporal models | `kd_mslrt_experiment/models/student.py` implements four Conv1d blocks, max pooling, and a BiLSTM student for distillation. `models/teacher.py` is a local 3D CNN + BiLSTM scaffold. Neither is a clean standalone temporal-CNN or BiGRU comparator for the requested controlled experiment. |
| CTC data/loop | `existing_baseline_model/data.py` expects JSONL feature arrays shaped `[T,276]`. The CTC training loop uses blank ID 0 and concatenated targets. It passes input lengths to CTCLoss, but the model ignores lengths and its bidirectional GRU processes batch padding. Thus variable-length batching is not fully handled end to end. |
| Gloss source | `ISL Corpus sign glosses.csv` contains 101 sentence-to-token-sequence rows. Phase 2 found no fluent-signer validation, no per-clip sequence validation, and no gloss timing. It is a candidate annotation source, not validated ground truth. |
| Splits | Phase 3 train/dev/test manifests have headers only. Signer/session/source IDs are unknown and `LOCKED_TEST_SET.md` says NOT LOCKED. The old CTC pilot instead used a randomized clip split. |
| Feature contract | Root and audit arrays are 258-D: 126 hand coordinates + 132 pose fields. Hand slots are detector order, not stable left/right; missing landmarks are zero-filled; offline whole-clip interpolation differs from live rolling windows. Only three clips have repeatability evidence. |
| 276-D path | `kd_mslrt_experiment/prepare_data.py` explicitly appends 18 zero columns. No source/specification for 18 real channels was found. The earlier CTC scripts/checkpoints used this invalid adapter. |

## Prerequisite gate

| Requirement | Evidence and result |
|---|---|
| Continuous signing with ordered, validated gloss sequences | **Not verified.** Sentence videos are continuous clips, and a CSV supplies ordered candidate gloss strings per sentence. Neither the Phase 2 audit nor later phase reports provides fluent-signer validation, validated clip-to-sequence mapping for all videos, or boundaries. |
| Phrase labels appropriate as CTC targets | **No.** They are English sentence labels for closed-set phrase classification. They must not be converted into gloss sequences. |
| Features valid and consistently documented | **Partial/blocking.** The 258-D layout is documented and three audit clips reproduce exactly. Side semantics, full-corpus coverage, tracker reset, missing-data treatment, and offline/live temporal parity remain unresolved. |
| 258 features compatible with CTC | **Tensor-compatible in principle, not experimentally justified.** The architecture can be configured to accept 258 channels, but that alone does not validate the representation, annotation alignment, or temporal contract. Existing CTC checkpoint weights expect 276 and cannot be reused as a 258-D model. |
| 276 features derived by zero-padding | **Confirmed.** The adapter explicitly appends 18 all-zero values to each 258-D row. This is artificial padding and is not a valid feature definition. |
| Signer-disjoint train/dev/test | **Failed.** Phase 3 manifests contain zero assignments; signer IDs are unavailable; old pilot uses clip-random partitions. |

## Existing experiment results (historical, not valid Phase 7 comparisons)

| Experiment | Reported result | Why it cannot decide the architecture |
|---|---|---|
| CNN + BiGRU + CTC pilot | WER 88.83%; exact sequence 0%; 59 substitutions, 0 insertions, 251 deletions over 98 clips / 349 reference tokens; best dev CTC loss 4.4206 after 10 CPU epochs. | Clip-random split, unvalidated gloss references, 276-D input containing 18 zero pads, no signer-wise results, and no comparable standalone CNN/BiGRU runs. |
| 3D CNN + BiLSTM teacher | 100% WER, all 349 references deleted in the reported teacher diagnostic; best dev CTC loss 4.6172 after 5 CPU epochs. | Same invalid annotation/split/feature contract; short local scaffold run, not an exact paper reproduction. |
| KD student | 100% WER, all-blank greedy output, exact sequence 0%; 5 CPU epochs. | Same invalid conditions; collapse is a failed pilot, not evidence against a properly supported architecture. |
| Root phrase GRU | Phase 1 reports 10/30 on a small one-clip-per-class diagnostic sample. | Different task: 101-way English phrase classification, not gloss sequence recognition. |

No new WER, latency, per-signer, development, or locked-test result was produced in Phase 7. No WER plot or architecture ranking was generated because there is no valid comparison dataset or signer split.

## What must be corrected before resuming

1. Obtain fluent ISL signer/qualified annotator review of the gloss vocabulary and token order. Validate each selected clip's gloss sequence; resolve variants and ambiguous mappings. Document annotator provenance and adjudication. If timing-based segmentation is needed, collect validated boundaries.
2. Obtain reliable signer, session, source-video, and derivative IDs, or collect new consented videos with these fields. Resolve duplicate/near-duplicate lineage, then construct and lock signer-disjoint train/dev/test manifests. Keep the locked test untouched during model selection.
3. Define one versioned input contract. For landmarks, either formally adopt the audited 258 values or document and extract any additional real channels. Remove the 18-zero adapter. Specify frame sampling, temporal sequence lengths, stable hand semantics or an explicit detector-order policy, missing-data masks, and tracker reset.
4. Cache features with source hashes and per-example lengths. Verify the target length fits the CTC input length and account for repeated adjacent target tokens; test blank ID, greedy/prefix decoding, and padded-sequence masking. Ensure the BiGRU does not consume padded tail frames as valid context.
5. Only after gates pass, compare temporal CNN, BiGRU, and CNN + BiGRU + CTC with identical manifests, input features, seeds, optimizer, and training budget. Report dev selection first, then one locked test confirmation; measure WER, exact sequence rate, S/I/D, blank rate, latency, and per-signer outcomes.

## Requested deliverables and status

| Deliverable | Status |
|---|---|
| Updated architecture implementation | Not implemented; blocked by prerequisite gate. |
| Separate training scripts for three architectures | Not created. Existing scripts are not a valid controlled suite. |
| Evaluation scripts and latency/per-signer reports | Existing evaluator covers basic corpus WER and exact sequence rate only; no new evaluation run or signer/latency report. |
| Saved Phase 7 checkpoints and logs | None created. Earlier pilot checkpoints remain in place and are explicitly disqualified for selection. |
| Comparison table and WER plot | Historical table above only; no new comparison/plot because its inputs would be invalid. |
| Final architecture recommendation | Do not select the hybrid. No architecture is justified for continuous gloss recognition by the current evidence. Keep the root phrase classifier separate and do not describe it as continuous translation. |

## Acceptance and completion decision

Hybrid selection criteria (5-point absolute dev WER improvement, signer non-regression, reproducibility, and locked-test confirmation) were not tested. The hybrid therefore **does not pass** and must not be selected. No simpler sequence architecture can be retained as a validated CTC model either, because none has been evaluated under a valid annotation and split contract.

**Phase 7: BLOCKED / NOT COMPLETE.** The stop condition was followed: no CTC training or feature padding was introduced in this phase. Existing root webcam functionality and all prior checkpoints were left unchanged.

## Evidence reviewed

- `reports/phase2/annotation_analysis.md`, `task_selection.md`
- `reports/phase3/LOCKED_TEST_SET.md`, empty split manifests, `phase3_final_report.md`
- `reports/phase4/feature_layout_spec.md`, `feature_dimension_audit.md`, `temporal_processing_audit.md`, `phase4_final_report.md`
- `reports/phase5/pretraining_audit.md`, `phase5_final_report.md`, `verification_report.md`
- `reports/phase6/phase6_error_analysis.md`
- `existing_baseline_model/`, `kd_mslrt_experiment/`, `isl_model.py`, `train_model.py`, `live_translate.py`
