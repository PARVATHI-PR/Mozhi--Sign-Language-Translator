# Phase 1 final report — reproduce and classify current errors

## 1. Executive summary

The current working implementation is a 101-class whole-phrase classifier, not an open-vocabulary ISL translator. Its saved checkpoint loads, its labels match the checkpoint class order, the cached dataset is accessible, and the pipeline runs on a 30-clip fixed sample. On that deliberately small diagnostic sample it predicted **10/30 correctly (33.3%)**. This is a newly measured, class-balanced one-clip-per-class sample; it is not the historical validation result and should not be interpreted as a reliable generalization estimate. Repeated inference produced identical labels and confidences.

The dataset scan found 101 class directories, 687 videos, no empty classes, no missing class-label matches, and no failures opening videos. Signer IDs were not extracted from folder names or the current manifests. The webcam camera probe failed to open index 0, so live evaluation was unavailable. The saved CTC/KD reports describe a separate task and contain known feature/split limitations.

## 2. Existing implementation status

| Component | Status and evidence |
|---|---|
| Dataset import | `dataset_import.py` calls KaggleHub; KaggleHub is absent in the project venv. Cached dataset exists locally. |
| Dataset path discovery | `isl_model.py::sentence_folders` finds the nested `Videos_Sentence_Level` directory. |
| Preprocessing | Implemented: OpenCV frame sampling/resizing/color conversion; MediaPipe hands and pose; 258 float channels; interpolation to 48 frames offline. |
| Root model | Implemented `SentenceGRU`: LayerNorm, 2-layer bidirectional GRU, temporal mean pooling, MLP to phrase logits. No 1D-CNN or CTC in this root model. |
| Training | Implemented in `train_model.py`; seed 42 and stratified-by-class random clip split, not signer split. Its default output writes to `artifacts`, so a run could overwrite the current model. Not run in this audit. |
| Offline fixed-sample inference | Executed with current checkpoint on 30 clips. |
| Webcam integration | Implemented in `live_translate.py`, but camera index 0 fails to open in this environment. |
| Translation | Not a separate module. The phrase class label itself is shown/appended as English text. It does not generate novel sentence translations. |
| Gloss/CTC experiments | Separate code under `existing_baseline_model` and `kd_mslrt_experiment`; their reports indicate 276-channel interface padding and randomized clip split. |

## 3. Environment status

See [`environment_report.md`](environment_report.md). Current interpreter is Python 3.12.10, PyTorch 2.14.0+cpu, OpenCV 5.0.0, MediaPipe 0.10.35, and NumPy 2.5.3. Imports succeed. KaggleHub is not installed, but the dataset cache is available. No packages were installed or changed.

## 4. Dataset health

See [`dataset_inventory.csv`](dataset_inventory.csv). The local scan observed 101 class directories and 687 videos; all 101 folder labels occur in `labels.json`, none are empty, and all 687 video files opened via OpenCV. No unexpected non-video files were found inside class folders in this scan. This inventory does not establish signer identity, linguistic validity, license terms, duplicate/near-duplicate content, or annotation correctness.

## 5. Model and checkpoint status

`artifacts/isl_gru.pt` exists and loads. It contains 101 classes, sequence length 48, and feature count 258. `artifacts/labels.json` contains 101 labels and exactly matches the checkpoint’s embedded class list. The `.task` model files are present. The checkpoint does not include enough evidence to establish the historical training split or signer-wise performance.

## 6. Training reproduction results

Training was **not rerun**. The existing checkpoint was available, but the historical training/validation manifest and exact checkpoint provenance are not preserved in the current project files; the training script writes to the same `artifacts` output location by default. Avoiding a run that could replace the existing artifact was necessary to preserve the existing model. README reports 9.4% clip validation accuracy across 101 phrase labels, but states the validation clips can share signers with training. The exact old validation result therefore could not be independently reproduced using the currently available split artifacts.

The separate CTC report records 88.83% WER (98 test clips, 349 reference glosses, 167 gloss vocabulary) from a clip-random split, with 258 features padded to 276. KD report records 100% WER and blank output. These are previously reported numbers, not new results and not directly comparable to the phrase classifier.

## 7. Inference reproduction results

The fixed evaluation manifest and predictions are in [`evaluation_manifest.csv`](evaluation_manifest.csv) and [`predictions.csv`](predictions.csv). The deterministic sample consists of one lexicographically first video per class in checkpoint label order, for the first 30 checkpoint labels. Results: **10 correct, 20 incorrect, 30 total; top-1 = 33.3%**. Each class has support 1, so per-class measures are either 0 or 1 and not stable estimates. This sample was selected for coverage, not randomly or signer-disjointly.

The same manifest/checkpoint/preprocessing was executed repeatedly. Final rerun comparison: identical predicted labels for all 30 and maximum confidence delta 0.0. This verifies repeatability on this local CPU setup for this sample; it does not verify cross-machine reproducibility.

## 8. Confusion matrix and per-class performance

The full 101×101 sparse matrix is [`confusion_matrix.csv`](confusion_matrix.csv); classification measures for every class are in [`classification_report.csv`](classification_report.csv). Only the first 30 classes have support; the other 71 are intentionally unsupported in this fixed sample. Because each included class has one sample, the matrix identifies observed substitutions but cannot establish systematic confusing pairs. The 20 observed error rows are captured in [`error_register.csv`](error_register.csv); none has a confirmed root cause.

## Confidence analysis and visual review

Mean maximum-softmax confidence on the 30 clips was 0.223. The highest-confidence observed error was P1-010 (`congratulations` → `hi how are you`) at 0.3334; there were also correct predictions as low as 0.0979 (P1-008). These are raw softmax scores, not calibrated probabilities. The fixed sample is too small to establish confidence calibration or consistently uncertain classes. No representative frames or landmark overlays were saved during this execution; clip-level visual review remains a Phase 1 follow-up, so no claim is made that specific errors arise from visually similar signs.

## 9. Label-mapping verification

The checkpoint class list and inference `labels.json` are exactly equal in all 101 positions. Dataset folder names all match a label entry. The sample manifest uses the checkpoint class order, matching the order created by the training script’s sorted folder names. No current class-index mismatch was found. This does not rule out semantically incorrect source labels or a folder containing mislabeled video.

## 10. Webcam versus video comparison

Not completed: OpenCV DirectShow could not open camera index 0 (`isOpened() == False`). Consequently no webcam recording or live-vs-file comparison exists. Offline file evaluation must not be represented as webcam performance.

## 11. Ranked error analysis

1. **High severity, confirmed:** fixed sample has 20/30 incorrect predictions. Root cause unconfirmed; per-clip landmark/visual review and known signer references are needed.
2. **High severity, confirmed:** historical split is clip-based, not signer-disjoint. It cannot establish unseen-signer generalization.
3. **High severity, confirmed:** webcam unavailable in this environment, so runtime behavior is not measured.
4. **High severity, confirmed:** root model emits English phrase labels only; it has no continuous segmentation or separate translation stage.
5. **Medium/high, confirmed:** offline interpolation to 48 frames differs from the live rolling 48-sample window; the effect has not been isolated.
6. **Medium, confirmed in experimental code/report:** CTC input uses 18 zero padding channels and its reported split is not signer-disjoint.
7. **Unresolved:** signer variation, visual similarity of error pairs, missing/zero landmark rates per clip, and semantic correctness of phrase labels; current test records do not resolve these.

Every error is categorized provisionally in `error_register.csv`. The category is not a confirmed causal diagnosis.

## 12. Confirmed issues versus suspected causes

**Confirmed:** current task is 101-class phrase classification; current checkpoint/labels map consistently; 30-sample result is 10/30; current dataset counts are 101 folders/687 videos; webcam index 0 is unavailable; old validation is clip-level; CTC experiment pads the feature vector; translation is not separately implemented.

**Suspected, not established:** landmark dropout explains particular mistakes; hand ordering or missing face cues causes confusion; signer differences dominate errors; 48-frame windowing is misaligned; the phrase ground truth is linguistically inaccurate. These require representative clip inspection and signer validation.

## 13. Current limitations

- Small diagnostic sample: 30/687 videos, one per class, only 30/101 classes.
- Signer metadata unavailable in the evaluated manifest; no signer-disjoint score.
- No human validation of reference labels or expected gloss sequences.
- No per-clip landmark visualization/error review completed yet.
- Camera unavailable; live behavior and latency not measured.
- Old validation cannot be reconstructed from a saved split manifest.
- No independent English translation evaluation exists.

## 14. Recommended priorities for Phase 2

1. Decide whether the target is a small known-phrase demo or continuous gloss/English translation.
2. Audit signer IDs, class semantics, annotation files, and license/usage terms before changing the training target.
3. Inspect representative correct/error clips and save landmark visualizations; estimate missing-landmark rates and validate labels with fluent ISL signers.
4. Make a signer-disjoint train/dev/test manifest and lock its evaluation policy before training.
5. Keep the current checkpoint safe; future training should write to a new versioned output directory.
6. Resolve webcam access separately and compare file vs saved-camera input using the same preprocessing.

## Acceptance criteria status

- [x] Current Git revision and environment recorded.
- [x] Dataset structure/class counts and checkpoint availability documented.
- [x] Current label mapping checked against checkpoint and folders.
- [x] At least 30 clips evaluated; each prediction tied to a manifest row.
- [x] Confusion matrix, per-class report, error register, and pipeline trace written.
- [x] Same fixed evaluation repeated; labels and confidences identical.
- [x] Missing/unreadable video files reported.
- [ ] Historical 9.4% training result independently reproduced — unavailable old split/configuration evidence; no replacement training performed.
- [ ] Webcam comparison — camera index 0 unavailable.
- [ ] Visual review and signer-level cause attribution — pending signer/reference access.

Phase 1 has a reproducible diagnostic baseline and documented blockers. The unchecked items are evidence limitations, not fabricated results. Do not start Phase 2 model or dataset changes until the outstanding target and data-validation decisions are resolved.
