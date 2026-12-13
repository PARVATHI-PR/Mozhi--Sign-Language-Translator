# Phase 4 final report — make data and labels reliable

## 1. Objective and phase dependency

The goal was deterministic, traceable preprocessing without model training. The request says Phase 3 is complete, but repository evidence says NOT LOCKED/BLOCKED. I reused its state honestly and did not create or change split assignments.

## 2. Phase 2/3 inputs reused

Reused Phase 2's ISL-CSLTR closed-set phrase task and 487-clip manifest. Reused Phase 3 reports and empty split-manifest files only to validate the blocked status. All master rows preserve split UNASSIGNED_PHASE3. No Phase 4 test split is claimed.

## 3. Pipeline audit

Root pipeline is isl_model.py -> train_model.py and live_translate.py. Both use the 258-channel shared frame_features function. Root checkpoint expects 258 channels/48 frames and 101 outputs. Live displays the phrase label directly. Experimental CTC preparation pads 18 zeros to reach 276; no meaningful definition exists for those values.

## 4. Master manifest and video decoding

master_manifest.csv contains 487 stable Phase 2 clip IDs, SHA-256 source hashes, original labels/IDs, paths, annotation sources, frame count, duration, FPS and resolution. UNKNOWN values are retained for signer/session/source/derivative and annotation validator. All rows remain unassigned.

Video validation fully decoded all 487 videos: zero failures, zero empty frames. Metadata: 25 FPS and 1920×1080 as reported; duration/frame values in the manifest and video_validation.csv.

## 5. Feature layout and dimensions

feature_layout_spec.md records flat index ranges:
- 0–62: first detected hand, 21×(x,y,z)
- 63–125: second detected hand, 21×(x,y,z)
- 126–257: pose, 33×(x,y,z,visibility)

The total 258 float32 channels is consistent in root code/checkpoint and observed arrays. However, the first two blocks are not stable left/right channels because handedness is ignored. The legacy model may depend on detector ordering. We preserved source and checkpoint rather than silently changing feature semantics.

The 18-zero addition occurs only in the CTC experiment adapter. It is not a legitimate 276-dimensional feature definition. Root path remains 258; CTC artifacts are incompatible with a real 258-channel interface unless their model/data contract is revised in a later authorized phase.

## 6. Feature extraction and temporal handling

Three indexed diagnostic clips, not a test set, were extracted twice into data/features/mediapipe_258_audit_v1. All arrays were 48×258 float32, finite, and exactly equal on repeat. Companion JSON records source hash, feature version, shape, sampling configuration and detection counts.

Offline selects approximately 12 FPS, then linearly interpolates each complete clip to 48 frames. Live samples at wall-clock 12 FPS and predicts from a rolling 48-frame window. This is not equivalent temporal input; no empirical validation can establish it as suitable because Phase 3 has no locked set.

## 7. Missing detections and MediaPipe

Three-clip hand-category rates and pose rates are in missing_landmark_analysis.csv. Pose was detected for all sampled frames in these clips; hand detections varied. This is too small for a dataset-wide or signer-level conclusion. Missing landmarks are zero-filled without a mask.

Offline VIDEO trackers are reused across clips and timestamps are advanced with a two-second gap; there is no explicit reinitialization. State isolation is unverified. Ten identical RGB frames processed through fresh shared frame extractors twice matched exactly, max difference 0. This establishes local repeatability, not tracker reset across unrelated clips or full live path parity.

## 8. Labels and consistency

Executed label validation: 101 ordered labels; checkpoint classes match labels.json; all 487 manifest label IDs map back to original labels. No label ID was changed.

The shared frame-feature function is numerically consistent on identical decoded frames. Full preprocessing is not: offline interpolation versus live rolling-window sampling. Webcam camera was unavailable in the previous probe, so actual live camera capture remains unverified.

## 9. Verification outcome

See verification_report.md and verification_register.csv. PASS: manifest integrity, video decoding, label mapping, three sample feature arrays, same-frame numerical repeatability, and sample feature reproducibility. PARTIAL/FAIL/BLOCKED: stable left/right mapping, 276-channel compatibility, temporal parity, tracker reset, per-signer missing rates, full feature extraction, and split leakage checks.

## 10. Acceptance checklist

- [x] Deterministic source manifest with hashes and stable IDs.
- [x] Full source clip decoding and metadata recorded.
- [x] 258 layout documented from code and output shape.
- [ ] Left/right hand feature blocks consistently assigned — FAIL.
- [x] Pose visibility included and zero-fill documented.
- [x] 18-zero padding identified as experimental and unsupported.
- [x] Sample audit arrays versioned, shaped, finite, and repeatable.
- [x] Label roundtrip and output index mapping verified.
- [ ] Temporal processing shown appropriate/full-path consistent — FAIL.
- [ ] Train/live full preprocessing equivalent — PARTIAL only; webcam unavailable and temporal windows differ.
- [ ] No known split leakage — BLOCKED; no signer/session/source metadata or locked split.
- [x] Repeated extraction stable on three diagnostic clips.
- [ ] Missing rates by signer — BLOCKED; signer IDs unknown.
- [x] Verification evidence produced.

## 11. Final status and recommendations

**Final status: PARTIAL / BLOCKED.** Read-only audit and limited feature tests are complete. Do not proceed to Phase 5 yet.

- Is every feature traceable to its original clip? For the 3 audit arrays, yes; for the complete dataset feature cache, not applicable because it was not extracted.
- Is the layout correct/documented? Dimension and ranges match code; side semantics are not correct/consistent as left/right.
- Are left/right landmarks consistently ordered? No, detector order is used.
- Are missing detections handled? Zero-filled consistently, but ambiguous and unmasked.
- Is 18-zero padding justified? No; it is experimental and unsupported.
- Are labels and output indices consistent? Yes for the existing checkpoint and selected manifest.
- Is temporal processing appropriate? Not established; full-clip and rolling-window inputs differ.
- Do train/live preprocessing match? Shared frame extraction matches for identical frames; end-to-end temporal pipelines do not.
- Can extraction be reproduced? Yes on the three sampled clips; not yet full corpus.
- Is Phase 3 split intact? No split exists to preserve; every row remains unassigned.
- Safe to proceed to Phase 5? No. Resolve Phase 3 metadata/split, make a versioned handedness-aware feature design with compatibility planning, and standardize temporal windows before model comparison.
