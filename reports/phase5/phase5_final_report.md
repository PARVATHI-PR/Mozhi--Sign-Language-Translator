# Phase 5 final report

## 1. Objective

Establish simple baselines and unseen-signer performance only after verifying frozen splits and features. The pretraining audit found critical blockers, so the correct Phase 5 action was to stop before training.

## 2. Task and inputs reused

Task remains closed-set phrase classification from Phase 2. Phase 3 is not completed as a locked split: all train/dev/test manifests are empty. Phase 4 is partial/blocked: 258 channels documented, but left/right channel semantics, offline/live temporal parity, tracker isolation, full feature cache, and signer-level missingness are unresolved.

## 3. Results

- Majority baseline: BLOCKED; no training data.
- Statistics baseline: BLOCKED; no valid split and only three audit feature arrays.
- Neural baselines: not run.
- CTC: not applicable; gloss sequences are not validated gold, and 276 inputs are padded zeros.
- Image baseline: not run.
- Development selection: none.
- Held-out signer test: none.
- Reproducibility of training: not applicable; no training occurred.
- Training/test metrics: none. No checkpoints were created.

## 4. Verification

The pretraining gate executed and returned STOP — DO NOT TRAIN (exit code 2), with five blocked prerequisites. See verification_report.md and verification_register.csv. No existing model or checkpoint was modified.

## 5. Acceptance criteria

- [ ] Majority baseline beats/compares on a valid split — blocked.
- [ ] Simple feature baseline executed — blocked.
- [ ] Candidate model training and development metrics — not run by stop rule.
- [ ] Locked unseen-signer test comparison — impossible; no test set.
- [ ] Per-class/per-signer performance — no valid evaluation split.
- [x] Pretraining blockers verified and training correctly stopped.

## 6. Final status

**BLOCKED.** The data manifest has no signer-disjoint train/dev/test split, and Phase 4 feature semantics/temporal consistency remain unresolved. The system therefore has no new evidence that it learns signer-independent ISL recognition patterns. The Phase 1 diagnostic result remains the only recent inference measurement and is not a signer-held-out test result.

## 7. Recommendation before resuming

Return to the blocked prerequisites: obtain reliable signer/session/source metadata or collect a consented held-out signer set; resolve exact and near-duplicate videos; establish valid train/dev/test manifests and references; define a stable left/right feature schema with checkpoint compatibility considered; align offline and live temporal windows; then rerun the pretraining gate. Do not start Phase 6 until Phase 5 baselines can be fairly trained and evaluated.

Answers: dataset learnable signal is unknown; no model was trained to beat a trivial baseline; unseen-signer generalization is unknown; reliable classes/confusions are unknown; signer overfitting cannot be assessed; no new checkpoint exists; acceptance threshold is untested; the phrase task is not ready for a live demo; it is not safe to proceed to Phase 6.
