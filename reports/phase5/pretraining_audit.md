# Phase 5 pretraining audit

## Decision: STOP — no model training

The pasted Phase 5 request requires stopping if Phase 3 or Phase 4 has critical unresolved failures. The repository's actual phase records do not satisfy the pasted assumption that both phases are complete.

## Phase 3 inputs

- reports/phase3/LOCKED_TEST_SET.md states NOT LOCKED / Phase 3 BLOCKED.
- train_manifest.csv, dev_manifest.csv and test_manifest.csv are header-only; each contains zero rows.
- The source manifest's signer, session, source-video and derivative IDs are unknown.
- No fixed test vocabulary, gold references or scoring lock exists.
- Existing phrase checkpoint was trained on this corpus with clip-level split and historical membership is unavailable.

Result: there is no permissible train/dev/test dataset and no unseen-signer test evaluation.

## Phase 4 inputs

- Master manifest, hashes and full video decode are available for 487 clips.
- Root phrase feature dimension is 258, while the CTC adapter's 276 is zero-padded.
- The feature implementation stores hand detections in detector return order and ignores handedness; left/right semantics are unresolved.
- Offline full-clip interpolation to 48 frames differs from live rolling 48-frame windows.
- Tracker reset between source clips is not established.
- Feature extraction was repeated successfully only on three diagnostic clips; no complete feature cache exists.
- Phase 4 final status is PARTIAL/BLOCKED, not PASS.

Result: features are not fully verified for fair signer-disjoint model comparison.

## Gate execution

Executed with the project Python 3.12.10 using reports/phase5/pretraining_gate.py.

Actual output: Phase 3 locked BLOCKED; train/dev/test nonempty BLOCKED (0/0/0); hand-side semantics BLOCKED; offline/live parity BLOCKED; split integrity BLOCKED. Decision: STOP — DO NOT TRAIN. Script exited 2 as designed.

No model, baseline, optimizer, checkpoint, or test metric was produced. Existing artifacts were not overwritten.
