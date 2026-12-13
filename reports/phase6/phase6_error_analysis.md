# Phase 6 — error analysis and targeted changes

## Status: BLOCKED for controlled model changes

This phase records the error evidence that can be extracted from the existing diagnostic run and defines the next controlled investigations. No model or preprocessing change was made: Phase 5 produced no train/dev baseline, and Phase 3/4 still fail the prerequisites for a fair experiment. The linked `codex://threads/...` conversation was not available through the tools in this workspace, so this continuation follows `plan.md` and the phase reports present here.

## Evidence reviewed

- Phase 1 fixed sample: 30 clips, one lexicographically selected clip for each of 30 labels; 10 correct and 20 incorrect (33.3%). This is a diagnostic sample, not a signer-disjoint estimate.
- The error register contains 20 errors. All are provisionally tagged as model errors, with root cause unconfirmed and low diagnostic confidence.
- On these 20 errors, predicted labels `i was stopped by some one` and `i am feeling bored` each occur 3 times; `you are good` and `prepare the bed` each occur twice. Every other predicted label occurs once. With support one per expected label and only 30 classes represented, these are observed output frequencies, not established systematic confusion pairs.
- The mean confidence on the 20 errors is 0.171; the maximum is 0.333 and minimum is 0.052. These are uncalibrated softmax scores and do not identify a safe abstention threshold.
- Phase 4's missing-landmark audit covers only three clips, all from unknown signers. Pose detection was 100% in those sampled frames; overall hand detection was 100%, 75.5%, and 69.8%. It cannot be joined to the 30 Phase 1 errors and cannot support signer or error-cause conclusions.
- Error rows do not include reliable signer identity, camera view, background, or human-validated phrase references. Clip duration is present in predictions, but the sample is too small and uncontrolled to infer duration effects.

## Error taxonomy (current evidence)

| Factor | Finding | Confidence |
|---|---|---|
| Expected/predicted class | 20 substitutions observed; no confirmed recurrent pair. Two predicted labels recur three times each. | Descriptive only |
| Signer | IDs unknown for evaluated clips. | Not assessable |
| Landmark coverage | Audit exists for three other diagnostic clips only; no per-error features. | Not assessable for errors |
| Duration/window | Duration is recorded, but no matched analysis; offline interpolation differs from live rolling windows. | Unresolved pipeline risk |
| Label/reference | Folder labels map to checkpoint labels, but semantic correctness has not been signer-validated. | Mapping confirmed; semantics unresolved |
| Confidence | Error scores are low on average, but confidence is uncalibrated and correct scores can also be low. | Descriptive only |
| Visual/sign similarity | No fluent-signer review or representative overlays completed. | Not assessed |

## Prioritized next investigations

1. **Restore a valid evaluation basis before tuning.** Resolve Phase 3 signer/session/source provenance or collect consented recordings from held-out signers; resolve duplicate lineage, validate phrase references, assign disjoint partitions, and lock manifests. The current corpus cannot be split safely with its available metadata.
2. **Finish the Phase 4 input contract.** Define stable hand-side semantics with checkpoint compatibility explicit; standardize offline/live temporal sampling and confirm tracker reset; version the resulting feature pipeline. Do not silently change the existing checkpoint inputs.
3. **Prepare a review packet for a fluent ISL signer.** Include the 20 error clips, expected phrases, predictions, and selected frame/landmark views. Record whether each reference is valid/ambiguous, the sign is obscured, context is cropped, or the prediction is a genuine model confusion. Keep adjudications distinct from model-change results.
4. **Rebuild Phase 5 baselines on the valid train/dev split.** Run majority and simple feature baselines first, then select one model only on development signers. Preserve the locked test set untouched.
5. **Choose one Phase 6 ablation from diagnosed causes.** Candidate changes from the plan include missing-data masks, hand-order correction, temporal window length, or augmentation. State the expected cause and metric before the run; report by class and signer. Do not pick among changes using the locked test set.

## Change and acceptance decision

No targeted change was run, so there is no before/after comparison and no basis to claim improvement. The Phase 6 acceptance test is **not met**. Continue to hold model changes until valid Phase 5 development/test evidence and the Phase 4 input contract exist. If the linked conversation contains additional concrete Phase 6 instructions, they are not represented in the workspace and should be pasted here for incorporation.

## Evidence sources

- `reports/phase1/predictions.csv`, `error_register.csv`, `phase1_final_report.md`
- `reports/phase3/LOCKED_TEST_SET.md`, `phase3_final_report.md`
- `reports/phase4/missing_landmark_analysis.csv`, `temporal_processing_audit.md`, `phase4_final_report.md`
- `reports/phase5/phase5_final_report.md`, `pretraining_audit.md`, `verification_report.md`
- `plan.md`, Phase 6 acceptance criteria
