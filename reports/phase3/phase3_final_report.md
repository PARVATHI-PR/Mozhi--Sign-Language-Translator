# Phase 3 final report — signer-disjoint test set

## Final status: BLOCKED

Phase 2 selection was reused: ISL-CSLTR, closed-set phrase recognition, 487 eligible clips across 100 labels. No signer, session, source-video, or derivative IDs exist for these rows. A genuine train/dev/test split cannot be constructed from this metadata. Split manifests are header-only by design; they are not an empty “passing” split.

## Inputs, vocabulary, and split

Read the Phase 2 final report, selected task, source terms, annotation analysis, sample review, data manifest, and class annotation inventory. The 100 vocabulary candidates are in selected_vocabulary.csv with clip counts; signer count and examples per signer are UNKNOWN and all are NOT_SELECTED pending signer mapping. No classes were selected based on model performance. Phase 1 confusion evidence is too sparse (one clip per class) to justify vocabulary selection.

The 4/1/2 signer arrangement cannot be evaluated because signer IDs are absent. Session/source IDs and derivative lineage are absent too.

| Partition | Signers | Clips | Labels | Status |
|---|---:|---:|---:|---|
| Train | UNKNOWN | 0 assigned | 0 | BLOCKED |
| Development | UNKNOWN | 0 assigned | 0 | BLOCKED |
| Test | UNKNOWN | 0 assigned | 0 | BLOCKED |

No vocabulary reduction solves missing identity metadata. Provider mapping or new consented recordings are necessary.

## Leakage and duplicate audit

All 487 manifest paths exist. SHA-256 detected **5 exact duplicate groups** (byte-identical videos). A dHash screen of first/middle/last frames found **5 near-duplicate candidate pairs** at <=2-bit distance on corresponding sampled frames; these require manual review. Paths are in duplicate_audit.csv.

Some exact duplicates occur under different sentence folders. They must not be independently treated as evidence for two labels. Since no split exists, cross-split leakage cannot be assessed. Signer/session/source/derivative independence is not established. validate_splits.py returns explicit FAIL for split criteria.

The original validator was run twice; after correcting its metadata-presence check to avoid treating empty split rows as a pass, the corrected validator was executed once and produced explicit FAIL for unavailable provenance/split checks. The duplicate procedure was executed repeatedly and each full scan produced the same counts (5 exact groups, 5 candidate pairs). The final corrected run is the evidence in validation_results.csv. Fixed file order, SHA-256 hashes, and fixed temporal sample positions make the duplicate procedure deterministic.

## References and scoring

There are no test examples or gold-reference rows. The gold_reference_provenance.csv and test_case_sheet.csv contain headers only. Fluent ISL review is pending; no glosses were derived from English labels. normalization_and_scoring_spec.md contains a proposed phrase-ID, gloss-WER, and English-WER policy, but it is **NOT LOCKED** without a valid test set and validated references.

## Test contamination

Project documentation says the current phrase checkpoint was trained on this CSLTR corpus with a clip-level split; its historical membership list is unavailable. A new subset from this corpus cannot be assumed unseen by that checkpoint. Phase 1's 30-clip diagnostic sample is not a protected test set.

## Answers to required questions

- **Is the test set genuinely signer-disjoint?** No test set exists.
- **Is there known leakage?** Five exact duplicate groups and five near-duplicate candidates exist. Cross-partition leakage is not assessable because no partitions were assigned.
- **Are test references validated?** No. There are no test clips and signer review is pending.
- **Are classes sufficiently represented?** Unknown by signer; none approved for split selection.
- **Are scoring rules frozen?** No; policy is proposed, not locked.
- **Is the split reproducible?** No split exists; the validator's FAIL result and duplicate counts are repeatable.
- **Is it safe to proceed to Phase 4?** No. First obtain signer/session/source mapping or collect a consented held-out set; resolve duplicates and validate references.

## Acceptance checklist

- [ ] Valid train/dev/test manifests with assignments — blocked.
- [ ] No signer/source leakage — not establishable from available metadata.
- [x] Exact and near-duplicate screens executed — 5 exact groups, 5 candidates.
- [ ] Gold references for test clips — no test clips; signer validation pending.
- [x] Insufficient representation identified — signer support unknown for all 100 candidate classes.
- [ ] Scoring policy frozen — not locked.
- [x] Validation script executes and emits explicit PASS/FAIL — overall FAIL.
- [ ] Locked test set with hashes — unsafe to lock.
- [x] Verification evidence available.

**Phase 3: BLOCKED, not PASS or COMPLETE.** Inventory, media integrity checks, policy draft, and evidence files are complete. The core objective, a verified signer-disjoint test set, cannot be met. Do not start Phase 4 or model training until the required metadata or new consented signer data is available.
