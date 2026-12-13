# Phase 3 verification report

## Environment and inputs

Project venv: Python 3.12.10, Windows 11, OpenCV 5.0.0. Inputs were the Phase 2 data manifest (487 clips), class annotation inventory, task and annotation reports, and existing model reports. No training, model changes, data edits, or downloads were performed.

## Executed checks

| Check | Expected | Actual | Status | Evidence |
|---|---|---|---|---|
| Manifest integrity | Existing files, unique IDs, populated labels | 487/487 exist; 487 unique IDs; no missing labels | PASS | validation_results.csv |
| Signer independence | No signer shared across partitions | 487 signer IDs UNKNOWN; no partitions | FAIL | validation_results.csv |
| Session/source/derivative independence | IDs known and disjoint | IDs unavailable; no partitions | FAIL | leakage_audit.md |
| Exact duplicate detection | Scan actual media | SHA-256 found 5 groups | PASS (scan executed; duplicates discovered) | duplicate_audit.csv |
| Near duplicate detection | Screen actual media | 5 candidate pairs; human review pending | PARTIAL | duplicate_audit.csv |
| Class coverage | Support across partitions | No assigned clips; signer coverage unknown | FAIL | split_summary.csv |
| Test references | Provenance per test clip | Zero test clips; validation pending | BLOCKED | gold_reference_provenance.csv |
| Test protection | Test unseen by checkpoint | Existing checkpoint previously trained on same corpus using clip split; membership unavailable | FAIL | phase1_final_report.md |
| Reproducibility | Same assignments and outcome twice | No assignment; initial runs and final corrected run show FAIL; duplicate counts 5/5 repeated | PARTIAL | validation_results.csv |
| Test lock | Valid manifests and hashes | Not safe; lock explicitly NOT LOCKED | BLOCKED | LOCKED_TEST_SET.md |

## Inputs and outputs

- Phase 2 manifest: 487 rows; all paths exist.
- Split manifests: header-only, zero clip assignments.
- Exact scan: 487 SHA-256 hashes; 5 byte-identical groups.
- Near-duplicate screen: first/middle/last frame positions; 5 candidate pairs at <=2 dHash bits for every corresponding sampled frame.
- Gold provenance and test cases: no rows because no safe test partition exists.
- Vocabulary candidates: 100 rows; signer counts UNKNOWN; each NOT_SELECTED.
- The corrected validator emits explicit PASS/FAIL and a nonzero exit status for the unmet split criteria. It completed once after the metadata check was corrected; the previous two completed runs used the earlier predicate. Duplicate scan counts were identical across repeated executions.

## Errors and limitations

The blocking failure is missing signer/session/source/derivative metadata. Some exact duplicate groups span different phrase folders, so they could indicate mislabeled content or duplicated source clips. Resolve them before splitting or training. Five near-duplicate candidates need visual adjudication.

No fluent ISL signer validated gloss or English references. The current model has already seen this corpus under a clip-level split; historical sample membership is unavailable. A new subset from this corpus is not a clean test for that checkpoint.

## Phase status

**BLOCKED.** Integrity and duplicate checks ran, but the required signer-disjoint test set does not exist. No Phase 4 or training was started.
