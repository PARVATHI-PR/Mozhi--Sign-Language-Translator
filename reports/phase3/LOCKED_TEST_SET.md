# Test set lock status

**NOT LOCKED — Phase 3 BLOCKED.**

No train/dev/test split is assigned. All 487 eligible source clips have unknown signer identity, no session/source-video IDs, and unresolved derivative relationships. The selected 100-class vocabulary has candidate counts but no signer counts. Five exact duplicate groups and five near-duplicate candidate pairs were found. Gold gloss and English references remain unvalidated by a fluent ISL signer.

The scoring policy in normalization_and_scoring_spec.md is proposed, not locked. No file hashes are provided for a test lock because no valid test manifests exist. The manifest files under this folder contain only headers and must not be treated as a locked test set.

Existing phrase model contamination: the saved model was trained on this corpus with a clip-level holdout according to project documentation. Without historical train/validation membership, this corpus cannot provide an independent test set for that checkpoint.

To lock a future test set: obtain authoritative signer/session/source metadata and training membership, or record new clips from held-out consenting signers; validate references with fluent ISL signers; resolve exact/near duplicates; assign whole signers/sessions/sources to one partition; then hash and freeze manifests.
