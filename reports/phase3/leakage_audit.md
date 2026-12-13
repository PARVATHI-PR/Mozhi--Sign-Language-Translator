# Leakage audit

## Result: FAIL to establish a safe split

No split assignments were made because all 487 selected manifest rows have signer_id UNKNOWN. Phase 2 also found no recording-session IDs, source-video IDs, or derivative lineage. An empty split cannot be called leakage-free; it is simply not a dataset split.

## Executed checks

- Phase 2 manifest file existence: 487/487 files exist.
- Duplicate clip IDs in empty split manifests: zero.
- Signer overlap: not computable; identities unavailable.
- Session/source/derivative overlap: not computable; metadata unavailable.
- Exact duplicate check: SHA-256 on all 487 selected clips found 5 groups with byte-identical video files. These groups must be deduplicated or grouped into one partition after provider/session mapping. Full paths and group rows are in duplicate_audit.csv.
- Near duplicate check: sampled first/middle/last-frame dHash signatures found 5 candidate pairs at maximum Hamming distance <=2 per corresponding sampled frame. These are candidates only; visual human adjudication is required. See duplicate_audit.csv.
- Class coverage: no selected class currently has train/dev/test support because no split was assigned.
- Repeated execution: the validator was run twice. Compare validation_results.csv and duplicate_audit.csv for reproducible results; both runs use deterministic file ordering and deterministic hashing/frame sample positions.

## Consequence

Do not use a random clip split as a substitute. Ask dataset maintainers for per-clip signer/session/source mapping, or collect a consented test set from new signers and reserve those signers before training. Existing root phrase checkpoint has already trained on this corpus using a clip-level split (per project report); any test drawn from this corpus is contaminated for evaluating that checkpoint unless its training membership can be established and excluded. The historical 30-clip diagnostic sample is not a protected test set.
