# MediaPipe validation

Observed implementation uses VIDEO mode for hand (up to two) and pose (one) detectors. Timestamps increase for sampled frames; offline timestamps use source-frame index/FPS and a process-global +2-second gap between clips. The same detector objects are reused across clips and no explicit reset occurs. This does not prove tracker-state independence.

For three fixed indexed diagnostic clips, two extraction runs per clip produced identical arrays. Detection counts:

| Clip ID | Sampled frames | Left categories | Right categories | Pose frames |
|---|---:|---:|---:|---:|
| CSLTR-a09fd43cdd4d | 65 | 34 | 31 | 65 |
| CSLTR-7c2e9d2c7654 | 49 | 12 | 25 | 49 |
| CSLTR-721d158b5a0d | 53 | 22 | 15 | 53 |

These are handedness category counts from detector results, not counts of nonzero feature slots. The feature extractor stores hands in result order and ignores handedness, so consistent left/right storage is FAIL. One same-input 10-frame sequence processed through fresh shared-extractor instances matched exactly (max absolute delta 0); this verifies deterministic local processing for that sample, not global tracker reset.

No signer IDs are available; per-signer detection rates cannot be reported. Only three clips were instrumented for detection stats.
