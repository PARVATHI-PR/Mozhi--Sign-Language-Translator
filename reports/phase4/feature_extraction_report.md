# Feature extraction sample report

Three fixed indexed clips from three labels were extracted twice with the existing code. Outputs were stored outside reports at data/features/mediapipe_258_audit_v1/<clip_id>.npy with companion JSON metadata. The cache is explicitly an audit version, not a production cache.

All outputs: shape 48×258, float32, finite, and repeat-exact. Detection counts and paths are in feature_extraction_sample.csv. Frame feature shape is consistent with the code declaration. Handedness categories were counted, but stored hand feature slots remain detector order.

The sample was chosen for pipeline diagnostics, not model evaluation. It does not include a verified signer-disjoint split, and no recognition accuracy is claimed. Full manifest feature extraction was not run.
