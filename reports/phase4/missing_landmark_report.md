# Missing-landmark report

The legacy representation zero-fills missing landmark slots and has no separate mask channel. Three sample clips were instrumented during extraction. Each had at least one detection for both handedness categories in sampled frames; category detection rates are in missing_landmark_analysis.csv. Pose was detected on every sampled frame in these three clips.

This is not per-signer or per-class dataset-wide missingness analysis. Signer IDs are UNKNOWN and only three clips were instrumented. Missingness inferred from zero values is imperfect because no explicit mask is saved and valid coordinates may include zeros. Do not remove difficult clips based on this sample.

If fuller missingness reporting is needed, instrument a future versioned extractor with explicit detection masks and rerun across all clips. Keep it separate from the current 258-channel checkpoint input.
