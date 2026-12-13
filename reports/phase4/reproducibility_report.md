# Feature reproducibility report

Three selected clips were each extracted twice from the same source files using the same detector models, resize, frame stride, and 48-frame resampler. All three arrays matched exactly with numpy.array_equal; all had shape 48×258, dtype float32, and finite values. An additional 10 identical RGB frames through fresh shared-extractor detector instances also matched exactly, maximum absolute difference 0.0.

Run configuration: existing MediaPipe Tasks models; VIDEO mode; input 640×360 RGB; target sample rate 12 FPS; output 48 frames; feature version mediapipe_258_audit_v1; CPU.

Limitations: only three clips and 10 direct frames were repeated. No full-cache deterministic extraction was run. The detector tracker is not explicitly reset between offline clips. Saved audit cache metadata records source SHA-256 and configuration.
