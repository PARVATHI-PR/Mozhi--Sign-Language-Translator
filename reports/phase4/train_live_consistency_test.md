# Offline/live consistency test

The offline video path and live webcam path import the same frame_features implementation. On 10 identical decoded RGB frames, the same dimensions, detector model files, and timestamp sequence were passed through fresh VIDEO-mode detectors twice. Output shape was 10×258; arrays matched exactly (max absolute difference 0.0).

Status: PARTIAL. This is a frame-feature equality check, not proof of full training/live equivalence. Offline temporal preparation resamples an entire clip to 48 frames; live uses a rolling 48-frame window at wall-clock 12 FPS. Camera index 0 failed in Phase 1, so actual live webcam capture remains BLOCKED. No code was refactored because the selected Phase 3 test set is absent and changing hand ordering would alter checkpoint feature semantics.
