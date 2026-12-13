# Initial pipeline audit

## Phase status dependency

Phase 3 is NOT LOCKED and is documented BLOCKED. Its train/dev/test manifests have headers only. The Phase 2 manifest is reused as an unassigned source inventory, not misrepresented as a locked split. This Phase 4 work can audit source/preprocessing behavior but cannot establish split integrity or test-set generalization.

## Existing architecture and paths

- Dataset path: cached ISL-CSLTR.
- Root feature code: isl_model.py.
- Training: train_model.py imports the shared feature module; SentenceGRU input has 258 channels and 48 time steps.
- Live: live_translate.py imports frame_features and builds rolling 48-frame input; camera index 0 was unavailable in Phase 1.
- Root class map: artifacts/labels.json; checkpoint also embeds ordered classes. They matched in the previous audit.
- CTC experiment: kd_mslrt_experiment/prepare_data.py pads 258 features by 18 zeros to satisfy a 276-channel interface. This adapter is experimental only.
- Existing cache: no .npy/.npz feature cache was found before this audit. Checkpoint exists at artifacts/isl_gru.pt.

## Actual preprocessing

Each offline video is decoded by OpenCV, sampled by rounded stride to approximate 12 FPS, resized to 640x360, converted BGR to RGB, processed by MediaPipe VIDEO hand/pose tasks, and linearly resampled over the entire clip to 48 frames. Live processing uses the same frame_features function and resize/color conversion but samples by wall clock at 12 FPS and feeds the latest 48 frames; it does not resample a complete clip.

frame_features fills 258 float32 channels: two detected hand slots, each 21×(x,y,z)=63; then 33 pose landmarks × (x,y,z,visibility)=132. Missing slots remain zero. Coordinates are MediaPipe normalized image coordinates and z; there is no body-relative centering/scaling. Handedness output is not read; slots are detection order, not guaranteed left/right channels. Pose visibility is included with no explicit thresholding/masking.

## Bugs/risks and preservation decision

1. **Confirmed semantic ordering risk:** hand handedness is ignored, so first/second 63-channel hand blocks are detector order. Existing checkpoint was trained against this behavior. Changing order without retraining/revalidation may break its feature semantics; source code was preserved.
2. **Confirmed temporal mismatch:** offline full-clip interpolation vs live sliding 48 samples differs.
3. **Tracker continuity:** one VIDEO-mode tracker is reused across offline clips; timestamps jump by two seconds, but tracker is not explicitly reset. State isolation is unverified.
4. **Zero fill ambiguity:** absent hand and absent pose are zeros with no mask; an actual near-origin point can share zero values.
5. **CTC mismatch:** only the experimental preparation appends 18 zeros; root model uses 258. No 276 meaningful feature definition was found.
6. **No locked Phase 3 split:** all feature rows remain UNASSIGNED_PHASE3; no split leakage claim is possible.

No existing source code or checkpoint was modified. Audit features use a new versioned cache.
