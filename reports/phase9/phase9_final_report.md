# Phase 9 — webcam integration and demo readiness

## Status: PARTIAL IMPLEMENTATION; NOT DEMO-READY

The existing webcam application was upgraded around the existing checkpoint. It now validates model/label contracts, offers Start/Stop/Clear/Exit controls, reports landmark and recognition states, stabilizes candidate outputs, withholds English output until matching confidence calibration is available, profiles runtime stages, and supports explicitly consented metadata-only CSV logging. No webcam or consented signer session was available in this run, so live latency, live-vs-offline performance, and robustness targets remain unmeasured.

Phase 7 did not select a new model. The application continues to use the legacy phrase GRU checkpoint, clearly identified as a closed-vocabulary phrase model; this is not evidence that Phase 9 prerequisites are complete.

## Existing system inspected

- `isl_model.py::frame_features` produces 258 float32 values per frame: 2 detector-ordered hand blocks plus pose. Missing blocks are zero-filled.
- `train_model.py::SentenceGRU` consumes 48 frames x 258 features and predicts 101 English phrase labels.
- `artifacts/isl_gru.pt` is the existing checkpoint. The app now checks checkpoint sequence length, feature count, class list, and ordered labels before opening camera inference.
- The offline path samples a whole clip and interpolates it to 48 frames. The legacy live path samples at about 12 FPS and uses a rolling 48-frame window. Phase 4 explicitly found these temporal procedures differ and could not validate equivalence.
- Phase 8 lookup returns phrase text copied from the class label. The mapping has not been validated by a fluent ISL signer/translator.
- Phase 1 previously could not open camera index 0. Phase 3 has no locked signer-disjoint test set; Phases 5–7 remain blocked. Phase 8 reference-based translation scoring is unavailable.

## Files changed or added

| File | Purpose |
|---|---|
| `live_translate.py` | Existing model/runtime plus Tk control panel and OpenCV preview; validates checkpoint contract; handles camera, landmarks, warmup, low confidence, model failure, and translation-unavailable states; limits repeated transcript entries. |
| `live_support.py` | Confidence-calibration gate tied to checkpoint SHA-256, feature presence detection, prediction consensus, duplicate suppression, and latency summary helpers. |
| `reports/phase9/confidence_calibration.json` | Explicit NOT_CALIBRATED gate. No threshold is guessed. |
| `tests/test_live_support.py` | Unit tests for calibration gating, landmark state, consensus, duplicate suppression, latency aggregation, and lookup abstention. |
| `README.md` | Run controls, logging consent, and latency output instructions. |
| `reports/phase9/phase9_final_report.md` | Phase status, evidence, and acceptance assessment. |

## Runtime behavior

- Reuses existing 640x360 RGB MediaPipe input and 48x258 model input at approximately 12 sampled frames per second. It does not modify the root classifier or checkpoint.
- Loads the model once and checks its dimensions and class ordering against `labels.json`.
- Shows a control panel with Start/Stop recognition, Clear/Reset, optional Clear log, and Exit. The preview is a separate OpenCV window.
- Clears the temporal buffer when recognition stops or no hands/body landmarks are available. It reports incomplete pose/hand detection and waits for a full 48-frame window.
- Uses the existing six-prediction consensus (four matching labels) only to display a stable **candidate**. Consensus is not treated as calibrated confidence.
- Reads a confidence threshold only from a calibration record marked CALIBRATED, with development signers disjoint, OOV examples evaluated, and a checkpoint hash match. The checked-in record is NOT_CALIBRATED, so current predictions remain candidates and translation is withheld.
- Does not claim OOV detection. The classifier always returns a known class; this must be evaluated with consented unsupported examples before an OOV/abstention claim.
- Prevents repeated phrase emission within a session; Clear/Reset starts a fresh output session.
- Prediction logging is disabled by default and requires both `--log-csv PATH` and `--consent-to-log`, followed by an in-app consent prompt. It stores UTC time, predicted label, raw score, stability state, and timings; it does not save images or video. Clear log and Exit are available.

## Tests and measurements

Executed locally with the project virtual environment:

- `python -m unittest tests.test_live_support -v`: **7 tests passed** (landmark state, stabilizer consensus, duplicate emission, confidence calibration and checkpoint binding, latency aggregation, and lookup uncertainty/unsupported handling).
- `python -m py_compile live_translate.py live_support.py translation/phrase_lookup.py translation/evaluate_translation.py`: passed.
- `python live_translate.py --help`: passed; documents camera and opt-in log arguments.
- The Phase 8 phrase lookup sample demonstration was run in the previous phase; it is not a webcam or recognition accuracy test.

No actual webcam session was run, because the previous camera probe failed and this environment has no consented signing sample. Consequently the Phase 9 report contains no measured mean/p95 latency, no end-to-end timing report, and no offline-vs-live comparison. The application writes component and total latency summaries after a real run to `reports/phase9/last_run_latency.json`; do not report targets as met until that file contains measured samples from the target computer.

No robustness trials were run for signer, lighting, distance, angle, background, speed, occlusion, non-signing periods, confusing pairs, or unsupported signs. Those conditions require a working camera and consented participants. No recording is stored by the implementation.

## Acceptance checklist

- [x] Existing 48x258 phrase GRU and label mapping preserved and checked at startup.
- [x] Start/Stop, Clear/Reset, Exit, camera-open/read error, no-landmark, warmup, partial-landmark, inference-error, low-confidence, and translation-unavailable states implemented.
- [x] Stability vote and duplicate-output suppression implemented.
- [x] Optional privacy-conscious logging requires explicit consent; no video is recorded.
- [x] Component and total latency profiling implemented.
- [ ] Identical validated offline/live temporal behavior — Phase 4 documented a mismatch; not resolved.
- [ ] Calibrated confidence/OOV threshold — no valid development/OOV set; deliberately withheld.
- [ ] Live end-to-end p95 under 500 ms — not measured.
- [ ] Live recognition within 10 pp of comparable offline performance — no valid signer-disjoint offline metric or live sample.
- [ ] Normal operation stability and camera failure tested on target machine — UI helper tests passed; physical camera session unavailable.
- [ ] Robustness and human validation across signers/conditions — not run.

## Known limitations and required follow-up

1. Restore Phase 3/5 prerequisites: signer-disjoint manifests, validated references, and selected model evaluation.
2. Resolve Phase 4 temporal parity, landmark semantics, and feature extraction concerns before claiming live/offline comparability.
3. Calibrate confidence and OOV rejection on development signers and bind the resulting threshold to the exact checkpoint hash.
4. Have a fluent ISL signer/qualified translator validate phrase semantics; current phrase lookup is experimental identity text.
5. Run the app on the target computer and collect latency summaries, comparable consented offline/live predictions, and robustness checklist results without retaining video.

**Phase 9 cannot be marked COMPLETE.** The code-side integration is implemented, but key evaluation gates and physical demo-readiness targets are unverified or blocked.
