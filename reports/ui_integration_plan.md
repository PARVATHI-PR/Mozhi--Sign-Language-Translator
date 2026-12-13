# Mozhi Lovable UI integration plan

## Inspection result

### Existing ISL application

- The workspace is a Python desktop application; it contains no React/Vite/HTML frontend, no frontend package manifest, and no HTTP API.
- `live_translate.py` owns camera capture and UI, runs MediaPipe Tasks locally, and calls the classifier in-process.
- `isl_model.py` extracts 258 float32 values per frame; the current `SentenceGRU` consumes 48 x 258 and predicts one of 101 English phrase labels.
- `artifacts/isl_gru.pt` is the current legacy checkpoint. Phase 7 did not select a new sequence model.
- Phase 9 added a Tk control panel and OpenCV preview. Confidence is deliberately uncalibrated, so predictions are candidates and English output is withheld. Phase 4 found live rolling-window timing differs from offline full-clip resampling.
- Phase 8 phrase lookup copies a phrase label verbatim. It is experimental and has not received fluent-signer/translator review.
- The existing project has no browser-to-backend communication path. The browser cannot import or call the in-process Python model directly.
- Learning/practice content is not present as verified sign media. Do not add fabricated gesture descriptions or images.

### Lovable reference repository

- User-supplied URL: `https://github.com/PARVATHI-PR/mozhi-frontend`.
- GitHub page and raw/API URLs were inaccessible through the configured web reader.
- A noninteractive Git fetch required authentication and returned `Cannot prompt because user interactivity has been disabled`; no Lovable source files were retrieved.
- Therefore its framework, exact component tree, assets, fonts, routes, and dependencies are not yet inspected. The written brief supplies colors and page requirements but is not a substitute for the repository when close visual reproduction is expected.

## Proposed implementation after the reference source is available

1. Inspect the full Lovable source, package scripts, assets, routes, reusable components, and responsive styles; map its actual files to the required Home, Learn, Live Recognition, Practice, and About pages.
2. Preserve the Python model, checkpoint, MediaPipe feature schema, and phrase lookup. Reuse Lovable components and theme rather than rebuilding their design from screenshots or assumptions.
3. Add a small local API adapter only where needed. This is necessary because the existing recognizer runs inside a desktop Python process and has no browser API. The frontend can capture webcam frames with browser media APIs and send frames over a local WebSocket; a Python service can reuse the existing frame extractor/model once per session and return recognition status, candidate label, raw confidence, and translation status. It must not claim calibrated/OOV recognition while Phase 3/5/8 evidence remains blocked.
4. Keep camera permission, media capture, presentation, and navigation in the frontend. Keep MediaPipe, PyTorch inference, label order, uncertainty gates, and phrase lookup in Python. Do not make a JavaScript mock recognizer.
5. Build learning/practice page layouts using explicit placeholders until the user supplies verified sign demonstrations and approved explanations. Practice mock quiz flow must be labeled as sample content, not connected to recognition.
6. Add local setup instructions and separately verify frontend build/navigation, API contract, model loading, webcam access, responsive layout, and existing desktop-app compatibility. Report camera/accuracy checks as blocked if target hardware or consented test signers are unavailable.

## Integration boundary and acceptance risks

- No backend API exists today; adding one is required for a browser frontend to use the actual model. The plan is a minimal local service, not a rewrite of the classifier.
- Existing model predicts fixed English phrase classes, not continuous ISL signs or glosses.
- Confidence calibration, signer-disjoint accuracy, OOV rejection, validated translation, and live/offline parity are unavailable. The UI must expose candidate/experimental/unsupported statuses instead of implying they are solved.
- Authentic learning/practice media require reviewed ISL resources. Until supplied or verified, demonstrations stay clearly marked as placeholders.

## Next dependency

Provide the Lovable frontend source as a ZIP/archive in the workspace, or make the GitHub repository accessible to this session. After that, complete the source inspection and refine this file-to-file mapping before implementation.
