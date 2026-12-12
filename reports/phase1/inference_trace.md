# Inference pipeline trace

## Implemented path

`live_translate.py` loads `artifacts/isl_gru.pt` and `artifacts/labels.json`, constructs `SentenceGRU`, and applies the checkpoint state. The checkpoint's `classes` list equals `labels.json` exactly (101/101 positions), so the currently saved inference mapping has no mismatch.

```text
camera/file video
  -> OpenCV BGR frames
  -> resize to 640x360
  -> BGR-to-RGB
  -> sample at approximately 12 fps
  -> MediaPipe VIDEO mode hand + pose landmarks
  -> 258 float32 values/frame (126 hand + 132 pose)
  -> missing detections remain zero-filled
  -> linear temporal resampling to 48 frames for file clips
     (live path instead uses a rolling deque of 48 sampled frames)
  -> SentenceGRU: LayerNorm(258), 2-layer bidirectional GRU, temporal mean,
     MLP head -> 101 logits
  -> softmax and argmax
  -> output index looked up in labels.json
  -> phrase label displayed; majority smoothing can append the whole phrase
```

## Tensor and preprocessing observations

- Offline `video_sequence` returns `[48, 258]` float32; evaluation batches it as `[1, 48, 258]`.
- The live deque also supplies `[1, 48, 258]` float32.
- Hands contribute two slots of 21 points × `(x,y,z)`; pose contributes 33 points × `(x,y,z,visibility)`.
- Coordinates are copied as MediaPipe normalized landmark values; there is no additional body-relative/scale normalization in `frame_features`.
- Offline sampling uses source FPS and a rounded stride to approximate 12 fps, then interpolates the whole clip to 48 samples. Live uses wall-clock 12 fps and a sliding fixed 48-sample window. These are not identical temporal segmentation procedures.
- Offline clips use a monotonically increasing timestamp offset between clips because VIDEO mode tracks state. The global timestamp persists within the Python process.
- Color handling agrees in code: resize BGR frame then convert to RGB before landmark inference.
- Pose and hand detectors use 0.35 detection/presence/tracking confidence thresholds; absent landmarks are zeros.
- Model output is a whole phrase class. There is no gloss decoder, CTC decoding, or separate English translation model in the live path. The displayed/appended text is the class label itself.
- `live_translate.py` requires an available DirectShow camera at index 0. The probe found none open in this environment, so webcam-vs-file behavior is unmeasured.

## CTC experiment distinction

`existing_baseline_model` consumes `[T,276]` arrays. `kd_mslrt_experiment/prepare_data.py` explicitly pads the project's 258 channels with 18 zeros. This is an experimental adapter, not a verified sensor/landmark mapping. Its JSONL gloss target is derived from the corpus CSV `SIGN GLOSSES` field. Its saved report is not comparable to root phrase-classification accuracy.

## Fixed sample execution

`evaluate_fixed_sample.py` picks the first available video per class, in saved checkpoint label order, for the first 30 classes. It calls the offline feature extractor and the existing checkpoint, without training or changing the model. The evaluation is deterministic across the repeated runs observed here, but it has only one example per class, no known signer IDs, and only 30 of 101 classes.
