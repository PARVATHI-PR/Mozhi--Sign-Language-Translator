# Phase 4 verification report

## Environment and inputs

Python 3.12.10, Windows 11, OpenCV 5.0.0, MediaPipe 0.10.35, NumPy 2.5.3, CPU. Inputs were the 487-row Phase 2 manifest, current source videos, current MediaPipe model files, root checkpoint/labels, and existing code. Phase 3 is NOT LOCKED; all inputs retain UNASSIGNED_PHASE3. No model was trained, and no original checkpoint/source dataset was modified.

## Executed results

1. **Manifest:** PASS on 487 stable unique IDs, source hashes, files, labels, and ID mapping. PARTIAL overall because signer/session/source/split metadata remain unknown.
2. **Video decoding:** PASS: complete decode for 487/487; zero empty frames or failures.
3. **Feature dimensions:** PARTIAL: 258 observed and documented; 276 is only experimental 18-zero padding. Hand feature blocks are detector order, not left/right.
4. **Features:** PASS on three audit clips: 48×258 float32, all finite, arrays exactly equal on repeat.
5. **Labels:** PASS: 101 label strings, checkpoint embedded classes equal labels.json, 487 class ID roundtrips correct.
6. **Temporal:** FAIL for full train/live equivalence: 48-frame output is confirmed offline, but full-clip interpolation differs from live rolling-window sampling.
7. **MediaPipe:** PARTIAL: fixed timestamps and repeat behavior worked for three clips; no tracker reset between source videos; hand side assignment not guaranteed.
8. **Identical frame consistency:** PARTIAL: 10 identical RGB frames through the shared frame extractor twice matched exactly (max delta 0); this does not compare different temporal slicing paths. Actual webcam remains unavailable from Phase 1 probe.
9. **Split integrity:** BLOCKED: Phase 3 has no locked split and signer/source IDs are unknown.
10. **Reproducibility:** PASS for three sampled clips, repeated twice; source hashes/config/shape metadata validated. Full feature cache not extracted.
11. **Missing landmarks:** PARTIAL for three clips only; signer-level values unavailable.

Full individual test outcomes and commands are recorded in verification_register.csv. Scripts are under scripts/.

## Problems found

- Handedness metadata is ignored; two hand blocks follow detector output order.
- Offline complete-clip interpolation and live rolling windows are temporally different.
- Tracker object is reused between clips with time gaps but no explicit reset.
- Experimental CTC path pads 18 zeros; there is no valid feature definition for those channels.
- Phase 3 split metadata remains unavailable.

No implementation source was altered because modifying feature ordering would change the semantics expected by the existing checkpoint, and no locked held-out set exists to verify compatibility safely.

## Status

Phase 4 is **PARTIAL / BLOCKED**. Read-only pipeline evidence is available, but essential acceptance criteria (left/right consistency, full temporal parity, tracker isolation, signer-level missing rates, and split integrity) do not pass.
