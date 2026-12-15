# Research reproduction and controlled comparison report

## Objective and source summary

This project isolates a reproduction of the Sign-to-Text component in Siddiqui, Noor, and Saleem (2024), “Efficient Learning for Hearing-Impaired: Two Way Sign Language Translator Using AI,” DOI [10.22555/pjets.v12i1.1110](https://doi.org/10.22555/pjets.v12i1.1110). The paper describes video keypoint extraction with MediaPipe, NumPy feature arrays, 30-frame sequences, a TensorFlow LSTM, and a 70/30 train/test split. Its Phase 1 model figure gives LSTM widths 64/128/64, Dense 64/32, six outputs. It does not establish that this Phase 1 architecture was the final model. It omits dataset identity/class mapping for the final model, landmark schema, preprocessing details, optimizer, loss, batch size, seed, split grouping, and checkpoint.

## Architecture and methodological status

`models/lstm.py` implements the depicted stacked LSTM widths and Dense layers, taking 30x126 hand values (two 21-point x/y/z sets). The 126D schema, detector-order hand slots, activation functions, optimizer, and remaining executable parameters are implementation choices, not paper facts. The project comparator mirrors the root 48x258 bidirectional GRU classifier in an isolated file. No root file or checkpoint was edited.

## Dataset and experiment

**Training and evaluation were blocked; no new metrics were generated.** Project evidence records Phase 3 train/dev/test manifests as empty and the test set as NOT LOCKED. Signer/session/source metadata is unknown, duplicates are unresolved, and annotation correctness is unverified. The existing 680-sample cache is clip-random, contains candidate glosses not validated by fluent signers, and pads 258 real feature values with 18 zeros. The existing 101-class proposed checkpoint has no historical split membership. It is therefore impossible to establish a shared independent test set or prove test exclusion for that checkpoint.

| Measure | Siddiqui LSTM | Proposed GRU |
|---|---:|---:|
| Dataset / classes / train / test | Not admitted | Not retrained/evaluated |
| Accuracy / macro precision / recall / F1 | Not measured | Not measured |
| Confusion matrix | Not generated | Not generated |
| Training / inference time | Not measured | Not measured |
| WER | Not applicable to phrase classification | Not applicable to phrase classification |

## Published-paper comparison

| Metric | Published statement | Reproduction |
|---|---:|---|
| Sign-to-Text accuracy | 97.6% | Not measured |
| Text-to-Sign accuracy | 98.0% | Not implemented |
| Overall accuracy | 97.8% | Not measured |
| Sign-to-Text precision | 94.11% | Not measured |
| Text-to-Sign precision | 96.15% | Not implemented |
| Overall precision | 95.13% | Not measured |
| Separate model training summary | 100% test accuracy | Not measured |

These figures are kept separate because the paper does not clearly reconcile the separate 100% summary with its table. No claim of superiority is supportable across unknown datasets and protocols.

## Conclusion and limitations

Whether the proposed system performs better, worse, or similarly is **undetermined**. The LSTM implementation is a documented reproduction scaffold, not a completed performance reproduction. A valid next run needs reviewed labels, reliable signer/session/source IDs, duplicate resolution, a locked signer-disjoint train/dev/test partition, and a retrained proposed model using the same 70/30 sample partition. The existing checkpoint cannot be fairly scored on a newly created test split without its historical membership. Refer to `reports/phase3/LOCKED_TEST_SET.md` and `reports/phase5/pretraining_audit.md` in the parent project for the blocking evidence.
