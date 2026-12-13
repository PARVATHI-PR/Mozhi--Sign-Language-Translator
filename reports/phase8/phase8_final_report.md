# Phase 8 — separate translation stage

## Final status: IMPLEMENTED AS EXPERIMENTAL PHRASE LOOKUP; evaluation blocked

The existing recognition model produces one closed-vocabulary English phrase class label, not an ISL gloss sequence. I implemented a separate deterministic lookup boundary and wired it into the webcam display. The lookup maps the recognized phrase label to its exact stored phrase text. It does not generate English from landmarks, fabricate glosses, or claim open-ended ISL translation.

Translation remains **experimental** because phrase-to-sign semantics have not been validated by a fluent ISL signer or qualified translator. Reference-based evaluation is blocked because there are no validated paired English references and no locked signer-disjoint test set.

## Existing functionality inspected

- `train_model.py` defines `SentenceGRU`, a 2-layer bidirectional GRU that classifies a fixed 48-frame, 258-feature sequence into 101 phrase labels.
- `live_translate.py` extracts webcam landmarks, runs the classifier, stabilizes predictions using a 6-result vote, and previously appended the phrase label directly as text.
- `artifacts/labels.json` contains the ordered 101 phrase vocabulary; those labels are English text.
- The candidate gloss CSV has ordered sentence-level token strings, but Phase 2 says those are not signer-validated, not verified per clip, and lack gloss boundaries. They are not used.
- Phase 3 scoring rules are proposed but not locked; no signer-disjoint test manifest or validated English gold references exist.
- Phase 5 did not train a valid baseline; Phase 6 remains blocked for controlled changes; Phase 7 stopped before new CTC training because its annotation/split/features prerequisites failed.

## Changes implemented

| File | Change |
|---|---|
| `translation/phrase_lookup.py` | New translator module taking only recognized representation and confidence. Known labels yield exact mapped text; unknown outputs and uncertain scores yield explicit unavailable messages. |
| `translation/build_phrase_map.py` | Reproducible builder that copies the model's ordered class IDs/labels into a structured lookup without inventing text. |
| `translation/phrase_map.json` | Generated 101-entry mapping. `english_text` is copied verbatim from `recognized_label`; entries are marked semantically unvalidated/experimental. |
| `translation/evaluate_translation.py` | New independent evaluator for recognition-label text baseline and lookup English, with English WER, exact match, S/D/I, negation omissions, signer groups, abstentions, multiple references, and relative WER change. |
| `translation/README.md` | Documents architecture boundary, vocabulary provenance, examples, evaluation input/normalization, commands, and limitations. |
| `live_translate.py` | Retains existing feature extraction/classifier and vote behavior. Adds separate recognized phrase and experimental English lookup lines, uncertainty/unsupported statuses, and appends only successful lookup results. |

## Evaluation and observed results

The phrase map was generated from `artifacts/labels.json`; builder output confirms **101 entries**. Sample inputs/outputs are documented in `translation/README.md` for a supported phrase, an unsupported label, and a low-confidence result. These examples exercise the interface contract only and are not recognition or translation accuracy results.

No reference-based evaluation was run: the workspace does not contain fluent-signer/translator-validated English references or a locked held-out signer set. Therefore there are no valid Phase 8 English WER, exact-match, per-signer, or meaning-critical error measurements. The implemented evaluator will report both the recognized-label-text baseline and lookup English separately when adjudicated JSONL is supplied. With the current verbatim lookup, outputs are identical for supported confident labels, so it cannot provide a 20% relative WER reduction over the direct phrase-text baseline.

Recognition metrics are also unavailable from a valid signer-disjoint Phase 5 evaluation. Phase 1's 10/30 on a deliberately small diagnostic sample and the README's historical 9.4% clip validation are not treated as translation measurements or as unseen-signer performance.

## Acceptance status

- [x] Recognition output is passed to a separate translation/lookup module.
- [x] Supported closed-vocabulary labels are mapped in a structured artifact.
- [x] Unknown outputs and uncertain confidence are handled explicitly; no generative fallback exists.
- [x] Recognized representation and English lookup are displayed separately.
- [x] Recognition and translation are kept as separate evaluation fields.
- [ ] Validated phrase/gloss-to-English mapping — signer/translator validation unavailable.
- [ ] English WER, sentence exact match, per-signer results, and reviewed negation errors — no validated references/test split.
- [ ] 20% relative WER reduction — cannot be measured and is not expected from an identity lookup.
- [ ] Human semantic validation — not available.

## Limitations and next inputs needed

1. Fluent ISL signer/qualified translator review of supported phrase-label-to-English meanings, with adjudication and provenance.
2. New consented signer-disjoint clips or trustworthy signer/source metadata, validated recognition references, and a locked test set.
3. Adjudicated JSONL pairing each held-out recognized output with one or more valid English references and signer ID.
4. Confidence calibration and abstention threshold selection on development signers before live readiness claims.

## Completion decision

The Phase 8 software boundary and constrained phrase lookup are implemented. The requested validated translation measurement and acceptance criteria are not met. Under the plan, Phase 8 cannot be marked fully COMPLETE until validated references, separate scored results, and human semantic review are available. Current status: **PARTIAL / EXPERIMENTAL; evaluation BLOCKED**.
