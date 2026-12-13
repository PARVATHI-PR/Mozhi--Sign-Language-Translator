# Experimental phrase-to-English lookup

## Current recognized representation

The webcam model emits one class from `artifacts/labels.json`: a whole English phrase label from the fixed project vocabulary. It does not emit ISL glosses or translate arbitrary continuous signing. Phase 2 found a candidate sentence-to-gloss CSV, but its sequences have not been validated by a fluent ISL signer and are not used by this component.

## Pipeline

`webcam frames -> existing 258-D landmark pipeline -> existing phrase classifier -> recognized phrase label + confidence -> PhraseLookupTranslator -> separate English lookup display`

`phrase_lookup.py` accepts a recognized class label and confidence. It does not accept landmarks or generate text. A known label maps to its stored phrase text verbatim. Unknown labels and low/missing confidence return an explicit unavailable/uncertain result. The default 0.10 minimum confidence matches the old live append gate; it is uncalibrated and is not a reliability guarantee. The webcam additionally requires a stable vote in at least 4 of the last 6 predictions, preserving the existing debounce behavior.

## Mapping provenance and supported vocabulary

`phrase_map.json` contains the 101 class labels copied in order from `artifacts/labels.json`. `english_text` equals `recognized_label` exactly. This is a transparent, closed-vocabulary phrase lookup only. The dataset phrase strings and their sign-to-English semantics have not been independently validated by a fluent signer or translator. Do not describe this map as validated ISL translation.

Rebuild the mapping after changing model labels:

```powershell
.\.venv\Scripts\python.exe translation\build_phrase_map.py
```

To list supported outputs, inspect `phrase_map.json`'s `entries[].recognized_label`.

## Demonstrations

Illustrative function outputs (the recognized label/confidence are inputs; these examples do not represent model accuracy):

```json
{"status":"translated","recognized_representation":"do not worry","english_text":"do not worry","confidence":0.82,"experimental":true}
{"status":"unsupported","recognized_representation":null,"english_text":"English lookup unavailable for unsupported output.","confidence":0.82,"experimental":true}
{"status":"uncertain","recognized_representation":"do not worry","english_text":"English lookup withheld: recognition is uncertain.","confidence":0.05,"experimental":true}
```

Negation is preserved because the mapping is exact text copied from the recognized label; no text-generation or paraphrase stage is used.

## Independent evaluation

`evaluate_translation.py` takes adjudicated JSONL, one sample per line:

```json
{"recognized_label":"do not worry","confidence":0.82,"signer_id":"S01","references":["Do not worry.","Don't worry."]}
```

Use only references validated by a fluent ISL signer/qualified translator and traceable to held-out clips. Multiple English renderings are represented as a `references` array. Normalization follows the Phase 3 proposal: Unicode NFC, lowercase, punctuation treated as token separators, whitespace tokenization; negation and content words are retained. Phase 3's policy remains proposed, not locked. The evaluator reports baseline recognized-label text and lookup-English metrics separately: WER, exact sentence match, substitutions, deletions, insertions, negation omissions, abstention/unsupported counts, and signer groups. It computes the relative WER change against the direct phrase-text baseline. Abstentions are scored as empty output and reported, so they cannot silently improve the score.

Example invocation (no validated reference file currently exists):

```powershell
.\.venv\Scripts\python.exe translation\evaluate_translation.py --references path\to\adjudicated_references.jsonl --output translation\evaluation_report.json
```

The current mapping returns the phrase label itself, so the direct-text baseline and lookup text are identical on supported, confident examples. No 20% relative WER reduction is expected without validated paired references and a different justified mapping. Automated text metrics do not replace human semantic review.

## Limitations

- Not gloss-sequence recognition or open-vocabulary translation.
- No validated sign/gloss-to-English pairs, signer-disjoint evaluation set, or qualified human review are currently available.
- The recognition checkpoint has weak, non-signer-disjoint historical performance; lookup quality cannot exceed recognition correctness.
- Confidence is not calibrated. The existing 0.10 threshold is a legacy interaction gate only.
- Unsupported phrase labels cannot be translated; no fallback generator is used.
