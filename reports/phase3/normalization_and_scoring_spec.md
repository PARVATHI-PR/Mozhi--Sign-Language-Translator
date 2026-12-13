# Phase 3 scoring specification — proposed, not locked

This policy is written for the selected closed-set phrase-recognition task. It is not yet an evaluation lock because no signer-disjoint split could be created.

## Phrase recognition

- Score exact class-ID equality after the original label string is resolved to its stable class ID.
- Preserve original labels. No lowercase/trim/alias matching during scoring; any display normalization must not affect IDs.
- Report overall micro top-1, per-class support and top-1, and macro-average across signers when signer identities exist.
- Current signer IDs are UNKNOWN, so signer macro metrics are unavailable.

## Gloss recognition

Do not score yet. Candidate glosses have not been validated by fluent ISL signers. Once validated: Unicode NFC normalization; trim and collapse whitespace; split on whitespace; preserve distinctions and negation; no stemming, translation, or synonym merging. Compute corpus WER as (S + D + I) / N with edit counts and sentence exact match. Never present 1 - WER as accuracy.

## English translation

Do not score yet. No test references have been validated. Once available: Unicode NFC normalization, lowercase, tokenize punctuation as separators/remove punctuation tokens, collapse whitespace, split on whitespace; preserve negation/content words; no paraphrase matching. Report English WER separately from recognition.

## Inclusion/exclusion

Report the support of each class and all excluded/disputed clips. Do not score clips with disputed references against a single gold label until adjudicated. Keep the same frozen normalizer across all future runs.

Status: **PROPOSED / NOT LOCKED**. Lock only with a valid held-out test set and validated references.
