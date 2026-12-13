# Phase 5 training strategy

## Selected task

Reuse Phase 2's closed-set phrase classification task. Do not use CTC: Phase 2 did not validate gloss sequences as gold, and the current 276-channel interface pads 18 zeros without a meaningful feature definition. English sentence labels are not CTC targets.

## Candidate model sequence after gate passes

1. Majority class using training split only.
2. Temporal feature-statistics plus linear classifier (mean/std over time).
3. Small MLP on the same statistics.
4. Small temporal CNN or GRU on the versioned sequence features.

Keep class map, feature version, manifests, optimization budget, and scoring fixed. Select checkpoints only with development signers. Report per-class and per-signer performance. Compare raw-frame input only in a later, time-permitting experiment.

## Current decision

Do not implement or train these candidates now. Required train/dev/test manifests are empty; the Phase 3 test set is unlocked. Phase 4 left/right hand order and full temporal parity are unresolved. Training now would create a clip-random score with known leakage/feature risks and would not answer signer generalization.

No CTC or image baseline is applicable to this blocked run.
