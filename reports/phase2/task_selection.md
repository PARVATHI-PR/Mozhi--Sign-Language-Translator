# Mozhi task selection

## Task comparison

| Criterion | Isolated sign | Closed-set phrase | Continuous gloss | English translation |
|---|---|---|---|---|
| Input | One individual sign | Whole clip containing one known phrase | Continuous signing stream | Continuous signing video |
| Output | One sign label | One phrase label | Ordered gloss tokens | English sentence |
| Annotation needs | Isolated sign label | Video-to-phrase label | Ordered gloss sequence; aligned times helpful but not required by CTC | Paired video-English references; glosses help diagnosis |
| Temporal modeling | Limited/short motion | Useful | Essential | Essential |
| Dataset fit here | INCLUDE, if chosen | ISL-CSLTR local workbook indexed clips | CSLTR gloss CSV is a candidate but not signer-validated, no times | ISH-NEWS has English sentence targets but raw video rights unresolved; CSLTR has phrase texts but not open translation |
| Complexity | Lower | Moderate | High | Very high |

## Selected initial task: Task B — closed-set phrase recognition

**Decision: SELECTED WITH LIMITATIONS.** For the initial Mozhi baseline, input one complete clip that is associated with one phrase from a fixed, explicitly supported set; output a predicted phrase ID/text or an uncertainty message. Start with the 100 sentence labels that have both a local phrase folder and gloss CSV row only after manually checking folder/file mapping; the one unmatched label is omitted. The workbook references 492 videos total; the selected manifest contains 487 clips across the 100 mapped labels. Exclude the 195 unindexed files and 5 clips in the unmatched-label class until understood. This aligns with the existing root classifier and auditable English sentence labels, avoids pretending that sentence classification is arbitrary translation, and uses local video covered by a dataset source whose Mendeley record states CC BY 4.0.

**Not selected now:** Continuous CTC is postponed. The CSV provides sequences but no signer validation or temporal gloss boundaries; 100 sentence targets cannot be assumed correct for every variant clip. Word-level media are images, not token video spans. Open-vocabulary English translation is postponed: the current project simply outputs a phrase class and has no separate translation stage.

## Other dataset statuses

- ISH-NEWS: **HOLD** for video training until rights-holder permission is confirmed; English labels/timestamps alone do not make source video available for model training, and the paper says gloss annotation is future work.
- INCLUDE: **REJECTED for this initial phrase task**, not rejected as a dataset. It is a viable future isolated-sign dataset but does not match the selected whole-phrase input/output.

## Questions answered

1. First dataset: ISL-CSLTR, limited to indexed clips.
2. Initial task: closed-set phrase recognition.
3. User output: one supported phrase label with confidence/abstention; do not label it general translation.
4. Necessary annotation: sentence-level phrase labels exist in the local index; mapping needs broader review. Gloss CSV exists but is not yet trusted for CTC.
5. Video usability: Mendeley says CC BY 4.0; local archive is accessible and indexed videos open. Confirm Kaggle copy identity and review residual rights before public redistribution.
6. Signer IDs: unavailable in the manifest; UNKNOWN.
7. Baseline sufficiency: sufficient for a small closed-set pipeline baseline, not a robust signer-independent or conversational system.
8. Limitations: only 492 indexed clips, low repetitions/class, 7 signers claimed but no reliable local ID mapping, annotation inconsistency, and existing model's low score.
9. Extra consented data: needed for reliable signer-disjoint demo evidence and likely needed if aiming beyond phrase classification.
10. Postpone: CTC until gloss adjudication, and English translation until suitable paired data, rights, and signer-reviewed references exist.
