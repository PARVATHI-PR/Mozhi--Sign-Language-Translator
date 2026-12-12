# Phase 2 final report — audit and choose the data

## 1. Executive summary

**Decision: SELECTED WITH LIMITATIONS — ISL-CSLTR for Task B, closed-set phrase recognition.** The sentence details workbook references 492 local clips. The generated manifest selects 487 clips across 100 labels with stable IDs; five workbook-referenced clips in the unmatched-label class are held out until its label mapping is resolved. Keep the 195 other videos found inside sentence folders out of training until their intended annotation is established. Mendeley lists CC BY 4.0, but confirm the KaggleHub cache is the same release and retain attribution; review any additional participant/third-party rights before public redistribution.

Do not call the current system a continuous translator. Initial input is a complete video clip corresponding to one known phrase; output is one supported phrase label or an uncertainty response. The local gloss CSV contains 100 matched sentence sequences, but no trusted gloss boundaries and no signer language validation. CTC may be investigated only after that review. ISH-NEWS is **HOLD** for video training because the raw videos are copyrighted and the paper does not grant Mozhi processing/training permission. INCLUDE is not selected because its intended task is isolated sign recognition.

## 2. Phase 1 findings relevant to selection

Phase 1 established a current phrase-classification system with 101 class folders, 687 videos, a matching checkpoint/label order, and 10/30 correct on a limited diagnostic sample. Signer IDs were unknown, and historical model evaluation was not signer-disjoint. Phase 1 checked that all 687 files opened, but did not establish that every video matched its parent folder label. This phase found 195 unindexed files and a likely reason folder membership alone is unsafe: a file named free.MP4 sits in the are you free today directory yet is not listed in the sentence-to-video workbook.

Phase 1’s low accuracy remains separate from this dataset audit: this report does not retrain or change the model.

## 3. Dataset research and local availability

### ISL-CSLTR

Official Mendeley V1 record reports 700 videos, 100 sentences, 7 signers, 18,863 sentence-level frames, and 1,036 word-level images. Local cache contains 687 videos, 101 sentence directories, 18,863 sentence frame images, 1,036 word images, a sentence-to-video workbook, and a sentence/gloss CSV. The workbook has 492 distinct nonblank video references; all 492 resolve locally. The CSV has 101 unique rows; 100 are matched to local sentence labels. The selected manifest has 487 clips after excluding the five clips belonging to the unmatched-label class. The sentence annotation workbook has no signer IDs or explicit train/dev/test splits in inspected fields.

### ISH-NEWS

The 2026 paper reports 4,222 sentence videos from 162 business/sports broadcasts, over 6.5K words, approximately 597 minutes, and four signers. It provides sentence-level English annotation/timestamps/splits and processing scripts; the paper says gloss representation is future work. Raw videos cannot be redistributed and remain the source broadcaster’s intellectual property. No local videos or annotation package were found in Mozhi, and permission for downloading/processing/training on broadcasts was not verified. Status: HOLD.

### INCLUDE

AI4Bharat documents INCLUDE for isolated sign recognition. The metadata card declares CC BY 4.0 and lists 3,816 train, 425 validation, and 1,009 test metadata rows; the card says videos are downloaded separately from Zenodo. Research sources report 263 classes / 4,287 videos, while the current card totals 5,250 rows, so exact media counts require a release-specific Zenodo audit. It is not continuous sentence/gloss data. No INCLUDE media is present locally.

## 4. Dataset inventory

See dataset_audit.csv for the three-dataset comparison and class_annotation_inventory.csv for per-class CSLTR counts and gloss coverage. For the 492 workbook-indexed CSLTR videos, the metadata scan found 25 FPS, 1920×1080, durations 2.04–7.68 seconds (mean 4.23 seconds), and zero files that failed to open. The selected 487-clip, 100-label sample is nonuniform; see the per-class file rather than inferring uniformity. Exact duplicate count is UNKNOWN: five repeated file-size groups were detected, but equal size is not proof of duplicate content and full hashing was not run.

The official description’s 700 video count does not match local 687. In addition, the workbook indexes 492 local video files, leaving 195 present-but-unindexed files. One sentence label remains unmatched between CSV and local folders. These are discrepancies to resolve, not silently “cleaned” counts.

## 5. Annotation analysis

The sentence workbook maps an English sentence to a video path. The separate CSV maps a sentence string to an ordered token string under SIGN GLOSSES. Sentence labels and gloss strings are different outputs. The CSV is a plausible unaligned sequence target, not verified gold gloss. The two Excel frame sheets list 18,863 sentence-frame paths and 1,036 word-image paths; they do not give verified time boundaries for gloss tokens. Thus:

- Phrase classification: available target annotation, after clip mapping review.
- CTC gloss recognition: possible in principle from unaligned sequence targets, but not ready until signer validation and video-to-gloss correspondence review.
- Continuous word-segment recognition: unsupported by the word still-image sheets.
- Open-ended ISL-to-English translation: unsupported by the current phrase labels alone.

## 6. Signer information

The Mendeley record states seven signers and describes native signers plus student volunteers. However, the local video index lacks signer IDs and no explicit split table was found in the inspected local metadata. Filenames and recording styles are insufficient for reliable identity assignments. Therefore every manifest signer is UNKNOWN, and signer-independent evaluation cannot yet be constructed from this local metadata alone.

## 7. Manual inspection

Three representative samples were inspected via frames at the beginning, middle, and end. Contact sheets are in sample_frames/; findings are in sample_review.csv. Two workbook-mapped files clearly show a signer with torso/hands visible in sampled frames, but this is only a visibility and mapping check. A file not indexed by the workbook (free.MP4) sits under a sentence-named folder and has a different recording presentation; it is excluded. No fluent ISL signer reviewed these examples. Therefore gloss and English semantic validation remain PENDING. No exact sign movements or gloss correctness are asserted.

## 8. Dataset comparison and selection

| Dataset | Task match | Video access and annotation | Signer/split | Permission | Decision |
|---|---|---|---|---|---|
| ISL-CSLTR | Strongest match to current closed-set phrase classifier | 492 indexed local clips; English sentence labels; unvalidated sequence gloss CSV; no verified gloss times | 7 claimed; IDs unavailable locally; no explicit split | Mendeley record CC BY 4.0; Kaggle mirror chain/residual rights to check | SELECTED WITH LIMITATIONS |
| ISH-NEWS | Sentence-level translation research; no glosses described | Raw source broadcasts not redistributed; annotation/timestamp package linked | 4 signers reported; not signer-independent | Source copyright retained; Mozhi training permission unresolved | HOLD |
| INCLUDE | Isolated sign recognition only | Videos separate from metadata; split metadata available | Signer split independence unconfirmed | Metadata card CC BY 4.0; inspect Zenodo media terms | Not selected for phrase task |

## 9. License and permission audit

See source_terms_log.md. Publicly viewable/downloadable is not treated as permission to train. ISL-CSLTR has an explicit CC BY 4.0 statement on its Mendeley record; this is the only candidate selected for model training, with attribution and verification of the local mirror/rights notices. ISH-NEWS is held for written source-video processing/training permission. INCLUDE media use waits for verification of Zenodo’s current media terms. No datasets beyond the already cached CSLTR were downloaded, and no contacts were sent.

## 10. Selected task and dataset

- **Task:** closed-set phrase recognition (Task B).
- **Dataset:** ISL-CSLTR, workbook-indexed paths only.
- **Initial output:** phrase label for a known supported phrase, or uncertainty; phrase text is not claimed as generated translation.
- **Gloss/CTC:** postponed pending fluent signer validation of all selected target sequences and mapping.
- **Translation:** postponed until paired sign/gloss-English data and independent references are established.

## 11. Remaining limitations

- 487 selected clips (100 labels), from 492 indexed clips and 687 local videos; 700 documented upstream.
- 195 unindexed videos and five indexed clips in the unmatched-label class excluded; mapping/content must be investigated.
- 101 sentence/gloss CSV rows, but only 100 labels match; one spelling/mapping issue.
- Signer IDs, demographics per clip, and official splits are absent from local index.
- Low sample counts/class; not enough to establish general signer performance.
- English label and gloss meaning have not been reviewed by fluent signers.
- No verified per-gloss temporal boundaries.
- Exact duplicates not determined.
- Kaggle cache identity versus Mendeley V1 not checksum-verified.

## 12. Custom recording need

The existing source is adequate for a bounded phrase pipeline baseline if its terms/mapping are confirmed. A small consented collection is recommended for any meaningful signer-held-out live demo and is necessary if the local signer mapping cannot be recovered. custom_dataset_plan.md proposes 10–20 signer-validated phrases, five signers, five repetitions each, consent/retention safeguards, and person-disjoint splits. No recording was made.

## 13. Recommendations for Phase 3

1. Obtain/confirm a signer-ID mapping from corpus maintainers or record a consented test set; do not infer IDs from filename patterns.
2. Have fluent ISL signers validate phrase-to-video mapping and the 100 gloss sequences intended for a small pilot.
3. Clarify the 195 unindexed videos and the one unmatched sentence before deciding if they can join the selected corpus.
4. Confirm the local Kaggle cache is the Mendeley V1 and preserve CC BY attribution.
5. Lock 3/1/1 signer splits only after signer IDs are reliable; otherwise use consented recordings for signer-disjoint evaluation.
6. Continue only the selected Task B baseline in the next phase. Do not start a CTC or translation claim from this audit alone.

## Acceptance status

- [x] Three datasets researched; official sources cited.
- [x] Local CSLTR videos and annotation files inspected.
- [x] Actual counts and important upstream/local discrepancies documented.
- [x] Sentence, word-image, and gloss-sequence evidence distinguished.
- [x] Signer IDs established as UNKNOWN locally.
- [x] Three sample clips inspected; language validation explicitly pending.
- [x] Usage conditions reviewed; unresolved permissions marked HOLD.
- [x] One initial task and dataset selected.
- [x] Stable IDs, labels, source, signer status, split status, and permission status present in data_manifest.csv.
- [x] No unsupported CTC/translation claims; limitations recorded.

Phase 2 is complete for choosing a bounded dataset/task. Phase 3 must wait for the signer validation, permissions/mirror confirmation, and split metadata actions above.
