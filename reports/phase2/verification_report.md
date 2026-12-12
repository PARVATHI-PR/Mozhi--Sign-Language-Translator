# Phase 2 verification report

Verification date: 2026-12-12. This is a separate check of generated Phase 2 artifacts and investigated data. No dataset files, model checkpoints, or locked Phase 1 test files were modified.

## Test environment

Windows 11 build 26200; Python 3.12.10; OpenCV 5.0.0; NumPy 2.5.3. The local dataset cache was read-only during this investigation. Source details and observed outputs are logged in `verification_register.csv`.

## Components tested and outcomes

| Component | Status | Evidence / summary |
|---|---|---|
| CSLTR local inventory and manifest generator | PARTIAL | Executed successfully. Found 687 videos, 492 workbook-indexed paths, 487 selected manifest rows, and 100 selected labels. Excluded five clips from the unmatched-label class and 195 unindexed files. |
| Manifest integrity | PASS | 487 rows, 487 unique stable IDs, 100 labels, no empty labels; signer field is UNKNOWN and split is UNASSIGNED_PHASE3 as required by missing metadata. |
| Video metadata/open checks | PARTIAL | All 492 workbook references resolved and opened; metadata measured at 25 FPS/1920×1080, durations 2.04–7.68 seconds. The five clips associated with the unmatched label are not in the selected manifest. |
| Sample visual review | PARTIAL | Three contact sheets were generated and inspected. Two indexed video mappings look coherent in sampled frames; the non-indexed free clip is excluded. This verifies visibility/engineering correspondence only. |
| Annotation analysis | PASS | Local CSV/XLSX files and image counts were inspected; sentence labels, gloss strings, and word images are distinguished. No per-gloss timestamp boundaries were found in the inspected files. |
| Dataset terms research | PARTIAL | Official dataset pages/paper reviewed. CSLTR Mendeley page lists CC BY 4.0; ISH raw-video rights require HOLD; INCLUDE media-specific terms and CSLTR cache identity remain unverified. |
| Fluent ISL review | BLOCKED | No fluent signer was available. Gloss correctness and English semantic correspondence are explicitly pending, not passed. |

## Test inputs and expected versus actual results

- **Input:** local CSLTR cache, sentence-video workbook, gloss CSV, frame-detail workbooks, and 3 sample videos. **Expected:** reproducible inventory; source references resolve; excluded labels/files are made explicit. **Actual:** inventory succeeded; 492 workbook references resolved, but only 487 clips across 100 labels meet the selected manifest rule. There are 687 local videos total, leaving 195 unindexed clips; the one label mismatch accounts for five additional indexed clips excluded.
- **Input:** `data_manifest.csv`. **Expected:** stable unique IDs, no missing labels, and honest signer/split values. **Actual:** 487 unique IDs; all labels populated; every signer UNKNOWN; every split UNASSIGNED_PHASE3. Integrity passed; this is not yet a train/dev/test dataset.
- **Input:** three frame contact sheets. **Expected:** inspect video visibility and source-label correspondence without making linguistic claims. **Actual:** signers and upper body/hands are visible in sampled frames; two workbook mappings are coherent; one non-indexed clip is excluded. Full-clip and language validation remain pending.
- **Input:** official Mendeley, Scientific Reports, AI4Bharat/Hugging Face and Zenodo sources. **Expected:** state license/access facts separately from unresolved permissions. **Actual:** terms log records CSLTR CC BY 4.0, ISH-NEWS raw-video copyright/permission hold, and the need to verify INCLUDE Zenodo media terms.

## Metrics and errors discovered

- Local video files: 687; readable by OpenCV in Phase 1 scan: 687/687.
- Workbook-indexed local videos: 492/492 resolve; zero failed opens in this audit.
- Selected manifest: 487 clips, 100 labels, 487 unique IDs.
- Sentence frame images: 18,863; word frame images: 1,036.
- Mismatch: local folder/gloss/metadata counts do not reconcile to the official 700-video/100-sentence description. Specifically 195 videos lack a workbook reference and five indexed clips belong to one unmatched label. Exact duplicates remain UNKNOWN; repeated file sizes were not treated as duplicate proof.
- Language error review is blocked: no signer validated glosses, video-to-gloss meaning, or English sentence correctness.
- Permission status is not universally PASS: ISH is HOLD; INCLUDE media terms need direct confirmation; CSLTR Kaggle mirror identity and residual rights need confirmation.

## Screenshots / sample outputs

Contact sheets: `sample_frames/sample_1.jpg`, `sample_frames/sample_2.jpg`, `sample_frames/sample_3.jpg`. These show visual samples only and are not language-validation evidence.

## Phase completion decision

**Phase 2 status: COMPLETE for the bounded task/dataset decision, with explicit blockers carried forward.** The original Phase 2 acceptance criteria require language validation either completed or explicitly marked pending; pending is documented in the sample review and annotations report. All three candidate datasets were researched, local CSLTR annotations were inspected, one task and dataset were selected, and the manifest is reproducible and honest about unknown signer/split fields. No model training or Phase 3 work was performed.

Do not interpret COMPLETE as meaning the corpus is ready for signer-independent training or as permission to redistribute videos. Phase 3 split creation must wait for signer metadata or a consented test set; gloss/CTC work must wait for fluent ISL validation; ISH video use remains on HOLD pending rights-holder permission.

## Is the project working as intended at this stage?

The dataset-selection investigation is **PARTIAL**, not fully validated: inventory generation, selected manifest integrity, and the bounded phrase-task decision are evidenced. Mozhi as a general ISL recognizer/translator is **not yet working as intended**: Phase 1 measured 10/30 on its limited fixed phrase sample, signer generalization is unknown, and continuous gloss/English translation are not validated. Evidence is in the Phase 1 final report, this verification report, the manifest, and the linked sample-review records.
