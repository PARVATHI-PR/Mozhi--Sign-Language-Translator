# Dataset research: Mozhi Phase 2

Research date: 2026-12-12. Primary-source information is separated from local measurements and remaining unknowns.

## ISL-CSLTR — selected with limitations for phrase recognition

Mendeley Data Version 1, DOI 10.17632/kcmpdxky7p.1, published 22 January 2021, contributors Elakkiya R and B Natarajan. The record describes a sentence-level ISL corpus intended for recognition/translation research and states 700 videos, 100 spoken-language sentences, 7 signers, 18,863 sentence-level frames, and 1,036 word-level images. It says two signers were native signers associated with Navajeevan in Andhra Pradesh and four student volunteers from SASTRA; the record's signer wording/counts are not perfectly aligned (2 + 4 named groups vs 7 stated signers). Camera described as Canon DSLR; several angles, backgrounds, and lighting conditions. [Official Mendeley record](https://data.mendeley.com/datasets/kcmpdxky7p/1).

**Local evidence.** Cache version folder is present. Actual folder scan: 101 sentence-named directories and 687 video files. The annotation workbook ISL_CSLRT_Corpus details.xlsx has 492 nonblank distinct video references that resolve locally. Thus 195 videos under sentence folders are not represented in that video index. The corpus CSV has 101 unique sentence rows and 100 of the current folder labels are matched; one row/folder mapping remains unmatched. The unified manifest therefore includes 487 clips for 100 labels; it excludes the five indexed clips in the unmatched-label class until the spelling/mapping is resolved. The separate CSV contains a SIGN GLOSSES field for 100 matched sentences and appears to provide ordered, space-separated gloss strings, but no gloss time boundaries. These are source annotations, not validated glosses. The workbook also contains 18,863 sentence-frame paths and 1,036 word-frame image paths in separate files; these are still-image/frame references, not word-level video segments or timestamp boundaries. See annotation_analysis.md and class_annotation_inventory.csv.

**Use and license.** Mendeley record explicitly lists CC BY 4.0. This permits reuse with attribution under the license, subject to third-party rights, privacy/personality rights, and any applicable law; do not infer that attribution resolves every rights issue. Cite the Mendeley DOI and the associated dataset/paper authors. The downloaded KaggleHub copy should be confirmed as the same release; its package/version identity is not cryptographically verified here. No local signer consent/ethics release was found. Therefore this is selected for academic model-training with attribution and rights caveat, not for redistribution of raw videos without a separate review.

**Splits and signer IDs.** No explicit train/validation/test split was found in the local folder layout or inspected metadata sheets. The details workbook is sentence + relative file location; signer IDs are UNKNOWN in the eligible manifest. Some filenames imply different recording styles/people but are not a reliable signer identifier. Paper/record says arranged by signer variants and boundaries, but this local release does not yield a dependable signer map from the files inspected.

**CTC suitability.** The CSV's sentence-level gloss strings are an unaligned transcript candidate, so CTC is technically conceivable without frame-level alignment if each sequence is correct for each video. But this audit did not establish signer-reviewed correctness, exact video-to-gloss correspondence, or cover all local clips; the word images are not temporal boundaries. Do not treat the CSV as validated CTC targets yet. Have fluent ISL signers adjudicate them before sequence training.

## ISH-NEWS — hold for video training; annotations are research material only until rights/access checked

The 2026 Scientific Reports paper by Rina Damdoo, Praveen Kumar, and Rahul Gogoi describes 4,222 sentence videos and over 6.5K words, derived from 162 ISH News Business/Sports broadcast videos (29 business, 133 sports; about 597 minutes). It reports four trained interpreters/signers, controlled backgrounds/lighting, and says evaluation is not signer-independent. The paper describes English sentence annotations/translations and timestamps/splits/preprocessing scripts; it explicitly says intermediate gloss representations are future work. [Paper](https://www.nature.com/articles/s41598-026-60893-0).

The paper says raw videos cannot be redistributed because of copyright; annotation releases, splits, timestamps, and preprocessing scripts are publicly linked. It also states the source broadcasts remain the intellectual property of India Signing Hands Private Limited and that the authors did not redistribute raw video. Public captions/annotations do not establish permission to download/process source video, or permission to train a model on them. The local project cache contains no ISH-NEWS files. No direct processing/training license for the derived annotation package was verified here. **Status: HOLD** for video training until rights holder/provider gives explicit clarification on download, processing, model training, and derived features. Public annotations may be used only within their own terms; no license should be inferred from the paper.

## INCLUDE — isolated sign alternative, not selected for the initial task

The original publication is Sridhar, Ganesan, Kumar, and Khapra, “INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition,” ACM Multimedia 2020, DOI 10.1145/3394171.3413528. AI4Bharat links dataset/video downloads through Zenodo and describes the resource as for education and isolated sign language recognition. The current Hugging Face card declares CC BY 4.0 for its metadata and provides train/validation/test metadata rows (3,816 / 425 / 1,009, total 5,250); videos are downloaded separately from Zenodo. The card warns videos were recorded in Chennai and are not representative of all regional ISL. [AI4Bharat repo](https://github.com/AI4Bharat/INCLUDE), [dataset card](https://huggingface.co/datasets/ai4bharat/INCLUDE), [Zenodo record](https://zenodo.org/records/4010759).

Research literature commonly reports 263 classes and 4,287 video clips, but the current metadata card's row count differs. Verify exact media release/class count from Zenodo before claiming a final count. Signer count and a split's signer independence were not confirmed from the primary pages inspected. The resource is isolated labels/word videos, not continuous multi-gloss sentence streams with aligned boundaries. It may be a later isolated-sign benchmark, but cannot establish sentence-level continuous recognition or translation. No INCLUDE media is present in the project cache.

## Evidence matrix

| Claim | Evidence type | Status |
|---|---|---|
| ISL-CSLTR 700 videos / 100 sentences / 7 signers | Mendeley record | Published description; local archive differs (687 files, 101 label dirs, 492 indexed clips) |
| ISL-CSLTR gloss strings | Local CSV directly inspected | 101 rows; 100 folder-label matches; no signer validation or timestamps |
| ISL-CSLTR license CC BY 4.0 | Mendeley record | Verified at source; local copy identity/version chain not checksum-verified |
| ISH-NEWS raw rights | Paper ethics/data availability | Copyright holder retains raw-video rights; redistribution is barred by authors; processing permission remains unresolved |
| ISH-NEWS gloss annotation | Paper | No intermediate glosses in current release description; future work |
| INCLUDE task/license | AI4Bharat repo + dataset card | Isolated recognition; card declares CC-BY-4.0; videos separate on Zenodo |
| Dataset signer IDs / split independence | Local and official metadata inspected | Unknown/unverified for selected local CSLTR clip rows and INCLUDE; ISH reports four signers but no signer-independent split |

## Citation requirements

- Elakkiya, R. and Natarajan, B. ISL-CSLTR, Mendeley Data V1, DOI 10.17632/kcmpdxky7p.1.
- Sridhar, A., Ganesan, R. G., Kumar, P., and Khapra, M. (2020). “INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.” ACM Multimedia. DOI 10.1145/3394171.3413528.
- Damdoo, R., Kumar, P., and Gogoi, R. (2026). “End-to-end sentence-level Indian sign language translation with ISH-NEWS dataset and transformer model.” Scientific Reports 16, 32549. DOI 10.1038/s41598-026-60893-0.
