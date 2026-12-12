# Annotation analysis

## ISL-CSLTR local files inspected

Under ISL_CSLRT_Corpus/corpus_csv_files:

- ISL Corpus sign glosses.csv: headers Sentence, SIGN GLOSSES; 101 nonempty unique sentence rows. One-row-per-sentence ordered string examples exist, but their ISL linguistic correctness has not been validated by a fluent signer. One CSV sentence has no match to a local label folder (which collegeschool are you from spelling/collation issue); do not silently normalize it.
- ISL_CSLRT_Corpus details.xlsx: sentence to relative video path table; 492 nonblank distinct references resolved to existing local files. It has no signer ID or explicit train/dev/test column in the inspected sheet. Five indexed clips have the unmatched sentence label, so the selected 100-label manifest contains 487 clips pending further mapping and signer review.
- ISL_CSLRT_Corpus_frame_details.xlsx: 18,863 sentence-frame rows with sentence and frame-image path. These are image paths; no time unit or start/end timestamps were present in the inspected columns.
- ISL_CSLRT_Corpus_word_details.xlsx: 1,036 word-frame image files are present locally, with word and image-path fields. These represent isolated still images, not continuous sign-video word clips or gloss-to-frame spans.
- ISL_CSLRT.txt: descriptive text claims 700 videos, 18,863 sentence-level frames, 1,036 word-level images, 100 sentences, 7 signers.

Local filesystem counts: 687 videos in sentence folders; 18,863 .jpg files under Frames_Sentence_Level; 1,036 .jpg files under Frames_Word_Level. Video metadata for the 492 referenced clips: all opened; reported 25 FPS and 1920×1080; duration min 2.04 s, max 7.68 s, mean 4.23 s. Indexed samples range from 1 to 7 per class; the selected 100-label subset has 487 clips. There are 195 video files in sentence folders not referenced by the sentence-video workbook. These are excluded from the selected task manifest until the dataset provider/index relationship is explained. Five groups of videos share file sizes; file size alone is not a duplicate test, so exact duplicate count remains UNKNOWN.

## What annotations mean for modeling

**Sentence annotation:** The folder and workbook sentence string represents a complete English sentence associated with a clip. It is appropriate as a closed-set phrase class target when video-to-sentence correspondence is verified. It does not supply a general sentence grammar or arbitrary sentence generation.

**Gloss annotation:** The separate CSV contains a sequence of uppercase token-like strings per sentence. This is an unaligned gloss-sequence candidate. It can support a CTC formulation in principle if it truly corresponds to each video and fluent ISL signers validate it. It is not proof that each token is correct, that tokenization is linguistically sound, or that all clip variants share that gloss.

**Word annotation:** The word-level resource counted here consists of still images (1,036). It cannot supply continuous sign-video word recognition by itself.

**Temporal boundaries:** The sentence-frame index gives image paths, and local frame images are numbered. No verified timestamps or gloss/word start-end boundaries were found in the inspected local sheets. Image numbering is not a substitute for validated annotation timing.

## Manual sample review

Three local sample clips were opened and contact sheets saved under sample_frames/:

1. Sentence-named file are you free today.mp4 (50 frames): signer is in frame and upper body/hands are visible in the sampled frames. Filename/folder/workbook correspondence is coherent. This review does not verify ISL gloss correctness or English equivalence.
2. free.MP4 in the same sentence directory (101 frames): different recording appearance and signer presentation; workbook's sentence-video index does not reference this file. It is excluded from the phrase manifest because parent-folder assignment alone is insufficient evidence that the whole sentence is signed.
3. MVI_6209.MP4 in are you hiding something (95 frames): a signer is visible and upper body/hands appear in the sampled frames. Workbook maps it to that sentence. No gloss/meaning judgment is made.

Files: sample_frames/sample_1.jpg, sample_2.jpg, and sample_3.jpg. This is an engineering content/visibility check, not ISL language validation. A fluent signer has not reviewed the clips. Fine-grained boundary accuracy cannot be assessed because timestamp annotations were not found.

## Validation status

| Validation question | Status |
|---|---|
| Video opens and contains a visible signer | Confirmed for three sampled examples; all 492 indexed files opened in metadata scan |
| Video-to-sentence mapping | Partially checked for 2 mapped clips; not fully reviewed across dataset |
| Whole-sentence vs isolated-token label | A non-indexed free.MP4 in a sentence folder demonstrates why folder membership is insufficient; all 195 non-indexed files are excluded pending review |
| ISL gloss correctness | Pending fluent ISL signer validation |
| English sentence semantic correctness | Pending fluent ISL signer validation; caption alone is not proof |
| Temporal boundaries | No per-gloss boundaries found; unavailable/UNKNOWN |
| Signer identity | UNKNOWN from selected manifest fields |
