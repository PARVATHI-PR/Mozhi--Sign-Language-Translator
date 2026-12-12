# ISL recognition improvement plan

## What the project files confirm

I did not find a separate attached plan in the workspace, so I used the repository’s README, architecture notes, training code, and experiment reports as context.

The current app is a **closed-vocabulary phrase guesser**: it classifies a rolling 48-frame webcam window into one of 101 English phrase labels. It does not recognize an arbitrary sequence of signs or compose new sentences. The README reports 687 clips and 9.4% held-out clip accuracy, but says clips from the same signers appear in both training and validation. Treat that score as a project-reported result, not unseen-signer performance.

There is also a separate experimental gloss/CTC pipeline. Its report records 88.83% WER on a clip split. That run padded the project’s 258 extracted features with 18 zeros to meet a 276-feature input, so it is not evidence that the proposed architecture or valid features work. The KD experiment reported 100% WER and blank outputs. These are separate tasks and should not be compared directly with the phrase classifier.

A practical implication: **do not begin by replacing the model. First reproduce its errors and check the labels, features, and runtime path.**

## Dataset assessment: proposals to verify

| Dataset | What current documentation indicates | Fit for this project |
|---|---|---|
| **ISL-CSLTR** | The Mendeley record describes 700 annotated videos, 100 spoken-language sentences, and 7 signers, with sentence-level and word-level material. The project README reports 687 clips and 101 folder labels; reconcile that difference by auditing the downloaded files and annotations. The Mendeley record does not show a clear usage license, so check the record’s downloadable files and conditions before reuse. [Mendeley dataset record](https://data.mendeley.com/datasets/kcmpdxky7p/1) | **Best starting point for reproducing this project’s closed-vocabulary phrase task**, because the local pipeline already uses it. It may support a gloss/CTC experiment only if the actual downloaded annotations give reliable gloss sequences and boundaries. Seven signers are not enough to establish broad signer generalization. |
| **ISH-NEWS** | A 2026 paper describes 4,222 sentence videos derived from 162 news videos, in Business and Sports categories. It reports news translators as signers, and notes limited signer diversity, domain bias, and fine-grained signing/subtitle alignment challenges. Raw videos cannot be redistributed due to copyright; annotations, splits, timestamps, and preprocessing scripts are available. [Scientific Reports paper](https://www.nature.com/articles/s41598-026-60893-0) | **Not my first choice for this webcam project yet.** It is relevant to sentence-level translation research, but access to the raw video, permission to process it, signer details, and usable alignment need checking. Sentence text alone does not establish a gloss-annotated CTC dataset. |
| **INCLUDE** | AI4Bharat documents INCLUDE as an isolated-sign recognition dataset; its Hugging Face dataset card lists CC-BY-4.0, says videos are downloaded separately, and notes that the data was shot in Chennai and does not represent all regional variation. [AI4Bharat dataset documentation](https://github.com/AI4Bharat/sign-language.ai4bharat.org/blob/master/docs/INCLUDE.md), [dataset card](https://huggingface.co/datasets/ai4bharat/INCLUDE/blob/21b20cd559d10129227da84305eae55586373827/README.md) | Useful if you deliberately change scope to **isolated signs**. It is not a substitute for continuous sentence or gloss recognition. Check the video download instructions and license terms before using the media. |

**Recommendation:** For the first controlled improvement, keep ISL-CSLTR as the candidate dataset and treat the initial demo as **closed-vocabulary phrase recognition**, not general translation. Do not select it as the long-term continuous-gloss dataset until its annotation files, signer mapping, access conditions, and label meaning have been checked. If your intended demo must translate novel, continuous signing, the existing corpus may not be adequate: use a small consented recording effort with fluent ISL signers and validated annotations, or find an accessible continuous corpus whose permissions and annotations fit the task.

### Facts versus open checks

**Confirmed from project materials:** 48-frame input, 258 features per frame, 101 phrase labels in the saved label list, clip-based validation, and the reported experimental metrics above. These are repository facts, not independent reruns.

**Supported by published dataset documentation:** the headline counts and task descriptions in the table.

**Still to verify before relying on any dataset:** exact files available to this project; their checksums and versions; license or usage conditions for videos and extracted features; signer IDs and whether they are consistent across annotations; coverage of every selected label by signer; annotation format and timing accuracy; and whether the labels are English sentence translations, glosses, isolated words, or a mixture. Check the dataset’s original record, paper supplements, download terms, and annotations directly. Keep a short dataset audit log with links, access date, version, and decisions.

---

# Phase-by-phase execution plan

Estimates assume one student with a working Python environment and access to the existing project. Time for recruiting signers or getting dataset permission can add days or weeks.

## Phase 1 — Reproduce and classify current errors

**Goal and why it matters:** Establish what the system actually gets wrong before changing it. Separate code or label defects from limits in the data or model.

**Tasks, in order:**

1. Record the exact code revision, Python and dependency versions, checkpoint, label file, dataset version/path, camera, and run command.
2. Run the current training and inference paths on a small, fixed set of existing clips and saved webcam examples, if available. Save the input clip IDs, expected labels, prediction, confidence, and software versions.
3. Reproduce the reported phrase result if feasible. Record the exact split and metrics; do not describe a newly measured number as reproducing the prior report unless the split and setup match.
4. Build a confusion matrix and per-class top-1 results. Inspect correct and incorrect clips, especially low-confidence predictions and pairs that are frequently confused.
5. Trace an example end to end: video decode → frame sampling → MediaPipe landmarks → resampling → model output index → label lookup → displayed/appended phrase.
6. Check whether output labels have the intended meaning. Compare class-folder names, `labels.json`, training class IDs, and live inference label loading.

**Inputs and tools/skills:** Current code and checkpoint; one fixed evaluation manifest; Python, PyTorch, OpenCV, MediaPipe, JSON/CSV logging; ability to inspect tensors, labels, and video frames.

**Deliverable:** A reproducible run note, fixed evaluation manifest, confusion matrix, per-class report, and a ranked error log with each error provisionally categorized as data, label/mapping, detection/preprocessing, segmentation/windowing, signer variation, model, or English output/translation.

**Acceptance test:** At least 30 fixed clips or all clips in a smaller declared sample are scored; the same run produces the same labels and metrics twice; every mismatch is traceable to a clip and gold label; no silent label-index mismatch remains. Report class counts and any missing/unreadable clips.

**Common failure modes and response:**

- *The checkpoint or dataset used for the old score is missing:* record that the score cannot be reproduced; create a new baseline and label it accordingly.
- *Folder count and label count disagree:* inventory files, empty folders, duplicate names, hidden files, and normalization collisions before training.
- *MediaPipe yields mostly zeros or missing landmarks:* save representative overlays/features and inspect the detector path before changing the classifier.
- *Webcam is worse than file evaluation:* compare frame rate, resize/color conversion, timestamps, and window duration between the two paths.
- *An “English translation” appears wrong despite a plausible sign output:* defer judgment until a fluent signer validates the gloss and a separate translation reference is established.

**Dependencies and estimate:** None; **2–4 days**.

**Do not proceed until:** The current inference path and labels are traceable, and errors have a preliminary breakdown. If the old result cannot be reproduced, that is acceptable only if a new, documented baseline exists.

## Phase 2 — Audit and choose the data

**Goal and why it matters:** Make sure the chosen data matches the demo task and can legally and practically be used.

**Tasks, in order:**

1. Download or locate official dataset records, papers, and terms. For ISH-NEWS, verify what the annotation release contains and whether the underlying video can be accessed and processed. For ISL-CSLTR, inspect all downloaded annotation files and terms. For INCLUDE, check that the isolated-sign task fits your intended scope.
2. Build an inventory: video count; label count; examples per label; signer IDs; duration, frame rate, and image size; annotation fields and units; missing or duplicate files; and the relationship between sentence, word, and gloss annotations.
3. Manually inspect several samples per signer and label, under the dataset terms. Confirm that the video visibly corresponds to its label. Ask a fluent ISL signer to validate any sign or gloss claims; English sentence captions alone are not a gold gloss sequence.
4. Make a one-page comparison against the actual target: isolated signs, known whole phrases, continuous gloss recognition, or English translation. Choose one task before selecting a model.
5. Record access, license/terms, citation requirements, permitted processing, and any restrictions on redistribution. If the record is silent, contact the dataset provider or use another dataset rather than assuming permission.
6. **Decision:** use ISL-CSLTR for the initial closed-set phrase baseline if its local labels and usage permission check out. Use it for CTC only if word/gloss sequences are actually present and validated. Otherwise make the small consented recording fallback the continuous-recognition dataset.

**Inputs and tools/skills:** Dataset pages and terms; local corpus; spreadsheet or Python inventory script; basic annotation review; fluent signer or authoritative ISL reference for language validation.

**Deliverable:** Dataset audit table, chosen task statement, source/terms log, and a data manifest linking each clip to label, signer, split, and annotation source.

**Acceptance test:** Every included clip has a stable ID, label, signer or explicitly unknown signer, source, and split; the intended output type is unambiguous; terms have been checked; and a signer has reviewed the selected examples’ ISL meaning. No dataset is called “gloss annotated” based only on an English sentence.

**Common failure modes and response:**

- *Signer IDs are absent or unreliable:* do not claim signer-disjoint performance; obtain metadata from the provider or record a new signer-disjoint set.
- *Annotations do not contain glosses or boundaries:* do not train CTC from sentence captions; use phrase classification for this dataset or collect validated gloss sequences.
- *License/access is unclear:* hold the videos out of training until clarified; prefer a dataset with clear terms or consented new recordings.
- *ISH-NEWS raw video cannot be accessed or processed:* use its public annotations only for permitted metadata/reproducibility work; do not treat captions as usable video training data.
- *INCLUDE’s isolated-word format is being used for a continuous target:* change the project scope explicitly or choose continuous data.

**Dependencies and estimate:** Phase 1; **3–7 days** for accessible data, plus access or consent delays.

**Do not proceed until:** One task and one permitted data source are chosen, with an audit showing that the annotations support that task.

## Phase 3 — Define a small, signer-disjoint test set before training

**Goal and why it matters:** Keep a fixed evaluation that reflects the intended demo, and prevent model selection from leaking into the test results.

**Tasks, in order:**

1. Select a small representative vocabulary or phrase set based on the intended demo, including frequent classes and known confusing pairs. Freeze the test manifest before new training.
2. For ISL-CSLTR, start with a small subset of roughly 10–20 phrases only if there are enough signer examples per phrase. A possible pilot partition is 4 signers for training, 1 for development, and 2 for test, with all clips from a signer kept in exactly one split. Verify coverage first; seven signers may make the test set small or classes absent.
3. Keep all clips from the same signer, recording session, original source video, and any crop/derivative in one partition. Detect duplicate and near-duplicate clips before splitting. Never choose test clips after seeing model errors.
4. Have fluent ISL signers validate the expected sign/gloss sequence and intended meaning. Keep the original source annotation and validator, date, and disagreement notes. A validated English reference is separate from a validated gloss reference.
5. If the corpus cannot provide a balanced signer split, create a small consented set: ideally at least 3 signers, several repetitions per selected item, with one signer reserved for test. Obtain informed consent for recording, storage, model training, demo display, retention/deletion, and any sharing. Avoid collecting face video unless needed and explicitly consented.

**Example test-case format**  
The rows below are **templates**, not claims about correct ISL glosses. Fill the bracketed fields only after checking the actual clip and validating the gloss with a fluent signer. For the existing phrase model, English phrases are dataset labels; they are not independent proof of translation quality.

| Video or signing action | Expected ISL gloss sequence | Expected English text, if translation is in scope | Scoring method | Pass criterion |
|---|---|---|---|---|
| Held-out signer’s clip from the audited ISL-CSLTR class “What happened” | `[gloss sequence validated for this exact clip]` | “What happened” only if confirmed as the clip’s reference text | Phrase top-1 for the phrase baseline; gloss WER only if a validated gloss sequence exists; English WER separately if a validated text reference exists | Correct phrase on at least 8 of 10 held-out examples in this class, if 10 examples are available; otherwise report count and confidence interval rather than claim the threshold is met |
| Held-out signer’s clip from a second audited phrase class, selected because Phase 1 showed confusion with another class | `[validated gloss sequence for this clip]` | `[verified reference text, if applicable]` | Same separate phrase, gloss, and English scores | At least 8 of 10 examples correct for the phrase task, if available; report the paired confusion rate |
| New consented clip of a signer performing a task item validated by the signer panel | `[panel-approved sequence; record disagreements]` | `[panel-approved intended English rendering, if translation is in scope]` | Gloss WER and English WER scored independently; also report abstentions | Set the target after confirming reference agreement; if validators disagree, document that case and exclude it from a single-reference accuracy claim |

**Normalization and scoring rules to freeze:**

- **Phrase top-1:** exact class-ID match after one documented label normalization used consistently for train/dev/test. Do not lowercase or edit labels at scoring time to make near-matches count.
- **Gloss WER:** normalize Unicode consistently; trim and collapse whitespace; tokenize on whitespace; preserve meaningful gloss distinctions and negation; do not stem, translate, or merge synonyms. Compute corpus WER as `(substitutions + deletions + insertions) / number of reference gloss tokens`, using minimum-edit-distance alignment. Also report sentence-level exact match and each edit count.
- **English WER:** separately normalize Unicode; lowercase; normalize punctuation by removing punctuation tokens; collapse whitespace; tokenize on whitespace. Preserve negation and content words. No paraphrase matching. Report this as reference-text similarity, not proof of linguistic adequacy.
- Report overall micro scores and signer-level results, plus macro-average across signers. Include per-class top-1 and support for isolated/phrase classification. Never present `1 - WER` as “accuracy.”

**Inputs and tools/skills:** Audited manifest; signer metadata; annotation tools or spreadsheet; signer validators; evaluation script with a frozen normalization policy.

**Deliverable:** Locked train/dev/test manifests, test-case sheet, normalization specification, and gold-reference provenance.

**Acceptance test:** No signer, source recording, or derivative leaks across splits; no test examples were used for tuning; every test reference has a provenance record; all test labels have enough representation to score or are explicitly marked too sparse.

**Common failure modes and response:**

- *One test signer makes results unstable:* add a second held-out signer if possible; show per-signer counts and results rather than a single percentage.
- *A class is missing from one split:* shrink the pilot vocabulary or collect more examples; do not silently move test clips into training.
- *Gold references disagree:* document multiple accepted references or exclude the disputed case from single-reference scoring until adjudicated.
- *Near-duplicate recordings cross partitions:* regroup by source/session and rebuild splits before any model fitting.

**Dependencies and estimate:** Phase 2; **2–5 days**, plus signer review/recording time.

**Do not proceed until:** The test set, gold references, split, and exact scoring rules are locked and versioned.

## Phase 4 — Make the data and label pipeline reliable

**Goal and why it matters:** Make every training feature and output label traceable to the correct clip and reference.

**Tasks, in order:**

1. Create a deterministic manifest with stable clip IDs, file hashes, signer, source, label ID, original label text, split, and annotation provenance.
2. Validate video decoding and actual frame rate/duration; log clips that fail instead of silently changing sample counts.
3. Test the full feature extractor on a few known clips. Confirm the 258-value layout: two hand landmark sets plus pose landmarks. Check missing detections, left/right hand ordering, coordinate scaling, pose visibility, temporal timestamps, and train/live resize and color order.
4. Save per-clip feature arrays and metadata with explicit shape/version. Remove the experimental 18-zero padding unless the model definition and feature mapping are corrected and documented.
5. Add automated checks for label round-trips, class coverage, output index mapping, empty/short clips, NaN/zero-heavy features, split leakage, and reproducibility.
6. Decide whether a fixed 48-frame resample is appropriate. Preserve sequence lengths for continuous recognition; avoid forcing a CTC task into whole-phrase fixed windows without justification.

**Inputs and tools/skills:** Frozen manifests; OpenCV, MediaPipe, NumPy, Python validation scripts; basic reproducibility and data-pipeline testing.

**Deliverable:** Versioned feature cache, manifest, label map, extraction configuration, and pipeline audit report.

**Acceptance test:** Re-running extraction for the fixed sample reproduces identical shapes and labels and numerically consistent features within a documented tolerance; zero corrupted arrays and label mismatches; zero split leakage; missing-landmark rates are reported per clip and signer.

**Common failure modes and response:**

- *Hand order flips between frames:* use MediaPipe handedness metadata to map left/right consistently and verify it on samples.
- *Timestamps are rejected or tracker state carries over:* reset or reinitialize tracking per clip and use strictly increasing timestamps.
- *Training and webcam features differ:* share one preprocessing function and add an equality check on the same video frames.
- *Too many missing landmarks:* inspect framing, detector confidence, hand occlusion, and pose necessity; compare hand-only and hand-plus-pose features as separate settings.

**Dependencies and estimate:** Phase 3; **3–6 days**.

**Do not proceed until:** Feature layout, labels, split boundaries, and training/inference preprocessing agree and have repeatable checks.

## Phase 5 — Train simple baselines and measure fairly

**Goal and why it matters:** Establish whether the pipeline contains learnable signal before increasing model complexity.

**Tasks, in order:**

1. Implement a majority-class baseline and a simple feature/statistics baseline to catch leakage or label bugs.
2. For isolated signs or phrases, compare a small linear/MLP classifier and a small temporal CNN or GRU using the same split and inputs.
3. For validated continuous gloss sequences, first implement a correctly dimensioned CTC baseline with variable-length sequences. Compare against a simple frame/sequence baseline if feasible.
4. Compare MediaPipe keypoints with a small raw-frame or image-based baseline only if time and compute allow; treat keypoints as a hypothesis, not a fact. Keep model, split, feature, and optimizer settings in a run log.
5. Tune only on development signers. Select thresholds and checkpoints on dev; evaluate test once for the planned comparison.

**Inputs and tools/skills:** Reliable pipeline; frozen split; PyTorch; per-class and sequence metric scripts; modest training compute.

**Deliverable:** Baseline checkpoints, run configurations, per-class results, overall and per-signer metrics, and the test comparison report.

**Acceptance test:** The selected model beats the majority baseline on development data and reaches a predeclared pilot floor on held-out test signers: **at least 50% top-1 on a small phrase/isolated subset** or **at least 20% relative WER reduction versus the CTC majority/blank baseline**, whichever task applies. Also require no held-out signer below the baseline. These are screening floors for a tiny pilot, not production-quality targets; if the test set is too small, report counts and uncertainty rather than overclaim. A task that does not beat baseline is not ready for a live recognition demo.

**Common failure modes and response:**

- *Training score is high but signer-held-out score collapses:* treat it as signer overfit; add diverse signers, normalize features, and simplify the model before adding capacity.
- *CTC predicts only blank or empty sequences:* verify target lengths, feature dimensions, frame lengths, blank ID, learning rate, and greedy decoding with synthetic toy examples.
- *Only frequent classes work:* inspect class support and per-class recall; rebalance training or narrow the demo vocabulary.
- *Keypoints lose handshape information:* compare image features on the same signer split; do not assume landmarks are sufficient.

**Dependencies and estimate:** Phase 4; **4–8 days**.

**Do not proceed until:** At least one baseline beats the relevant trivial baseline on held-out signers, and the result can be reproduced from the run configuration.

## Phase 6 — Error analysis and targeted changes

**Goal and why it matters:** Change the specific component linked to observed failures rather than adding model complexity by default.

**Tasks, in order:**

1. Group errors by signer, class, confusion pair, clip duration, landmark detection rate, camera view, background, and confidence.
2. Review mistaken videos with a fluent signer. Decide whether the reference label is wrong/ambiguous, the sign is obscured, the crop/window misses context, or the model confuses signs.
3. If output is a whole phrase, test explicit start/stop or signer-triggered capture before building continuous segmentation. If output is continuous gloss, test segmentation/windowing and boundary annotations.
4. Run one controlled change at a time: coordinate normalization, missing-data masks, hand-order correction, temporal length, crop/window size, augmentation, class balance, or alternate keypoint/image input.
5. Keep an untouched test set and compare changes on development data first. Record effect by signer and class, not only overall score.

**Inputs and tools/skills:** Baseline outputs; video review; signer feedback; plotting/confusion analysis; controlled experiment design.

**Deliverable:** Error taxonomy, prioritized fixes, and ablation report showing which changes help or harm each signer/class.

**Acceptance test:** At least one targeted change improves the development metric and does not reduce held-out test performance by more than 5 percentage points for classification or 5 absolute WER points for sequence output; otherwise revert it. Every change has a stated error cause and a before/after report.

**Common failure modes and response:**

- *Several causes overlap:* run small ablations and collect more examples for the uncertain factor.
- *Test set is being repeatedly used to tune:* stop tuning to it; add a new held-out set for final confirmation.
- *Apparent improvement comes from label cleanup:* report a corrected-reference result separately from a model-change result.
- *Boundary errors dominate:* improve segmentation/annotation before adjusting the classifier architecture.

**Dependencies and estimate:** Phase 5; **3–7 days**.

**Do not proceed until:** The chosen model/configuration improves a diagnosed error on dev and passes the test-set comparison without unacceptable signer regressions.

## Phase 7 — Decide whether the proposed CNN + BiGRU + CTC is justified

**Goal and why it matters:** Test the proposed architecture only where the data and task support it.

**Tasks, in order:**

1. Confirm that the task is continuous gloss recognition and that training examples have ordered, validated gloss sequences. Whole English phrase labels are not CTC targets.
2. Confirm that every feature channel is real and documented; remove the 18-zero adapter unless the 276-channel source is actually available.
3. Compare a temporal CNN, a BiGRU, and CNN + BiGRU + CTC on the same data, signer splits, optimizer budget, and decoding rules.
4. Measure WER and exact sequence rate overall and by signer. Also inspect insertions, deletions, substitutions, blank rate, and latency.
5. Keep the simpler model if the CNN + BiGRU does not yield a repeatable dev improvement.

**Inputs and tools/skills:** Valid gloss annotations; corrected feature pipeline; baseline checkpoints and evaluation; PyTorch/CTC debugging.

**Deliverable:** A small architecture comparison report and selected model, or a documented decision that available data only supports phrase classification.

**Acceptance test:** The hybrid must reduce dev WER by at least **5 absolute points** over the best simpler sequence baseline, with no held-out signer’s WER worsening by more than **5 points**, and then confirm the direction on the locked test set. If the corpus is too small for that comparison to be meaningful, retain the simpler baseline and state the limitation.

**Common failure modes and response:**

- *Not enough gloss data:* do not train CTC from English sentence labels; return to phrase task or collect annotations.
- *Long sequences collapse or overfit:* inspect target/input lengths and per-signer examples; reduce model size and gather more data.
- *Model gain appears only on familiar signers:* reject the change as a generalization improvement.
- *No clear gain:* keep the simpler model; attention, teacher models, GCNs, and other stretch features are not justified.

**Dependencies and estimate:** Phases 4–6; **4–10 days**, only if gloss data is valid.

**Do not proceed until:** The correct target annotations and feature dimensions are confirmed, and the hybrid has passed the comparison criteria.

## Phase 8 — Add translation as a separate, measured stage

**Goal and why it matters:** Prevent recognition mistakes from being hidden by English fluency or judged as recognition failures.

**Tasks, in order:**

1. Lock the recognized representation: gloss sequence, phrase class, or another validated output. Do not feed arbitrary keypoint windows directly to an English generator and call it translation without paired references.
2. Create paired examples where a signer/annotator validates both the sign/gloss sequence and the intended English reference.
3. First use a transparent mapping or phrase lookup for the demo’s limited closed vocabulary. If the goal is open translation, collect enough paired continuous data and define a separate translation baseline.
4. Score recognition against validated glosses with gloss WER. Score English output against validated English references with English WER using the rules above. Report both, separately, and by signer.
5. Review English outputs with a fluent ISL signer or qualified translator because exact text metrics do not measure full semantic adequacy.

**Inputs and tools/skills:** Validated paired references; selected recognition model; deterministic mapping or translation module; WER script; fluent ISL review.

**Deliverable:** Recognition evaluation, translation evaluation, and demo text policy describing when English is shown and when the system abstains.

**Acceptance test:** Recognition results are reported independently from translation. On the small paired pilot, English output reaches at least **20% relative WER reduction versus a declared simple text baseline**, without increasing meaning-critical errors such as negation omission on the reviewed set. If references or sample size are insufficient, show the recognized phrase/gloss and label translation experimental.

**Common failure modes and response:**

- *English text is plausible but mismatches the sign:* inspect the gloss/reference chain and signer adjudication; do not credit language-model fluency as recognition.
- *Multiple valid English renderings exist:* keep multiple references or rely on signer review; avoid false precision from one translation.
- *The model hallucinates missing words:* use a constrained lookup or show “uncertain” instead of filling gaps.

**Dependencies and estimate:** Validated output and references; **3–8 days**.

**Do not proceed until:** Recognition and translation metrics can be produced independently, and the interface can signal uncertainty instead of presenting guesses as certain.

## Phase 9 — Integrate webcam inference and prepare the demo

**Goal and why it matters:** Check whether the tested model behaves clearly and responsively in the real camera setting.

**Tasks, in order:**

1. Use the exact preprocessing and feature code validated offline. Measure frame capture, landmark extraction, model inference, and end-to-end latency on the intended computer.
2. Add a clear start/stop interaction or segment trigger. For phrase classification, do not append a phrase every time a rolling window repeats it.
3. Set confidence/abstention thresholds on development data, including examples with no target sign and out-of-vocabulary signing. Avoid setting a permissive hard-coded threshold without calibration.
4. Add visible states: camera unavailable, no hands/body detected, still warming up, low confidence/uncertain, and out-of-vocabulary or unsupported input.
5. Test unseen signers, confusing pairs, lighting, camera distance/view, clutter, movement speed, missing hands, and non-signing periods.
6. Log anonymized predictions and timing only if users have consented to logging. Provide a clear way to clear output and exit.

**Inputs and tools/skills:** Selected model; webcam and target PC; latency logger; UI basics; the locked test set plus consented live users.

**Deliverable:** A local demo build, setup instructions, known limits, and final readiness checklist results.

**Acceptance test:** On the target device, 95th-percentile end-to-end update latency is **under 500 ms**; live predictions are no worse than 10 percentage points below offline performance on a comparable, consented sample; low-confidence/out-of-vocabulary inputs trigger an uncertainty message rather than a confident phrase; and all failure states are tested. These thresholds are practical demo targets, not claims about interpreter-level reliability.

**Common failure modes and response:**

- *Live result differs from offline clip result:* compare sampling rate, timestamps, resolution, frame color, normalization, and sequence handling.
- *Latency is high:* profile MediaPipe separately from the model, lower capture resolution or frame rate only after re-evaluation, and avoid changing input behavior silently.
- *Unsupported signs are forced into a known label:* calibrate abstention and show a clear “not recognized / outside demo vocabulary” message.
- *Outputs repeat continuously:* add a user-controlled capture/clear action or event segmentation, then re-test.
- *Lighting or signer variation causes collapse:* narrow the demonstrated conditions and collect more diverse data; do not imply generality.

**Dependencies and estimate:** Phases 5–8; **3–6 days**.

**Do not proceed until:** Offline criteria pass, the live path matches the validated preprocessing, and uncertainty/failure behavior works.

---

# Demo-readiness checklist

- [ ] State the demo task and its vocabulary limits clearly: isolated sign, phrase class, gloss sequence, or English translation.
- [ ] Report results on signers excluded from training, with counts and results **by signer and overall**.
- [ ] Include per-class top-1 and the most confusing sign/phrase pairs; for sequence output include gloss WER, substitutions, deletions, insertions, and exact sequence rate.
- [ ] Test camera distance, framing, background, lighting, and signing speed; document the tested range.
- [ ] Measure 95th-percentile latency on the actual demo computer.
- [ ] Show distinct messages for camera failure, missing landmarks, low confidence, and out-of-vocabulary input.
- [ ] Never display a low-confidence prediction as a dependable interpretation.
- [ ] Keep English translation separate from recognition metrics and label it experimental if it lacks validated paired references.
- [ ] Obtain and document consent for any newly recorded clips, storage, training, display, retention, deletion, and sharing.
- [ ] Include setup, known limitations, supported labels, and a reset/exit path.

## Timeline

A realistic student schedule is **about 4–7 weeks of work**, assuming dataset access is available and signer validation can be arranged:

| Week | Work |
|---|---|
| 1 | Phase 1 diagnosis and reproducible baseline |
| 2 | Phase 2 dataset audit and task decision |
| 2–3 | Phase 3 test split and signer validation |
| 3 | Phase 4 reliable data/label pipeline |
| 4 | Phase 5 baselines |
| 5 | Phase 6 targeted error analysis; Phase 7 only if valid gloss data exists |
| 5–6 | Phase 8 translation evaluation if references exist |
| 6–7 | Phase 9 live demo, robustness checks, and documentation |

Dataset permissions, unavailable source video, annotation gaps, or participant recruitment can extend the calendar. If those block continuous recognition, finish a narrower, honest phrase-level demo rather than treating English sentence labels as gloss supervision.

## Highest-risk assumptions to verify first

1. **The intended target:** Does “usable demo” mean a few known whole phrases, isolated signs, continuous gloss recognition, or English translation of novel signing?
2. **ISL-CSLTR’s actual local labels and terms:** Why do the project files report 101 classes while the Mendeley record describes 100 sentences, and what use of videos/features is permitted?
3. **Signer split and coverage:** Are signer IDs trustworthy and do selected labels have examples across the proposed train/dev/test signers?
4. **Gloss supervision:** Does the available corpus contain validated ordered gloss sequences and boundaries, or only sentence/English annotations?
5. **Feature validity:** Is the 258-value MediaPipe representation consistently extracted and adequate for the target? Is the separate 276-feature CTC input valid, or is it currently padded with zeros?
6. **Signer acceptance:** Can fluent ISL signers validate example signs, gloss references, translations, and new recordings?

The first decision needed from you is the demo target in item 1. The repository currently supports the narrowest option—known phrase classification—while the proposed continuous-gloss and translation goals require data and references that are not yet confirmed.

## Sources

- [ISL-CSLTR Mendeley Data record](https://data.mendeley.com/datasets/kcmpdxky7p/1)
- [ISH-NEWS Scientific Reports paper](https://www.nature.com/articles/s41598-026-60893-0)
- [AI4Bharat INCLUDE documentation](https://github.com/AI4Bharat/sign-language.ai4bharat.org/blob/master/docs/INCLUDE.md)
- [INCLUDE dataset card and usage notes](https://huggingface.co/datasets/ai4bharat/INCLUDE/blob/21b20cd559d10129227da84305eae55586373827/README.md)
