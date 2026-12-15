# Siddiqui et al. (2024) Sign-to-Text baseline

This is an isolated reproduction scaffold for the paper's **Sign-to-Text** direction. It does not implement the Text-to-Sign video lookup direction. The experiment is currently **BLOCKED**: the repository has no locked train/dev/test split, signer/session metadata is unknown, and the existing proposed-model checkpoint has no preserved split membership. No training or comparison metrics have been generated.

## Paper details and reproduction status

Details stated by Siddiqui et al.: video input; 30 frames per video; MediaPipe keypoint extraction stored in NumPy arrays; TensorFlow LSTM; 70% training and 30% testing. The paper's Phase 1 figure shows three LSTM layers with 64, 128, and 64 units, followed by Dense 64, Dense 32, and a 6-unit output; this is explicitly a Phase 1 model, not enough evidence that it is the final model. The paper does not specify the landmark schema/normalization, exact dataset identity or class list, final model layers, optimizer, loss, batch size, split seed/grouping, checkpoint, or a reproducible evaluation protocol.

The implementation choice in this scaffold is a three-layer stacked LSTM (64, 128, 64), with the sequence output retained for the first two layers and a final state for the third, followed by Dense 64, Dense 32, and a softmax classifier. Input is 30 frames x 126 values (21 landmarks x x/y/z for each of two hands). The use of 126 features, detector-order hand slots, ReLU dense activations, Adam, and a stratified clip split are practical choices, **not claims about undocumented paper settings**. Change class count to the shared dataset's number of classes. The model is a closed-set phrase/sign classifier; it does not perform open-vocabulary sentence translation.

The paper reports 97.6% Sign-to-Text accuracy, 98.0% Text-to-Sign accuracy, 97.8% overall accuracy, 94.11% Sign-to-Text precision, 96.15% Text-to-Sign precision, and 95.13% overall precision. It separately reports 100% test accuracy in its training summary. These figures are kept distinct; their dataset/protocol relationship is unclear in the paper. None is a result of this code.

## Status and current project data

The root prototype is a 101-class, 48x258 bidirectional GRU phrase classifier. Its pre-existing checkpoint was trained on a clip-level split whose membership is unavailable. `reports/phase3/LOCKED_TEST_SET.md` says there is no locked split; source signer/session IDs are unknown. `kd_mslrt_experiment/_run_data` contains 680 clip-random samples and gloss sequences not validated by fluent signers; its feature arrays append 18 zeros to 258 real values. It is not used here as a valid test set. These conditions prevent a fair controlled comparison, so `results/FINAL_REPORT.md` records the result as blocked rather than estimating performance.

An inventory manifest has been assembled from those cached samples at `data/source_manifest.jsonl`, with extracted 258D arrays under `data/source_features/`. The 18 known zero-padding channels were removed. Each row preserves its old partition only as `source_partition` provenance; signer IDs are unavailable. `data/source_manifest_status.json` records these caveats. This manifest is provided to make the cached samples addressable; it is **not approved for the experiment** and should not be passed to split preparation for a reported comparison. To regenerate the inventory from the original cache, run `python preprocessing\build_cached_manifest.py` from this directory.

## Complete execution manual (Windows PowerShell)

Run commands from the baseline directory. This creates a separate Python environment and keeps generated data, checkpoints, metrics, and plots within this folder; it does not install packages into the existing project environment.

```powershell
cd E:\sign_language\work\baseline_siddiqui_2024
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run the commands using the environment interpreter directly, for example `\.venv\Scripts\python.exe preprocessing\prepare_features.py ...`; no activation is required.

### 1. Prepare and review a source manifest

Create a UTF-8 JSON Lines (`.jsonl`) manifest with one object per clip. Required fields are:

- `id`: unique sample identifier.
- `label`: class label used by both models.
- `features`: path to an existing NumPy `.npy` array of float values shaped `[T,258]`. The 258 channels follow the current project contract: 126 hand values, followed by 132 pose values. Paths may be absolute or relative to the working directory used to run the command.
- `signer_id`: strongly recommended; include it for every row when known. The splitter will attempt a signer-disjoint 70/30 partition when all rows contain signer IDs.

Example row (use one per line; do not include the comments):

```json
{"id":"clip-001","label":"hello","signer_id":"signer-a","features":"E:/dataset/features/clip-001.npy"}
{"id":"clip-002","label":"hello","signer_id":"signer-b","features":"E:/dataset/features/clip-002.npy"}
```

Review class labels, duplicate/derivative clips, signer grouping, and held-out eligibility before preparing data. Classes with two or more examples are split across train/test; singleton classes are kept in training and are listed as having no test support. The resulting test metrics are macro-averaged over test-supported classes, and evaluation JSON records unsupported classes explicitly. If signer IDs are missing, the script uses a stratified clip split and records signer status as unknown; that is not evidence of signer-independent generalization. The `--allow-verified-split` flag is an acknowledgement that the source manifest and split eligibility have been reviewed; it does not validate the data automatically.

Prepare the arrays and split:

```powershell
python preprocessing/prepare_features.py --manifest E:\dataset\reviewed_manifest.jsonl --output data\prepared_run1 --seed 42 --allow-verified-split
```

The script writes 30x126 hand-only arrays for the Siddiqui model and 48x258 arrays for the proposed-model comparator, plus `train.jsonl`, `test.jsonl`, `labels.json`, and `split_info.json` under the selected output directory. It reads source arrays and does not alter them. It does not extract MediaPipe landmarks from raw videos; the manifest must point to already extracted 258D feature arrays. Use a new, empty output directory for each preparation run; the script refuses to overwrite a non-empty one. For the checked-in unverified cache manifest, this command is suitable only for exercising the pipeline; its split must not be used for a fair result.

### 2. Train each model

Train the Siddiqui LSTM and the proposed-model comparator separately, using the same prepared train/test partition:

```powershell
python training\train.py --data data\prepared_run1 --model siddiqui --config config\experiment.json
python training\train.py --data data\prepared_run1 --model proposed --config config\experiment.json
```

The Siddiqui run uses the baseline configuration in `config\experiment.json`. The proposed run mirrors the root model architecture and optimizer settings (AdamW, learning rate 8e-4, weight decay 1e-3, 35 epochs) without editing root files. Its checkpoint is a fresh retraining, not the pre-existing checkpoint. Checkpoints default to `checkpoints\siddiqui.pt` and `checkpoints\proposed.pt`; the trainer refuses to overwrite an existing output, so choose a new `--output` path for another run. Training histories and curves are saved alongside checkpoints and in `plots\`.

### 3. Evaluate on the held-out test samples

```powershell
python evaluation\evaluate.py --data data\prepared_run1 --checkpoint checkpoints\siddiqui.pt --model siddiqui --output results\siddiqui_metrics.json
python evaluation\evaluate.py --data data\prepared_run1 --checkpoint checkpoints\proposed.pt --model proposed --output results\proposed_metrics.json
```

Evaluation reports accuracy, macro precision/recall/F1, training time, mean inference time per sample, predictions, and a confusion matrix. WER is not calculated: these models emit one closed-set phrase class, not token sequences. Do not interpret classification accuracy as continuous sentence-translation quality.

### 4. Create comparison tables and plots

```powershell
python evaluation\compare.py --baseline results\siddiqui_metrics.json --proposed results\proposed_metrics.json --output results
```

The comparison checks that both prediction files contain the same sample IDs, then writes `results\comparison.csv`, `results\comparison.md`, accuracy/precision-recall-F1/inference-time plots, and confusion-matrix plots under `plots\`. Training/validation curves are created during each training run. The checked-in comparison table is currently a status template; generated metrics should replace status values only after a valid experiment has run.

### Current repository limitation

The repository currently has no locked test split, signer/session/source metadata is unknown, and the proposed checkpoint has no preserved historical split membership. The auxiliary 680-sample feature cache has a clip-random split, unvalidated candidate glosses, and 18 zero-padded channels. Do not treat it as a valid independent test set or use it to claim fair performance. Obtain a reviewed manifest and signer-disjoint held-out split first. Training/evaluation commands above are provided for that approved setup; the report currently records results as blocked, not measured.

## Interpretation

Accuracy, macro precision/recall/F1, confusion matrix, training and inference times are appropriate for the shared closed-set phrase-classification task. WER/CER/BLEU are not applicable to this classifier's single-label phrase output and are deliberately not synthesized. A new dataset-level result must identify dataset version, labels, split policy, counts, seed, and whether clips are signer-disjoint. No direct comparison with the paper's published figures is valid unless dataset, task, and test protocol match.
