# Mozhi continuous sign recognition: optimization and execution manual

This folder is an isolated research run for the CNN-BiGRU-CTC continuous sign-to-gloss model. It does not change the root application, baseline checkpoints, or source preprocessing. All new model selection uses the duplicate-filtered **train/dev** cache only. The historical test partition was not copied into `data_v3` and no new test evaluation was performed.

## Result at a glance

The best candidate is `checkpoints/best_validation_candidate.pt` (one-layer BiGRU, 258D hands+pose, LR 2e-4). On 96 development clips it has WER 82.94%, CER 81.04%, derived `1-WER` gloss score 17.06%, and exact sequence accuracy 0%. It outputs `I YOU` for every dev clip. Its train WER is 83.00% (derived score 17.00%), a train-dev difference of -0.06 percentage points; the small gap reflects the constant-output failure, not demonstrated generalization. The >98.5% target was not reached.

Masked train-only feature standardization and standardization plus three missingness flags were each tested for 10 epochs. Their dev WERs were 88.82% and 89.12%; they predict `YOU` for 95/96 and 96/96 dev clips, respectively. These did not improve the baseline. Full metrics, configs, train/dev histories, per-token reports, and confusion artifacts are in `experiment_results.csv`, `results/`, and `plots/`.

These are exploratory gloss-sequence scores against unvalidated candidate gloss strings, not phrase-class accuracy, frame accuracy, English translation accuracy, test performance, or signer-independent performance. Signer IDs are unavailable. The old historical test has already been scored in a previous experiment, so it cannot serve as an untouched final test.

## Requirements and paths (Windows PowerShell)

Commands below assume the project layout:

```text
E:\sign_language\work\
  .venv\
  kd_mslrt_experiment\_run_data\
  model_optimization\
```

From a new PowerShell session, reuse the workspace environment already used for the experiments:

```powershell
Set-Location E:\sign_language\work\model_optimization
..\.venv\Scripts\Activate.ps1
python --version
python -c "import torch,numpy,matplotlib; print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
```

The recorded runs used the workspace `.venv` and CPU-only PyTorch. The packages are already installed in that environment, so pip is not needed for a rerun. If a fresh environment is genuinely required, use a longer download timeout; PyTorch can be a large download and a network timeout is not a training error:

```powershell
Set-Location E:\sign_language\work
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip --default-timeout=180 install --retries 5 -r model_optimization\requirements.txt
Set-Location model_optimization
```

Use a Python/PyTorch combination supported by your machine. CUDA is optional; GPU and CPU run times are not directly comparable. Training runs fix Python, NumPy, and PyTorch seeds, but GPU kernels may not be bitwise deterministic.

## Reproduce the current experiments

The checked-in `data_v3` cache has 482 train and 96 dev clips, `features_hp` arrays with shape `[48,258]`, and a 167-token vocabulary. It contains no test split. To rebuild a fresh de-duplicated cache from the source features (use a new, empty output directory):

```powershell
python src\audit_data.py --cache ..\kd_mslrt_experiment\_run_data --output results
python src\prepare_data.py --cache ..\kd_mslrt_experiment\_run_data --output data_rebuild_01
```

To witness a fair rerun, train the two-layer baseline and the one-layer selected architecture with fresh experiment IDs. In PowerShell, create fresh configs like this (the `_dedup` suffix lets the summary recognize these runs as using the de-duplicated cache):

```powershell
$base = Get-Content configs\dedup_base.json -Raw | ConvertFrom-Json
$base.experiment_id = 'manual_base_01_dedup'
[IO.File]::WriteAllText((Join-Path (Get-Location) 'configs\manual_base_01.json'), ($base | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))

$best = Get-Content configs\dedup_lr2e4_bigru1.json -Raw | ConvertFrom-Json
$best.experiment_id = 'manual_best_01_dedup'
[IO.File]::WriteAllText((Join-Path (Get-Location) 'configs\manual_best_01.json'), ($best | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))

python src\train.py --config configs\manual_base_01.json --data data_v3 --output checkpoints\manual_base_01.pt
python src\evaluate.py --checkpoint checkpoints\manual_base_01.pt --data data_v3 --split train --output results\manual_base_01_dedup_train.json
python src\evaluate.py --checkpoint checkpoints\manual_base_01.pt --data data_v3 --split dev --output results\manual_base_01_dedup_dev.json

python src\train.py --config configs\manual_best_01.json --data data_v3 --output checkpoints\manual_best_01.pt
python src\evaluate.py --checkpoint checkpoints\manual_best_01.pt --data data_v3 --split train --output results\manual_best_01_dedup_train.json
python src\evaluate.py --checkpoint checkpoints\manual_best_01.pt --data data_v3 --split dev --output results\manual_best_01_dedup_dev.json

python src\summarize_experiments.py
```

Each `train.py` run prints one JSON line per epoch with train/dev CTC loss and dev WER/CER; it saves the best-dev-loss checkpoint, history, and loss/error curves. Training the two models takes about 1–2 minutes total on the recorded CPU environment. The final summary and plots update after the last command.

To run the feature ablations (fit normalization statistics on train only, then apply the exact statistics to dev):

```powershell
python src\prepare_feature_ablation.py --source data_v3 --output data_v4_features
python src\train.py --config configs\norm_ablation.json --data data_v4_features --output checkpoints\norm_manual_01.pt
python src\evaluate.py --checkpoint checkpoints\norm_manual_01.pt --data data_v4_features --split train --output results\norm_manual_01_train.json
python src\evaluate.py --checkpoint checkpoints\norm_manual_01.pt --data data_v4_features --split dev --output results\norm_manual_01_dev.json

python src\train.py --config configs\normmask_ablation.json --data data_v4_features --output checkpoints\normmask_manual_01.pt
python src\evaluate.py --checkpoint checkpoints\normmask_manual_01.pt --data data_v4_features --split train --output results\normmask_manual_01_train.json
python src\evaluate.py --checkpoint checkpoints\normmask_manual_01.pt --data data_v4_features --split dev --output results\normmask_manual_01_dev.json
```

Both data preparation and training guard against overwriting non-empty outputs. For another repeat, change the ID and checkpoint filename (for example, `_02`). Keep the train/dev data and seed fixed when comparing architecture changes.

Regenerate the comparison table/plots after all evaluation JSONs have been written:

```powershell
python src\summarize_experiments.py
```

To recalculate greedy training-split scores for a group of checkpoints in batches, without beam-search overhead:

```powershell
$checkpoints = Get-ChildItem checkpoints -Filter '*_dedup.pt' | ForEach-Object { $_.FullName }
python src\evaluate_train_metrics.py --data data_v3 --checkpoints $checkpoints
```

The summary reads development JSONs matching `*_dev.json` and the corresponding training JSONs when available. It writes `experiment_results.csv`, `results/experiment_summary.json`, and comparison plots. Metrics marked `1-WER` are gloss-token accuracy derived from edit rate; this is not exact-sequence accuracy. Precision/recall/F1 use edit-aligned gloss token counts. The confusion matrix includes insertion/deletion categories because CTC provides sequence labels, not frame-aligned glosses.

## Use the candidate for one feature sequence

The standalone predictor expects a finite NumPy array `[T,258]` using the same MediaPipe Hands+Pose channel order used for training. It resamples to 48 frames and prints greedy and width-10 prefix-beam gloss hypotheses:

```powershell
python src\predict.py --features PATH_TO_FEATURES.npy --checkpoint checkpoints\best_validation_candidate.pt
```

This checkpoint is a research artifact, not a deployable live translator. The existing live application expects a phrase classifier and cannot load this CTC model directly. Integration needs validated gloss references and vocabulary, an online temporal feature buffer that matches training, and evaluation on new signer-held-out videos.

## Manifest use for the separate phrase classifier

The separate phrase-classification preparation script expects JSONL objects with `id`, `label`, and `features`. The existing manifest is `..\baseline_siddiqui_2024\data\source_manifest.jsonl`; its feature paths are relative to the workspace root and point to `[48,258]` NumPy files. It has 680 rows, and signer IDs were unavailable, so `signer_id` is omitted. This is an **unverified provenance manifest**, not a reviewed signer-disjoint split. In PowerShell, run the phrase-classifier scaffold from its own folder and pass the manifest path explicitly; do not point it to a made-up `E:\data\reviewed_manifest.jsonl`:

```powershell
Set-Location E:\sign_language\work\baseline_siddiqui_2024
..\.venv\Scripts\python.exe preprocessing\prepare_features.py --manifest data\source_manifest.jsonl --output data\prepared_run_01 --seed 42 --allow-verified-split
```

That acknowledgement flag only permits the script to make a clip split; it does not verify signer identity, labels, or test integrity. It can fail if the input manifest has a singleton label or the output directory already contains files. Use a new output folder and inspect `data\source_manifest_status.json` first. Do not present the resulting clip-random split as a signer-independent evaluation. This phrase-classifier pipeline is distinct from the CTC experiments above.

## Main limitations and next useful work

The current model's near-constant outputs and severe deletion/substitution rates are the immediate bottleneck. Dataset labels are candidate glosses, class supports are small (1–9 clips per phrase), signer/session IDs are missing, and many frames have no detected hands. Facial landmarks are absent from the extractor. Normalization and missingness flags did not solve the collapse; the tested beam decoder also did not meaningfully improve the selected candidate. Further tuning on these labels cannot establish unseen-signer performance. The next high-value step is to validate the phrase/gloss targets, obtain signer/session/source IDs, resolve derivative-video duplicates, and make a locked signer-disjoint split with a genuinely untouched test set. Then train and tune on train/dev, and evaluate the test once.
