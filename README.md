# Mozhi — ISL phrase-recognition prototype

This project trains a lightweight webcam model from sentence-level videos in the Kaggle ISL-CSLRT dataset. Each dataset clip is labelled with a complete English phrase, so the model predicts one of the recorded phrases from a sliding webcam window; it does **not** recognize arbitrary signs or compose unseen sentences word by word.

Mozhi is currently a **Python desktop prototype**, not a web application. The webcam interface uses Tk controls and an OpenCV preview; model inference and MediaPipe run locally in Python. No browser frontend or backend API is integrated yet. The Lovable UI integration plan is documented in `reports/ui_integration_plan.md`. Its GitHub source requires authentication in this session, so the reference components and assets have not yet been inspected or copied.

The requested Home, Learn ISL, Practice, and About pages are not implemented. No verified sign demonstration media is included, so learning and practice examples must not be presented as authentic ISL instruction until reviewed resources are supplied.

## Windows setup

Open PowerShell in this project folder. The project-local `.venv` was created with Python 3.12 and its free dependencies have been installed. To recreate it, install Python 3.12 with PATH enabled, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
\.venv\Scripts\python.exe -m pip install --upgrade pip
\.venv\Scripts\python.exe -m pip install -r requirements.txt
\.venv\Scripts\python.exe download_models.py
```

## Train

```powershell
\.venv\Scripts\python.exe train_model.py --dataset "<dataset-version-directory>" --epochs 35
```

Training on the provided dataset has completed. It extracted 687 videos across 101 sentence labels and saved `artifacts\isl_gru.pt` and `artifacts\labels.json`; best held-out clip accuracy was 9.4%. This is a weak baseline, not reliable translation. The validation clips share signers with training clips, so the score does not establish generalization to new signers. To train again, this CPU extraction/training takes a while. For a quick pipeline check, use `--limit-per-class 2`; that is only a smoke-sized model and should not be presented as accurate.

## Start the webcam demo

```powershell
.\.venv\Scripts\python.exe live_translate.py
```

The app uses the 100-phrase MSKA ensemble in `artifacts/isl_v2.pt` (47.5% on 204 test clips, see `baseline_siddiqui_2024/results/ACCURACY_RESULTS.md`). Sign one phrase, then lower your hands: one second without visible hands ends the phrase and shows the answer. Expect wrong answers often, and more so for signers who are not in the training data. `--model gru` runs the previous model instead.

The demo opens a small control panel and a separate live camera preview. Use **Start recognition**, **Stop recognition**, **Clear / Reset**, and **Exit** in the control panel; press **Q** in the preview to exit as well. Webcam permissions must be enabled in Windows.

Until confidence has been calibrated on a signer-disjoint development set, predictions are shown as uncalibrated candidates and English output is withheld. The application preserves the 48-frame, 258-feature model contract and does not claim that its live rolling window is equivalent to offline whole-clip resampling. Unsupported signing cannot currently be reliably distinguished from one of the known phrase classes.

Optional CSV logging requires explicit consent and stores prediction/timing data only, never video:

```powershell
.\.venv\Scripts\python.exe live_translate.py --log-csv reports\phase9\session.csv --consent-to-log
```

The application writes a latency summary to `reports/phase9/last_run_latency.json` on exit. Treat it as a measured run artifact; no latency claim is made until you run it on the target computer with a working camera.

## Collect more data (route to higher accuracy)

The corpus has only ~4-5 training clips per phrase, which caps accuracy (see
`baseline_siddiqui_2024/results/ACCURACY_RESULTS.md`). `record_dataset.py` records
new clips from the webcam for a fixed vocabulary and stores the same 48x258-style
MediaPipe landmarks the models use, tagged with a signer ID.

```powershell
.\.venv\Scripts\python.exe record_dataset.py --signer s01 --target 30
```

- Default vocabulary: the 6 phrases in `baseline_siddiqui_2024/data/prepared_vocab6/labels.json`. Use `--vocab my_phrases.txt` (one phrase per line) for another set.
- Keys: **SPACE** record (3 s countdown; SPACE again stops early, 8 s auto-stop), **N/P** next/previous phrase, **U** undo last clip, **Q** quit. Clips where hands are visible in under 30% of frames are discarded automatically.
- Output: `data/recordings/manifest.jsonl` plus landmark arrays. Video is saved only with `--save-video`. `data/recordings/` is git-ignored: recordings are personal data, so get each signer's consent and don't commit them.
- Record **several signers** (use a different `--signer` ID for each person, at least 3, ideally 5+) and vary lighting, clothing and distance from the camera.

Train and evaluate on held-out signers (run from `baseline_siddiqui_2024`):

```powershell
python preprocessing\prepare_features.py --manifest ..\data\recordings\manifest.jsonl --output data\prepared_recorded --allow-verified-split
python training\train_v2.py --data data\prepared_recorded --cv 4 --seeds 1 --mirror-p 0 --mixup 0
python training\train_v2.py --data data\prepared_recorded --seeds 5 --mirror-p 0 --mixup 0 --output checkpoints\proposed_v2_recorded.pt
python evaluation\evaluate.py --data data\prepared_recorded --checkpoint checkpoints\proposed_v2_recorded.pt --model proposed_v2 --output results\recorded\proposed_v2_metrics.json
```

Because every manifest row has a `signer_id`, `prepare_features.py` makes a **signer-disjoint** 70/30 split: test signers never appear in training. To use the result in the webcam app, copy the checkpoint to `artifacts\isl_v2.pt`.

## Limits

The corpus has only a few clips per phrase and seven signers. The built-in validation split holds out clips, not signers, so its accuracy can overstate real-world performance. The 48-frame classifier emits whole phrase labels at a time. It is a local research/demo prototype, not a dependable interpreter. For continuous word-level translation, train a temporal gloss recognizer with aligned annotations and validate on signers excluded from training.
