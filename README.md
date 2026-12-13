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

The demo opens a small control panel and a separate live camera preview. Use **Start recognition**, **Stop recognition**, **Clear / Reset**, and **Exit** in the control panel; press **Q** in the preview to exit as well. Webcam permissions must be enabled in Windows.

Until confidence has been calibrated on a signer-disjoint development set, predictions are shown as uncalibrated candidates and English output is withheld. The application preserves the 48-frame, 258-feature model contract and does not claim that its live rolling window is equivalent to offline whole-clip resampling. Unsupported signing cannot currently be reliably distinguished from one of the known phrase classes.

Optional CSV logging requires explicit consent and stores prediction/timing data only, never video:

```powershell
.\.venv\Scripts\python.exe live_translate.py --log-csv reports\phase9\session.csv --consent-to-log
```

The application writes a latency summary to `reports/phase9/last_run_latency.json` on exit. Treat it as a measured run artifact; no latency claim is made until you run it on the target computer with a working camera.

## Limits

The corpus has only a few clips per phrase and seven signers. The built-in validation split holds out clips, not signers, so its accuracy can overstate real-world performance. The 48-frame classifier emits whole phrase labels at a time. It is a local research/demo prototype, not a dependable interpreter. For continuous word-level translation, train a temporal gloss recognizer with aligned annotations and validate on signers excluded from training.
