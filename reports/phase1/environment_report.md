# Phase 1 environment report

Captured: 2026-12-12 (client date). No dependency installation or upgrade was performed.

| Parameter | Observed value |
|---|---|
| Git revision | `f2039d5c3106b81e6248acbdece5c16a177180ab` |
| Branch / worktree | `main`; untracked `README_MODEL.md`, `ReliefPrior_Deep_Research_Report.md`, and `plan.md` existed at inspection time |
| OS | Windows 11, build `10.0.26200` (platform reports `Windows-11-10.0.26200-SP0`) |
| Python | 3.12.10, `E:\sign_language\work\.venv\Scripts\python.exe` |
| PyTorch | 2.14.0+cpu |
| OpenCV | 5.0.0 (`cv2` import succeeds) |
| MediaPipe | 0.10.35 |
| NumPy | 2.5.3 |
| KaggleHub | Not installed in this venv; dataset cache is present locally |
| Requirements file | MediaPipe >=0.10.20,<0.11; OpenCV >=4.9; NumPy >=1.26; PyTorch >=2.2 |
| Dataset | ISL-CSLRT, cache version folder `C:\Users\PARVATHI PR\.cache\kagglehub\datasets\drblack00\isl-csltr-indian-sign-language-dataset\versions\1` |
| Sentence video root | `...\ISL_CSLRT_Corpus\ISL_CSLRT_Corpus\Videos_Sentence_Level` |
| Checkpoint | `artifacts\isl_gru.pt` (2,573,281 bytes) |
| Labels | `artifacts\labels.json` (2,628 bytes; 101 ordered labels) |
| MediaPipe models | `models\hand_landmarker.task`; `models\pose_landmarker_lite.task` |
| Training entry point | `train_model.py`; README command: `python train_model.py --dataset '<dataset-version-folder>' --epochs 35` |
| Inference entry point | `live_translate.py`; README command: `python live_translate.py` |
| Device | CPU-only PyTorch build; CUDA not available through this environment |
| Camera probe | OpenCV DirectShow camera index 0 did not open; live comparison could not be performed |

The old installation notes mention Python 3.14, missing OpenCV, an incorrect `pip install cv2`, and a path escape issue. The current project venv is Python 3.12.10 and imports `cv2` successfully. `dataset_import.py` is a KaggleHub downloader and cannot run in this venv because KaggleHub is absent; the cached dataset itself is accessible. The specific historical path-escape issue was not reproduced during this phase.

## Commands used

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import cv2, torch, mediapipe as mp, numpy as np; print(cv2.__version__, torch.__version__, mp.__version__, np.__version__)"
.\.venv\Scripts\python.exe reports\phase1\collect_inventory.py
.\.venv\Scripts\python.exe reports\phase1\evaluate_fixed_sample.py
.\.venv\Scripts\python.exe reports\phase1\summarize.py
.\.venv\Scripts\python.exe -c "import cv2; c=cv2.VideoCapture(0,cv2.CAP_DSHOW); print(c.isOpened()); c.release()"
```

The fixed-sample evaluator was executed three times. The final execution compared its predictions and confidence values against the previous run; predicted labels matched for all 30 clips and maximum confidence delta was 0.0.
