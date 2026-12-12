from pathlib import Path
import csv, json, sys
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from isl_model import sentence_folders, make_landmarkers, video_sequence
from train_model import SentenceGRU
OUT = Path(__file__).parent
previous_path = OUT / "predictions.csv"
previous = {}
if previous_path.exists():
    with previous_path.open(encoding="utf-8-sig", newline="") as f:
        previous = {r["clip_id"]: (r["predicted_label"], float(r["confidence"])) for r in csv.DictReader(f)}
DATA = Path(r"C:\Users\PARVATHI PR\.cache\kagglehub\datasets\drblack00\isl-csltr-indian-sign-language-dataset\versions\1")
video_root = sentence_folders(DATA)
checkpoint = torch.load(ROOT / "artifacts/isl_gru.pt", map_location="cpu", weights_only=False)
labels = json.loads((ROOT / "artifacts/labels.json").read_text(encoding="utf-8"))
assert checkpoint["classes"] == labels
selected = []
for label in labels:
    vids = sorted(p for p in (video_root / label).rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi"})
    if vids: selected.append((label, vids[0]))
    if len(selected) == 30: break
manifest = []
for i, (label, path) in enumerate(selected):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    manifest.append({"clip_id": f"P1-{i+1:03d}", "video_path": str(path.resolve()), "expected_class": label,
        "expected_label": label, "dataset_split": "unknown_original_project_split", "signer_id": "unknown",
        "duration_seconds": frames / fps if fps else "", "frame_count": frames})
def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
write_csv(OUT / "evaluation_manifest.csv", manifest)
model = SentenceGRU(len(labels)); model.load_state_dict(checkpoint["state_dict"]); model.eval()
hand, pose = make_landmarkers(ROOT / "models"); predictions = []
try:
    for i, row in enumerate(manifest):
        x = video_sequence(Path(row["video_path"]), hand, pose)
        with torch.no_grad(): probs = torch.softmax(model(torch.from_numpy(x[None])), 1)[0]
        conf, idx = probs.max(0); pred = labels[int(idx)]
        predictions.append({**row, "predicted_label": pred, "confidence": float(conf), "correct": pred == row["expected_label"], "error_notes": ""})
        print(f"{i+1}/30 {row['clip_id']}", flush=True)
finally:
    hand.close(); pose.close()
write_csv(OUT / "predictions.csv", predictions)
matrix = np.zeros((len(labels), len(labels)), dtype=int)
for p in predictions: matrix[labels.index(p["expected_label"]), labels.index(p["predicted_label"])] += 1
with (OUT / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["expected\\predicted"] + labels)
    for i, label in enumerate(labels): w.writerow([label] + matrix[i].tolist())
print("N", len(predictions), "correct", sum(p["correct"] for p in predictions), flush=True)
if previous:
    exact = all(previous.get(p["clip_id"], (None,))[0] == p["predicted_label"] for p in predictions)
    max_delta = max(abs(previous[p["clip_id"]][1] - p["confidence"]) for p in predictions if p["clip_id"] in previous)
    print("REPEAT_IDENTICAL_LABELS", exact, "MAX_CONFIDENCE_DELTA", max_delta, flush=True)
