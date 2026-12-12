from pathlib import Path
import csv, json
import sys
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isl_model import sentence_folders

ROOT = Path(r"C:\Users\PARVATHI PR\.cache\kagglehub\datasets\drblack00\isl-csltr-indian-sign-language-dataset\versions\1")
OUT = Path(__file__).parent
VIDEO_ROOT = sentence_folders(ROOT)
labels = json.loads(Path("artifacts/labels.json").read_text(encoding="utf-8"))
rows = []
for folder in sorted((p for p in VIDEO_ROOT.iterdir() if p.is_dir()), key=lambda p: p.name):
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    videos = [p for p in files if p.suffix.lower() in {".mp4", ".mov", ".avi"}]
    unreadable = []
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened(): unreadable.append(str(path))
        cap.release()
    rows.append({"class_name": folder.name,
        "class_id": labels.index(folder.name) if folder.name in labels else "MISSING",
        "video_count": len(videos), "unreadable_count": len(unreadable),
        "unexpected_file_count": len([p for p in files if p.suffix.lower() not in {".mp4", ".mov", ".avi"}]),
        "empty_class": len(videos) == 0,
        "label_present": folder.name in labels,
        "label_mismatch": folder.name not in labels,
        "unreadable_paths": " | ".join(unreadable)})
with (OUT / "dataset_inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("classes", len(rows), "videos", sum(r["video_count"] for r in rows),
      "unreadable", sum(r["unreadable_count"] for r in rows))
