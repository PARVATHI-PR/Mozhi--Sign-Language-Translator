"""Storage for webcam-recorded sign clips (no camera or MediaPipe imports).

Layout under the output folder (default data/recordings):
    manifest.jsonl                      one row per kept clip
    features/<signer>/<clip_id>.npy     raw [T,258] MediaPipe landmarks
    videos/<signer>/<clip_id>.mp4       only when video saving is enabled

Manifest rows match baseline_siddiqui_2024/preprocessing/prepare_features.py
(id, label, features, signer_id), so a collected set can be split
signer-disjointly and trained without conversion.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAW_FEATURES = 258
MIN_FRAMES = 6
MIN_HAND_FRACTION = 0.3


def safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", text.strip()).strip("-").lower()
    if not name:
        raise ValueError("name must contain letters or digits")
    return name[:40]


def load_vocabulary(path: str | Path) -> list[str]:
    """One phrase per line (blank lines and lines starting with # ignored), or a JSON list."""
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        phrases = [str(p).strip() for p in json.loads(text)]
    else:
        phrases = [line.strip() for line in text.splitlines()]
    phrases = [p for p in phrases if p and not p.startswith("#")]
    if len(set(phrases)) != len(phrases):
        raise ValueError("vocabulary contains duplicate phrases")
    if not phrases:
        raise ValueError("vocabulary is empty")
    return phrases


def clip_quality(features: np.ndarray) -> tuple[bool, str]:
    """Reject clips that are too short or where hands were rarely detected."""
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != RAW_FEATURES:
        return False, f"expected [T,{RAW_FEATURES}] features, got {features.shape}"
    if len(features) < MIN_FRAMES:
        return False, f"too short ({len(features)} frames)"
    hand_fraction = float(np.mean(np.any(features[:, :126] != 0, axis=1)))
    if hand_fraction < MIN_HAND_FRACTION:
        return False, f"hands visible in only {hand_fraction:.0%} of frames"
    return True, f"{len(features)} frames, hands in {hand_fraction:.0%}"


class RecordingStore:
    def __init__(self, root: str | Path, signer_id: str, session_id: str | None = None):
        self.root = Path(root)
        self.signer = safe_name(signer_id)
        self.session = session_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.manifest = self.root / "manifest.jsonl"
        (self.root / "features" / self.signer).mkdir(parents=True, exist_ok=True)

    def rows(self) -> list[dict]:
        if not self.manifest.is_file():
            return []
        return [json.loads(s) for s in self.manifest.read_text(encoding="utf-8").splitlines() if s.strip()]

    def counts(self, signer_only: bool = True) -> Counter:
        return Counter(r["label"] for r in self.rows() if not signer_only or r["signer_id"] == self.signer)

    def next_clip_id(self, label: str) -> str:
        existing = {r["id"] for r in self.rows()}
        base = f"{self.signer}_{safe_name(label)}"
        n = 1
        while f"{base}_{n:03d}" in existing:
            n += 1
        return f"{base}_{n:03d}"

    def video_path(self, clip_id: str) -> Path:
        path = self.root / "videos" / self.signer / f"{clip_id}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def save(self, label: str, features: np.ndarray, fps: float, video: Path | None = None,
             clip_id: str | None = None) -> dict:
        ok, reason = clip_quality(features)
        if not ok:
            raise ValueError(reason)
        clip_id = clip_id or self.next_clip_id(label)
        path = self.root / "features" / self.signer / f"{clip_id}.npy"
        np.save(path, np.asarray(features, dtype=np.float32))
        row = {
            "id": clip_id, "label": label, "signer_id": self.signer, "session_id": self.session,
            "features": str(path.resolve()), "frames": int(len(features)), "sample_fps": fps,
            "video": str(video.resolve()) if video else None,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def delete(self, clip_id: str) -> bool:
        rows = self.rows()
        keep = [r for r in rows if r["id"] != clip_id]
        if len(keep) == len(rows):
            return False
        for r in rows:
            if r["id"] == clip_id:
                for key in ("features", "video"):
                    if r.get(key):
                        Path(r[key]).unlink(missing_ok=True)
        self.manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        return True
