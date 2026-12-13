"""Small, testable helpers for the webcam demo's safety and timing gates."""
from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path


def load_calibrated_threshold(config_path: str | Path, checkpoint_path: str | Path) -> float | None:
    """Return a threshold only when a matching dev/OOV calibration is documented."""
    path = Path(config_path)
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        threshold = config.get("confidence_threshold")
        checkpoint_hash = config.get("checkpoint_sha256")
        if config.get("status") != "CALIBRATED":
            return None
        if not config.get("development_signer_disjoint") or not config.get("oov_examples_evaluated"):
            return None
        if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
            return None
        if not isinstance(checkpoint_hash, str) or not checkpoint_hash:
            return None
        import hashlib
        actual_hash = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
        return float(threshold) if actual_hash == checkpoint_hash else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def landmark_status(features) -> tuple[bool, bool]:
    """Return whether any hand and any pose channels are present in one frame."""
    import numpy as np
    frame = np.asarray(features)
    if frame.shape != (258,):
        return False, False
    return bool(np.any(frame[:126] != 0)), bool(np.any(frame[126:] != 0))


class PredictionStabilizer:
    """Existing six-window consensus rule; consensus is not confidence calibration."""
    def __init__(self, window: int = 6, votes: int = 4):
        if window < 1 or not 1 <= votes <= window:
            raise ValueError("votes must be between 1 and window")
        self.window = window
        self.votes = votes
        self.items = deque(maxlen=window)

    def clear(self) -> None:
        self.items.clear()

    def add(self, label: str, confidence: float) -> tuple[str | None, float | None, int]:
        self.items.append((label, float(confidence)))
        if len(self.items) < self.window:
            return None, None, 0
        counts = Counter(item[0] for item in self.items)
        label, count = counts.most_common(1)[0]
        if count < self.votes:
            return None, None, count
        scores = [score for predicted, score in self.items if predicted == label]
        return label, sum(scores) / len(scores), count


class UniquePhraseEmitter:
    """Allow a phrase to enter the session transcript once until reset."""
    def __init__(self):
        self.emitted: set[str] = set()

    def clear(self) -> None:
        self.emitted.clear()

    def claim(self, phrase: str) -> bool:
        if phrase in self.emitted:
            return False
        self.emitted.add(phrase)
        return True


class UniquePhraseEmitter:
    """Allow a phrase to enter the session transcript once until reset."""
    def __init__(self):
        self.emitted: set[str] = set()

    def clear(self) -> None:
        self.emitted.clear()

    def claim(self, phrase: str) -> bool:
        if phrase in self.emitted:
            return False
        self.emitted.add(phrase)
        return True


class LatencyProfiler:
    def __init__(self, max_samples: int = 1000):
        self.values = {key: deque(maxlen=max_samples) for key in
                       ("capture_ms", "landmark_ms", "preprocess_ms", "inference_ms",
                        "translation_ms", "end_to_end_ms")}

    def add(self, **measurements: float) -> None:
        for key, value in measurements.items():
            if key in self.values:
                self.values[key].append(max(0.0, float(value)))

    def summary(self) -> dict:
        import numpy as np
        result = {}
        for key, values in self.values.items():
            arr = np.asarray(values, dtype=float)
            result[key] = {
                "count": int(arr.size),
                "mean": float(arr.mean()) if arr.size else None,
                "p95": float(np.percentile(arr, 95)) if arr.size else None,
            }
        result["captured_at_monotonic"] = time.monotonic()
        return result
