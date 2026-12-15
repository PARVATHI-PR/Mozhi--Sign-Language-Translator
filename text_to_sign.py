"""Text-to-Sign direction (Siddiqui et al. 2024, "Text input to Sign Module").

The paper converts typed text into sign media by searching local storage for a
stored sign video/GIF and playing it with OpenCV. This module does the same with
the ISL-CSLRT corpus already used for training:

  1. Build (once) a local index of available sign media:
       * sentence videos:  Videos_Sentence_Level/<phrase>/*.mp4
       * word media:       Frames_Word_Level/<WORD>/*.jpg  (or any folder of
                           videos/images named after a word)
     The index is cached in artifacts/sign_media_index.json so later lookups
     do not rescan the dataset.
  2. Look up text: exact phrase -> close phrase match -> word-by-word media.
     Words with no stored media are reported, never invented.
  3. Play the result with OpenCV (videos played, image folders shown as a
     slideshow), or just print the plan with --no-play.

The media are dataset recordings; they are shown as reference examples and are
not validated ISL instruction.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_INDEX = Path(__file__).resolve().parent / "artifacts" / "sign_media_index.json"
PHRASE_MATCH_CUTOFF = 0.85


def normalize(text: str) -> str:
    text = text.casefold().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _media_files(folder: Path) -> tuple[list[str], list[str]]:
    videos, images = [], []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in VIDEO_EXTS:
            videos.append(str(p))
        elif p.suffix.lower() in IMAGE_EXTS:
            images.append(str(p))
    return videos, images


def _find_dir(root: Path, name: str) -> Path | None:
    for candidate in (root / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus" / name,
                      root / "ISL_CSLRT_Corpus" / name, root / name):
        if candidate.is_dir():
            return candidate
    return None


def build_index(dataset_root: str | Path) -> dict:
    root = Path(dataset_root)
    index = {"dataset_root": str(root.resolve()), "phrases": {}, "words": {}}
    sentences = _find_dir(root, "Videos_Sentence_Level")
    if sentences:
        for folder in sorted(p for p in sentences.iterdir() if p.is_dir()):
            videos, _ = _media_files(folder)
            if videos:
                index["phrases"][normalize(folder.name)] = {"label": folder.name, "videos": videos}
    for word_dir_name in ("Frames_Word_Level", "Videos_Word_Level"):
        words = _find_dir(root, word_dir_name)
        if not words:
            continue
        for folder in sorted(p for p in words.iterdir() if p.is_dir()):
            videos, images = _media_files(folder)
            if videos or images:
                entry = index["words"].setdefault(normalize(folder.name), {"label": folder.name, "videos": [], "images": []})
                entry["videos"] += videos
                entry["images"] += images
    if not index["phrases"] and not index["words"]:
        raise FileNotFoundError(f"No sentence or word sign media found under {root}")
    return index


def load_or_build_index(dataset_root: str | Path | None, index_path: Path = DEFAULT_INDEX,
                        rebuild: bool = False) -> dict:
    if index_path.is_file() and not rebuild:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if dataset_root is None or Path(index["dataset_root"]) == Path(dataset_root).resolve():
            return index
    if dataset_root is None:
        raise FileNotFoundError("No cached sign-media index; pass --dataset to build one.")
    index = build_index(dataset_root)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    return index


@dataclass
class SignPlan:
    text: str
    mode: str  # "phrase", "words", or "none"
    items: list[dict] = field(default_factory=list)  # {"token", "kind", "path(s)"}
    missing: list[str] = field(default_factory=list)
    matched_phrase: str | None = None
    similarity: float | None = None


def text_to_sign(text: str, index: dict, cutoff: float = PHRASE_MATCH_CUTOFF) -> SignPlan:
    query = normalize(text)
    plan = SignPlan(text=text, mode="none")
    if not query:
        return plan
    phrases = index.get("phrases", {})
    best = query if query in phrases else None
    score = 1.0 if best else None
    if best is None and phrases:
        close = difflib.get_close_matches(query, list(phrases), n=1, cutoff=cutoff)
        if close:
            best = close[0]
            score = difflib.SequenceMatcher(None, query, best).ratio()
    if best is not None:
        entry = phrases[best]
        plan.mode, plan.matched_phrase, plan.similarity = "phrase", entry["label"], round(score, 3)
        plan.items.append({"token": entry["label"], "kind": "video", "path": entry["videos"][0]})
        return plan
    words = index.get("words", {})
    for token in query.split():
        entry = words.get(token) or words.get(token.rstrip("s"))
        if entry is None:
            plan.missing.append(token)
        elif entry["videos"]:
            plan.items.append({"token": token, "kind": "video", "path": entry["videos"][0]})
        else:
            plan.items.append({"token": token, "kind": "images", "paths": entry["images"][:8]})
    plan.mode = "words" if plan.items else "none"
    return plan


def play(plan: SignPlan, window: str = "Text to Sign | press Q to stop") -> None:
    import cv2
    import numpy as np

    def show(frame, caption):
        frame = cv2.resize(frame, (800, int(800 * frame.shape[0] / max(1, frame.shape[1]))))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(frame, caption, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(window, frame)
        return (cv2.waitKey(33) & 0xFF) != ord("q")

    try:
        for item in plan.items:
            if item["kind"] == "video":
                cap = cv2.VideoCapture(item["path"])
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if not show(frame, item["token"]):
                        cap.release(); return
                cap.release()
            else:
                for path in item["paths"]:
                    frame = cv2.imread(path)
                    if frame is None:
                        continue
                    for _ in range(12):
                        if not show(frame, item["token"]):
                            return
        if plan.missing:
            blank = np.zeros((360, 800, 3), dtype=np.uint8)
            for _ in range(60):
                if not show(blank, "No stored sign for: " + ", ".join(plan.missing)):
                    return
    finally:
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Show stored ISL sign media for typed English text.")
    p.add_argument("text", nargs="*", help="Text to convert. Omit for an interactive prompt.")
    p.add_argument("--dataset", help="ISL-CSLRT dataset folder (needed the first time to build the index)")
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--rebuild-index", action="store_true")
    p.add_argument("--no-play", action="store_true", help="Print the lookup plan only")
    a = p.parse_args()
    index = load_or_build_index(a.dataset, a.index, a.rebuild_index)
    print(f"Index: {len(index['phrases'])} phrases, {len(index['words'])} words")
    queries = [" ".join(a.text)] if a.text else iter(lambda: input("Text (blank to quit): "), "")
    for query in queries:
        plan = text_to_sign(query, index)
        print(json.dumps(plan.__dict__, ensure_ascii=False, indent=1))
        if not a.no_play and plan.items:
            play(plan)


if __name__ == "__main__":
    main()
