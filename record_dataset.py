"""Webcam recorder for building a larger ISL phrase dataset.

Records one clip at a time for a chosen vocabulary and signer, extracts the same
MediaPipe [T,258] landmarks the models use, and appends a row to
data/recordings/manifest.jsonl (see recording_store.py). Landmarks only are
stored by default; raw video is saved only with --save-video.

Keys in the preview window:
    SPACE   start recording (after a 3-second countdown) / stop early
    N / P   next / previous phrase
    U       undo (delete) the last clip saved in this session
    Q       quit

Example:
    python record_dataset.py --signer alice --vocab vocab6.txt --target 30
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from isl_model import frame_features, make_landmarkers
from recording_store import RecordingStore, clip_quality, load_vocabulary

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_FPS = 12.0
DEFAULT_VOCAB = PROJECT_ROOT / "baseline_siddiqui_2024" / "data" / "prepared_vocab6" / "labels.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signer", required=True, help="Short ID for the person signing (no real names needed)")
    p.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB,
                   help="Text file (one phrase per line) or JSON list; default: the 6-phrase vocabulary")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "recordings")
    p.add_argument("--target", type=int, default=30, help="Clips wanted per phrase for this signer")
    p.add_argument("--max-seconds", type=float, default=8.0, help="Auto-stop length of one clip")
    p.add_argument("--countdown", type=float, default=3.0)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--save-video", action="store_true", help="Also store raw video (contains the signer's face)")
    return p.parse_args()


def draw(frame, lines, color=(255, 255, 255), banner=(0, 0, 0)):
    h = 30 * len(lines) + 12
    cv2.rectangle(frame, (0, 0), (frame.shape[1], h), banner, -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()
    phrases = load_vocabulary(args.vocab)
    store = RecordingStore(args.output, args.signer)
    hand, pose = make_landmarkers(PROJECT_ROOT / "models")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Camera {args.camera} unavailable; check permissions or close other camera apps.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    counts = store.counts()
    index = next((i for i, p in enumerate(phrases) if counts[p] < args.target), 0)
    state, t0, last_sample = "idle", 0.0, 0.0
    frames, writer, video_path = [], None, None
    session_clips: list[str] = []
    message = "Press SPACE to record."
    window = "Mozhi recorder | SPACE record, N/P phrase, U undo, Q quit"
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                message = "Camera frame read failed."
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
                continue
            now = time.monotonic()
            phrase = phrases[index]
            if state == "countdown" and now - t0 >= args.countdown:
                state, t0, frames = "recording", now, []
                if args.save_video:
                    video_path = store.video_path(store.next_clip_id(phrase))
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), SAMPLE_FPS,
                                             (bgr.shape[1], bgr.shape[0]))
            if state == "recording" and now - last_sample >= 1.0 / SAMPLE_FPS:
                rgb = cv2.cvtColor(cv2.resize(bgr, (640, 360)), cv2.COLOR_BGR2RGB)
                frames.append(frame_features(rgb, hand, pose, int(now * 1000)))
                last_sample = now
                if writer is not None:
                    writer.write(bgr)
            stop = state == "recording" and now - t0 >= args.max_seconds

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if state == "idle":
                    state, t0 = "countdown", now
                elif state == "recording":
                    stop = True
                else:
                    state = "idle"
            if state == "idle" and key in (ord("n"), ord("p")):
                index = (index + (1 if key == ord("n") else -1)) % len(phrases)
                message = "Press SPACE to record."
            if state == "idle" and key == ord("u") and session_clips:
                clip = session_clips.pop()
                message = f"Deleted {clip}." if store.delete(clip) else "Nothing to undo."
                counts = store.counts()

            if stop:
                state = "idle"
                if writer is not None:
                    writer.release(); writer = None
                feats = np.asarray(frames, dtype=np.float32).reshape(-1, 258)
                good, reason = clip_quality(feats)
                if good:
                    row = store.save(phrase, feats, SAMPLE_FPS, video_path,
                                     clip_id=video_path.stem if video_path else None)
                    session_clips.append(row["id"])
                    counts = store.counts()
                    message = f"Saved {row['id']} ({reason})."
                    if counts[phrase] >= args.target:
                        index = next((i for i, p in enumerate(phrases) if counts[p] < args.target), index)
                else:
                    if video_path:
                        video_path.unlink(missing_ok=True)
                    message = f"Discarded: {reason}. Try again."
                video_path = None

            view = cv2.flip(bgr, 1)  # mirror only the preview, never the saved data
            done = sum(min(counts[p], args.target) for p in phrases)
            lines = [f"Phrase {index + 1}/{len(phrases)}: {phrase}",
                     f"This signer: {counts[phrase]}/{args.target} clips | total {done}/{args.target * len(phrases)}"]
            color, banner = (255, 255, 255), (0, 0, 0)
            if state == "countdown":
                lines.append(f"Get ready... {max(0.0, args.countdown - (now - t0)):.0f}")
                banner = (0, 120, 200)
            elif state == "recording":
                lines.append(f"RECORDING {now - t0:.1f}s - SPACE to stop")
                banner = (0, 0, 180)
            else:
                lines.append(message)
            cv2.imshow(window, draw(view, lines, color, banner))
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        hand.close(); pose.close()
        cv2.destroyAllWindows()
    counts = store.counts()
    print("Clips for signer", store.signer, {p: counts[p] for p in phrases})
    print("Manifest:", store.manifest)


if __name__ == "__main__":
    main()
