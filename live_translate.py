"""Webcam demo for the existing closed-vocabulary ISL phrase classifier.

Uses MediaPipe -> 48x258 landmark features -> the improved ensemble in
artifacts/isl_v2.pt (one prediction per signed phrase), or the legacy
SentenceGRU on a rolling window with --model gru.
Without a matching signer-disjoint calibration, predictions remain candidates
and translation is withheld.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import time

import cv2
import numpy as np
import torch

from isl_model import SEQ_LEN, FEATURES, frame_features, load_labels, make_landmarkers, resample
from live_support import (LatencyProfiler, PhraseSegmenter, PredictionStabilizer, UniquePhraseEmitter,
                          landmark_status, load_calibrated_threshold)
from train_model import SentenceGRU
from translation.phrase_lookup import PhraseLookupTranslator

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_FPS = 12.0
V2_CHECKPOINT = PROJECT_ROOT / "artifacts" / "isl_v2.pt"


def load_recognizer(choice: str):
    """Return (model, labels, checkpoint_path, preprocess) for the selected recognizer.

    preprocess maps the raw [48,258] window to the model input. The improved v2
    ensemble uses the normalized feature transform; the legacy GRU uses raw values.
    """
    if choice in ("auto", "v2") and V2_CHECKPOINT.is_file():
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "baseline_siddiqui_2024"))
        from models.proposed_v2 import load_ensemble
        from preprocessing.landmark_norm import transform
        checkpoint = torch.load(V2_CHECKPOINT, map_location="cpu", weights_only=False)
        if checkpoint.get("raw_features") != FEATURES or checkpoint.get("seq_len") != SEQ_LEN:
            raise ValueError(f"v2 checkpoint contract must be {SEQ_LEN} frames x {FEATURES} raw features.")
        return load_ensemble(checkpoint), checkpoint["labels"], V2_CHECKPOINT, transform
    if choice == "v2":
        raise FileNotFoundError(f"{V2_CHECKPOINT} not found; train it with baseline_siddiqui_2024/training/train_v2.py")
    model_dir = PROJECT_ROOT / "artifacts"
    checkpoint_path = model_dir / "isl_gru.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    labels = load_labels(model_dir)
    if checkpoint.get("features") != FEATURES or checkpoint.get("seq_len") != SEQ_LEN:
        raise ValueError(f"Checkpoint contract must be {SEQ_LEN} frames x {FEATURES} features.")
    if checkpoint.get("classes") != labels:
        raise ValueError("Checkpoint class order differs from artifacts/labels.json.")
    model = SentenceGRU(len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), labels, checkpoint_path, (lambda window: window)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", choices=["auto", "v2", "gru"], default="auto",
                        help="auto: improved v2 ensemble if artifacts/isl_v2.pt exists, else legacy GRU")
    parser.add_argument("--log-csv", type=Path, help="Opt in to prediction/timing CSV; no video is saved")
    parser.add_argument("--consent-to-log", action="store_true",
                        help="Confirm consent to store predicted labels/confidence/timing")
    parser.add_argument("--latency-report", type=Path,
                        default=Path("reports/phase9/last_run_latency.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    if bool(args.log_csv) != bool(args.consent_to_log):
        raise SystemExit("Prediction logging requires both --log-csv PATH and --consent-to-log.")

    root = tk.Tk()
    root.title("ISL phrase recognition demo")
    root.geometry("760x290")
    status = tk.StringVar(value="Initializing…")
    recognized = tk.StringVar(value="Recognized phrase: —")
    english = tk.StringVar(value="English output: Translation unavailable until confidence is calibrated")
    transcript = tk.StringVar(value="Session output: (empty)")
    latency_text = tk.StringVar(value="Latency ms (mean / p95): waiting for webcam inference")
    tk.Label(root, text="ISL closed-vocabulary phrase demo", font=("Segoe UI", 15, "bold")).pack(pady=(12, 4))
    tk.Label(root, text="Camera preview opens in a separate window.", font=("Segoe UI", 9)).pack()
    for variable, font in ((status, ("Segoe UI", 10)), (recognized, ("Segoe UI", 11, "bold")),
                           (english, ("Segoe UI", 11)), (transcript, ("Segoe UI", 10)),
                           (latency_text, ("Consolas", 9))):
        tk.Label(root, textvariable=variable, anchor="w", justify="left",
                 wraplength=720, font=font).pack(fill="x", padx=16, pady=4)

    control_frame = tk.Frame(root)
    control_frame.pack(pady=8)
    running = {"value": True}
    handles = {"cap": None, "hand": None, "pose": None, "log": None, "after": None, "closed": False}
    log_file = None
    state = {
        "history": [], "stabilizer": PredictionStabilizer(6, 4),
        "segmenter": PhraseSegmenter(), "emitted": UniquePhraseEmitter(), "output": [], "last_sample": 0.0, "last_profile": 0.0,
        "profiler": LatencyProfiler(), "camera_failures": 0,
    }

    def toggle():
        running["value"] = not running["value"]
        state["history"].clear()
        state["segmenter"].clear()
        state["stabilizer"].clear()
        toggle_button.configure(text="Stop recognition" if running["value"] else "Start recognition")
        recognized.set("Recognized phrase: —")
        english.set("English output: Translation unavailable until a stable, calibrated result")
        status.set("Collecting frames…" if running["value"] else "Recognition paused; camera preview remains active.")

    def clear_session():
        state["history"].clear()
        state["segmenter"].clear()
        state["stabilizer"].clear()
        state["emitted"].clear()
        state["output"].clear()
        recognized.set("Recognized phrase: —")
        english.set("English output: Translation unavailable until a stable, calibrated result")
        transcript.set("Session output: (empty)")
        status.set("Session cleared. Waiting for signing…")

    def clear_log():
        log_file = handles["log"]
        if not log_file or not messagebox.askyesno("Clear log", "Delete all prediction/timing rows from this session log?"):
            return
        log_file.seek(0)
        log_file.truncate()
        writer = csv.DictWriter(log_file, fieldnames=log_fields)
        writer.writeheader()
        log_file.flush()
        status.set("Session log cleared. No webcam video is stored.")

    def close():
        if handles["closed"]:
            return
        handles["closed"] = True
        if handles["after"] is not None:
            try:
                root.after_cancel(handles["after"])
            except tk.TclError:
                pass
        try:
            report_path = args.latency_report
            if report_path and not report_path.is_absolute():
                report_path = PROJECT_ROOT / report_path
            if report_path:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(__import__("json").dumps(state["profiler"].summary(), indent=2),
                                       encoding="utf-8")
        finally:
            if handles["cap"] is not None:
                handles["cap"].release()
            if handles["hand"] is not None:
                handles["hand"].close()
            if handles["pose"] is not None:
                handles["pose"].close()
            if handles["log"] is not None:
                handles["log"].close()
            cv2.destroyAllWindows()
            root.destroy()

    def tick():
        if handles["closed"]:
            return
        tick_start = time.perf_counter()
        try:
            cap = handles["cap"]
            capture_start = time.perf_counter()
            ok, bgr = cap.read()
            capture_ms = (time.perf_counter() - capture_start) * 1000
            if not ok:
                state["camera_failures"] += 1
                status.set("Camera unavailable or frame read failed. Check permissions and restart.")
                if state["camera_failures"] >= 3:
                    running["value"] = False
                    toggle_button.configure(text="Start recognition")
                handles["after"] = root.after(100, tick)
                return
            state["camera_failures"] = 0
            cv2.imshow("ISL webcam preview | press Q to exit", cv2.resize(bgr, (800, 450)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                close()
                return

            now = time.monotonic()
            if running["value"] and now - state["last_sample"] >= 1.0 / SAMPLE_FPS:
                preprocess_start = time.perf_counter()
                resized = cv2.resize(bgr, (640, 360))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

                landmark_start = time.perf_counter()
                features = frame_features(rgb, handles["hand"], handles["pose"], int(now * 1000))
                landmark_ms = (time.perf_counter() - landmark_start) * 1000
                state["last_sample"] = now
                has_hand, has_pose = landmark_status(features)
                phrase = None
                if per_phrase:
                    segmenter = state["segmenter"]
                    phrase = segmenter.add(features, now)
                    if phrase is None:
                        status.set(f"Signing: {len(segmenter.frames)} frames. Lower your hands to finish the phrase."
                                   if segmenter.frames else "Ready. Sign one phrase, then lower your hands.")
                elif not has_hand:
                    state["history"].clear()
                    state["stabilizer"].clear()
                    status.set("No hand detected; waiting for signing…" if has_pose else
                               "No hand/body landmarks detected; waiting for signing…")
                elif not has_pose:
                    state["history"].clear()
                    state["stabilizer"].clear()
                    status.set("Partial landmarks: pose unavailable. Prediction withheld.")
                else:
                    state["history"].append(features)
                    if len(state["history"]) > SEQ_LEN:
                        state["history"] = state["history"][-SEQ_LEN:]
                    if len(state["history"]) < SEQ_LEN:
                        status.set(f"Collecting frames… {len(state['history'])}/{SEQ_LEN}")
                    else:
                        phrase = np.asarray(state["history"], dtype=np.float32)
                if phrase is not None:
                    prep_start = time.perf_counter()
                    window = preprocess(resample(phrase))
                    batch = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32)[None, ...])
                    preprocess_ms += (time.perf_counter() - prep_start) * 1000
                    inference_start = time.perf_counter()
                    with torch.inference_mode():
                        probs = torch.softmax(model(batch), dim=1)[0]
                    confidence, index = probs.max(0)
                    confidence = float(confidence)
                    label = labels[int(index)]
                    inference_ms = (time.perf_counter() - inference_start) * 1000
                    if per_phrase:  # a whole phrase was classified; there is nothing to vote on
                        stable_label, stable_confidence, votes = label, confidence, 1
                    else:
                        stable_label, stable_confidence, votes = state["stabilizer"].add(label, confidence)
                    translation_start = time.perf_counter()
                    translation_status = "not_attempted"
                    if stable_label is None:
                        recognized.set(f"Recognizing candidate: {label} (raw softmax {confidence:.1%}, uncalibrated)")
                        english.set("English output: withheld until a stable, calibrated result")
                        status.set(f"Recognizing… stable votes {votes}/4. OOV detection is not validated.")
                    else:
                        recognized.set(f"Phrase candidate: {stable_label} "
                                       f"(raw softmax {stable_confidence:.1%}; uncalibrated)")
                        if calibrated_threshold is None:
                            english.set("English output: unavailable; confidence threshold is not calibrated")
                            status.set("Stable candidate only. No translation emitted; OOV handling is unverified.")
                            translation_status = "calibration_unavailable"
                        elif stable_confidence < calibrated_threshold:
                            english.set("English output: Low confidence — please try again.")
                            status.set("Low confidence — please try again.")
                            translation_status = "low_confidence"
                        else:
                            result = translator.translate(stable_label, stable_confidence)
                            english.set("English output (experimental phrase lookup): " +
                                        (result.english_text or "Translation unavailable."))
                            translation_status = result.status
                            status.set({
                                "translated": "Phrase accepted by calibrated gate; lookup remains experimental.",
                                "uncertain": "Low confidence — please try again.",
                                "unsupported": "Outside supported vocabulary — translation unavailable.",
                            }[result.status])
                            if result.status == "translated" and state["emitted"].claim(stable_label):
                                state["output"].append(result.english_text)
                                transcript.set("Session output: " + " | ".join(state["output"])[-500:])
                    translation_ms = (time.perf_counter() - translation_start) * 1000
                    total_ms = (time.perf_counter() - tick_start) * 1000
                    state["profiler"].add(
                        capture_ms=capture_ms, landmark_ms=landmark_ms,
                        preprocess_ms=preprocess_ms, inference_ms=inference_ms,
                        translation_ms=translation_ms, end_to_end_ms=total_ms)
                    if handles["log"]:
                        writer = csv.DictWriter(handles["log"], fieldnames=log_fields)
                        writer.writerow({
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "predicted_label": label,
                            "raw_softmax_confidence": f"{confidence:.6f}",
                            "stability_votes": votes,
                            "recognition_status": translation_status,
                            "translation_status": translation_status,
                            "capture_ms": f"{capture_ms:.3f}",
                            "landmark_ms": f"{landmark_ms:.3f}",
                            "preprocess_ms": f"{preprocess_ms:.3f}",
                            "inference_ms": f"{inference_ms:.3f}",
                            "translation_ms": f"{translation_ms:.3f}",
                            "end_to_end_ms": f"{total_ms:.3f}",
                        })
                        handles["log"].flush()
            if time.monotonic() - state["last_profile"] >= 1.0:
                summary = state["profiler"].summary()
                end = summary["end_to_end_ms"]
                if end["count"]:
                    latency_text.set(
                        f"Latency ms (mean / p95): total {end['mean']:.1f}/{end['p95']:.1f} | "
                        f"capture {summary['capture_ms']['mean'] or 0:.1f} | "
                        f"landmarks {summary['landmark_ms']['mean'] or 0:.1f} | "
                        f"preprocess {summary['preprocess_ms']['mean'] or 0:.1f} | "
                        f"model {summary['inference_ms']['mean'] or 0:.1f} | "
                        f"lookup {summary['translation_ms']['mean'] or 0:.1f}")
                state["last_profile"] = time.monotonic()
        except Exception as exc:
            running["value"] = False
            toggle_button.configure(text="Start recognition")
            status.set(f"Inference failure: {type(exc).__name__}: {exc}")
        handles["after"] = root.after(15, tick)

    toggle_button = tk.Button(control_frame, text="Stop recognition", width=18, command=toggle)
    toggle_button.pack(side="left", padx=5)
    tk.Button(control_frame, text="Clear / Reset", width=16, command=clear_session).pack(side="left", padx=5)
    if args.log_csv:
        tk.Button(control_frame, text="Clear log", width=14, command=clear_log).pack(side="left", padx=5)
    tk.Button(control_frame, text="Exit", width=12, command=close).pack(side="left", padx=5)
    root.protocol("WM_DELETE_WINDOW", close)

    log_fields = [
        "timestamp_utc", "predicted_label", "raw_softmax_confidence", "stability_votes",
        "recognition_status", "translation_status", "capture_ms", "landmark_ms",
        "preprocess_ms", "inference_ms", "translation_ms", "end_to_end_ms",
    ]
    if args.log_csv and not messagebox.askyesno(
            "Prediction logging consent",
            "Store timestamps, predicted labels, confidence, and timing in a CSV? No webcam video is saved. Continue?"):
        root.destroy()
        return
    try:
        model, labels, checkpoint_path, preprocess = load_recognizer(args.model)
        per_phrase = checkpoint_path == V2_CHECKPOINT
        hand, pose = make_landmarkers(PROJECT_ROOT / "models")
        handles["hand"], handles["pose"] = hand, pose
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Camera {args.camera} unavailable. Check camera permissions or close other apps.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        handles["cap"] = cap

        calibrated_threshold = load_calibrated_threshold(
            PROJECT_ROOT / "reports/phase9/confidence_calibration.json", checkpoint_path)
        translator = PhraseLookupTranslator(min_confidence=0.0)
        if calibrated_threshold is None:
            status.set(f"Camera ready. {len(labels)}-class phrase candidates only: confidence is not calibrated. "
                       "Unsupported signing cannot currently be identified reliably; translation is withheld.")
        if args.log_csv:
            log_path = args.log_csv if args.log_csv.is_absolute() else PROJECT_ROOT / args.log_csv
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("a", newline="", encoding="utf-8")
            handles["log"] = log_file
            writer = csv.DictWriter(log_file, fieldnames=log_fields)
            if log_file.tell() == 0:
                writer.writeheader()
        handles["after"] = root.after(100, tick)
        root.mainloop()
    except Exception as exc:
        if handles["cap"] is not None:
            handles["cap"].release()
        if handles["hand"] is not None:
            handles["hand"].close()
        if handles["pose"] is not None:
            handles["pose"].close()
        if handles["log"] is not None:
            handles["log"].close()
        messagebox.showerror("ISL demo unavailable", f"Could not start webcam demo:\n\n{exc}")
        root.destroy()


if __name__ == "__main__":
    main()
