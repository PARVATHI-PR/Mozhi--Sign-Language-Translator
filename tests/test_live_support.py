import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from live_support import (LatencyProfiler, PredictionStabilizer, UniquePhraseEmitter,
                          landmark_status, load_calibrated_threshold)
from translation.phrase_lookup import PhraseLookupTranslator


class LiveSupportTests(unittest.TestCase):
    def test_landmark_status_distinguishes_absent_and_present_regions(self):
        frame = np.zeros(258, dtype=np.float32)
        self.assertEqual(landmark_status(frame), (False, False))
        frame[0] = 0.25
        self.assertEqual(landmark_status(frame), (True, False))
        frame[200] = 0.5
        self.assertEqual(landmark_status(frame), (True, True))

    def test_stabilizer_requires_consensus_and_reports_mean_score(self):
        stabilizer = PredictionStabilizer()
        for label in ("A", "B", "A", "A", "B"):
            result = stabilizer.add(label, 0.4)
            self.assertIsNone(result[0])
        label, confidence, votes = stabilizer.add("A", 0.8)
        self.assertEqual((label, votes), ("A", 4))
        self.assertAlmostEqual(confidence, 0.5)
        stabilizer.clear()
        self.assertEqual(len(stabilizer.items), 0)

    def test_uncalibrated_config_never_returns_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            config = root / "calibration.json"
            config.write_text(json.dumps({"status": "NOT_CALIBRATED", "confidence_threshold": 0.3}), encoding="utf-8")
            self.assertIsNone(load_calibrated_threshold(config, checkpoint))

    def test_calibrated_threshold_requires_matching_checkpoint_and_oov_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            config = root / "calibration.json"
            payload = {
                "status": "CALIBRATED", "confidence_threshold": 0.72,
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "development_signer_disjoint": True, "oov_examples_evaluated": True,
            }
            config.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_calibrated_threshold(config, checkpoint), 0.72)
            checkpoint.write_bytes(b"another model")
            self.assertIsNone(load_calibrated_threshold(config, checkpoint))

    def test_latency_profiler_tracks_samples_and_quantiles(self):
        profiler = LatencyProfiler()
        profiler.add(capture_ms=3, inference_ms=5, end_to_end_ms=10)
        summary = profiler.summary()
        self.assertEqual(summary["end_to_end_ms"]["count"], 1)
        self.assertEqual(summary["end_to_end_ms"]["mean"], 10)
        self.assertIsNone(summary["translation_ms"]["p95"])

    def test_phrase_lookup_refuses_unknown_and_low_confidence(self):
        translator = PhraseLookupTranslator(min_confidence=0.5)
        accepted = translator.translate("do not worry", 0.8)
        self.assertEqual(accepted.status, "translated")
        self.assertEqual(accepted.english_text, "do not worry")
        self.assertEqual(translator.translate("not in map", 0.9).status, "unsupported")
        self.assertEqual(translator.translate("do not worry", 0.2).status, "uncertain")

    def test_emitter_prevents_duplicate_phrases_until_reset(self):
        emitter = UniquePhraseEmitter()
        self.assertTrue(emitter.claim("hello"))
        self.assertFalse(emitter.claim("hello"))
        emitter.clear()
        self.assertTrue(emitter.claim("hello"))


if __name__ == "__main__":
    unittest.main()
