"""Deterministic phrase-label lookup for the closed-vocabulary demo.

This does not translate glosses or infer English from landmarks. The current
recognizer already emits English phrase labels, so lookup returns the
corresponding stored phrase text verbatim and marks it experimental.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MAP = Path(__file__).with_name("phrase_map.json")
LEGACY_MIN_CONFIDENCE = 0.10  # Existing live gate; uncalibrated, not a safety threshold.


@dataclass(frozen=True)
class TranslationResult:
    status: str
    recognized_representation: str | None
    english_text: str | None
    confidence: float | None
    experimental: bool = True


class PhraseLookupTranslator:
    def __init__(self, mapping_path: str | Path = DEFAULT_MAP,
                 min_confidence: float = LEGACY_MIN_CONFIDENCE):
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        payload = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ValueError("phrase map must contain an entries list")
        self.mapping: dict[str, str] = {}
        for entry in entries:
            label, english = entry.get("recognized_label"), entry.get("english_text")
            if not isinstance(label, str) or not isinstance(english, str):
                raise ValueError("each phrase map entry needs string recognized_label and english_text")
            if label in self.mapping:
                raise ValueError(f"duplicate recognized label: {label!r}")
            self.mapping[label] = english
        self.min_confidence = min_confidence

    def translate(self, recognized_representation: Any,
                  confidence: float | None) -> TranslationResult:
        if not isinstance(recognized_representation, str) or recognized_representation not in self.mapping:
            return TranslationResult("unsupported", None,
                                     "English lookup unavailable for unsupported output.",
                                     confidence)
        if confidence is None or not 0.0 <= float(confidence) <= 1.0:
            return TranslationResult("uncertain", recognized_representation,
                                     "English lookup withheld: confidence unavailable.", confidence)
        if float(confidence) < self.min_confidence:
            return TranslationResult("uncertain", recognized_representation,
                                     "English lookup withheld: recognition is uncertain.",
                                     float(confidence))
        return TranslationResult("translated", recognized_representation,
                                 self.mapping[recognized_representation], float(confidence))


def main() -> None:
    """Print a short local lookup demo without running recognition."""
    translator = PhraseLookupTranslator()
    for label, confidence in (("do not worry", 0.82), ("unsupported phrase", 0.82),
                              ("do not worry", 0.05)):
        result = translator.translate(label, confidence)
        print(json.dumps(result.__dict__, ensure_ascii=False))


if __name__ == "__main__":
    main()
