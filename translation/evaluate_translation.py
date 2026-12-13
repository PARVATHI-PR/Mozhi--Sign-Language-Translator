"""Score phrase recognition and phrase-to-English lookup independently.

Input is JSONL with recognized_label, references (one or more reviewed English
references), optional confidence, and optional signer_id. Only use adjudicated
references; this project currently has no such evaluation file.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from phrase_lookup import PhraseLookupTranslator

NEGATION_WORDS = {"not", "no", "never", "without", "neither", "nor", "cannot"}
NEGATION_CONTRACTIONS = {
    ("don", "t"), ("doesn", "t"), ("didn", "t"), ("isn", "t"),
    ("aren", "t"), ("wasn", "t"), ("weren", "t"), ("won", "t"),
    ("wouldn", "t"), ("couldn", "t"), ("shouldn", "t"), ("can", "t"),
}


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return re.findall(r"\w+", text, flags=re.UNICODE)


def has_negation(tokens: list[str]) -> bool:
    return any(t in NEGATION_WORDS for t in tokens) or any(
        tuple(tokens[i:i + 2]) in NEGATION_CONTRACTIONS
        for i in range(len(tokens) - 1)
    )


def edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    # Deterministic Levenshtein backtrace; ties prefer substitution, deletion, insertion.
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    back = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        cost[i][0], back[i][0] = i, "D"
    for j in range(1, cols):
        cost[0][j], back[0][j] = j, "I"
    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                cost[i][j], back[i][j] = cost[i - 1][j - 1], "M"
                continue
            options = ((cost[i - 1][j - 1] + 1, "S"),
                       (cost[i - 1][j] + 1, "D"),
                       (cost[i][j - 1] + 1, "I"))
            cost[i][j], back[i][j] = min(options, key=lambda x: x[0])
    s = d = ins = i = j = 0
    while i or j:
        op = back[i][j]
        if op == "S": s += 1; i -= 1; j -= 1
        elif op == "D": d += 1; i -= 1
        elif op == "I": ins += 1; j -= 1
        else: i -= 1; j -= 1
    return s, d, ins


def score_candidate(references: list[str], hypothesis: str) -> dict:
    hyp_tokens = normalize(hypothesis)
    candidates = []
    for reference in references:
        ref_tokens = normalize(reference)
        s, d, ins = edit_counts(ref_tokens, hyp_tokens)
        candidates.append((s + d + ins, s, d, ins, len(ref_tokens), ref_tokens))
    errors, s, d, ins, n, ref_tokens = min(candidates, key=lambda x: x[0])
    # For multi-reference data, count omission only when every reference conveys negation.
    critical = int(all(has_negation(normalize(r)) for r in references)
                   and not has_negation(hyp_tokens))
    return {"errors": errors, "substitutions": s, "deletions": d,
            "insertions": ins, "reference_tokens": n,
            "exact": int(any(hyp_tokens == normalize(r) for r in references)),
            "negation_omission": critical}


def aggregate(rows: list[dict], hyp_key: str) -> dict:
    sums = defaultdict(int)
    for row in rows:
        for key in ("errors", "substitutions", "deletions", "insertions",
                    "reference_tokens", "exact", "negation_omission"):
            sums[key] += row[hyp_key][key]
    n = len(rows)
    return {"samples": n,
            "wer": sums["errors"] / sums["reference_tokens"] if sums["reference_tokens"] else None,
            "sentence_exact_match": sums["exact"] / n if n else None,
            "substitutions": sums["substitutions"], "deletions": sums["deletions"],
            "insertions": sums["insertions"],
            "reference_tokens": sums["reference_tokens"],
            "negation_omissions": sums["negation_omission"]}


def evaluate(path: Path, translator: PhraseLookupTranslator) -> dict:
    evaluated, skipped = [], 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        references = row.get("references")
        if isinstance(references, str): references = [references]
        if not isinstance(references, list) or not references or not all(isinstance(x, str) for x in references):
            skipped += 1
            continue
        label = row.get("recognized_label")
        confidence = row.get("confidence")
        baseline = label if isinstance(label, str) else ""
        result = translator.translate(label, confidence)
        translated = result.english_text if result.status == "translated" else ""
        evaluated.append({"signer_id": str(row.get("signer_id") or "UNKNOWN"),
                          "references": references, "status": result.status,
                          "baseline": score_candidate(references, baseline),
                          "translation": score_candidate(references, translated)})
    def groups(metric_key: str) -> dict:
        grouped = defaultdict(list)
        for row in evaluated: grouped[row["signer_id"]].append(row)
        return {signer: aggregate(rows, metric_key) for signer, rows in sorted(grouped.items())}
    baseline, translation = aggregate(evaluated, "baseline"), aggregate(evaluated, "translation")
    reduction = None
    if baseline["wer"] not in (None, 0) and translation["wer"] is not None:
        reduction = (baseline["wer"] - translation["wer"]) / baseline["wer"]
    return {
        "evaluation_status": "scored" if evaluated else "no_valid_reference_rows",
        "normalization": "Unicode NFC, lowercase, punctuation-separated tokenization, whitespace token sequence; negation preserved",
        "reference_rows_scored": len(evaluated), "rows_skipped_missing_references": skipped,
        "translation_status_counts": {s: sum(r["status"] == s for r in evaluated)
                                       for s in ("translated", "uncertain", "unsupported")},
        "baseline_recognized_phrase_text": baseline,
        "phrase_lookup_english": translation,
        "relative_wer_reduction_vs_phrase_text_baseline": reduction,
        "by_signer_baseline": groups("baseline"),
        "by_signer_translation": groups("translation"),
        "limitations": ["Results are meaningful only for validated English references.",
                        "Human semantic review is not automated.",
                        "Uncertain and unsupported rows are scored as empty translation output."],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=Path, required=True,
                        help="adjudicated JSONL: recognized_label, references[], optional confidence/signer_id")
    parser.add_argument("--mapping", type=Path, default=Path("translation/phrase_map.json"))
    parser.add_argument("--min-confidence", type=float, default=0.10)
    parser.add_argument("--output", type=Path, default=Path("translation/evaluation_report.json"))
    args = parser.parse_args()
    result = evaluate(args.references,
                      PhraseLookupTranslator(args.mapping, args.min_confidence))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
