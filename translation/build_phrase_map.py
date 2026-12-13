"""Build the closed-vocabulary lookup from the model's ordered class labels.

The English field is copied verbatim from labels.json; no glosses, aliases, or
new translations are generated. The artifact records that its semantics are
unvalidated and that this is a phrase lookup, not open translation.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("artifacts/labels.json"))
    parser.add_argument("--output", type=Path, default=Path("translation/phrase_map.json"))
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("labels file must be a JSON array of strings")
    if len(labels) != len(set(labels)):
        raise ValueError("model labels contain duplicates")
    result = {
        "schema_version": 1,
        "task": "closed_vocabulary_phrase_label_lookup",
        "source_labels": str(args.labels.as_posix()),
        "semantic_validation": "not validated by a fluent ISL signer or qualified translator",
        "translation_status": "experimental_phrase_lookup_only",
        "entries": [
            {
                "class_id": i,
                "recognized_label": label,
                "english_text": label,
                "mapping_basis": "verbatim model phrase label",
            }
            for i, label in enumerate(labels)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Wrote {len(labels)} verbatim phrase entries to {args.output}")


if __name__ == "__main__":
    main()
