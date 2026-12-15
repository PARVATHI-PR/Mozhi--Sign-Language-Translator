"""Inspect raw frame-wise outputs from the trained CNN + Bi-GRU baseline.

This analysis intentionally performs inference only. It does not calculate a
loss, apply CTC decoding, or update model weights.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

BASELINE_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BASELINE_DIR.parent
sys.path.insert(0, str(BASELINE_DIR))

from data import GlossManifest, collate, load_vocab
from model import LandmarkCTCBaseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=str(PROJECT_DIR / "kd_mslrt_experiment" / "_run_data" / "test.jsonl")
    )
    parser.add_argument(
        "--vocab", default=str(PROJECT_DIR / "kd_mslrt_experiment" / "_run_data" / "vocab.json")
    )
    parser.add_argument(
        "--checkpoint", default=str(BASELINE_DIR / "checkpoints" / "best.pt")
    )
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    vocab = load_vocab(args.vocab)
    id_to_token = {value: key for key, value in vocab.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LandmarkCTCBaseline(len(vocab)).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dataset = GlossManifest(args.manifest, vocab)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "raw_frame_predictions.jsonl"
    counts = Counter()
    sample_count = frame_count = blank_frames = 0

    with predictions_path.open("w", encoding="utf-8") as output, torch.inference_mode():
        for batch_x, lengths, flat_targets, target_lengths in loader:
            logits = model(batch_x.to(device))
            frame_ids = logits.argmax(dim=-1).cpu()
            offset = 0
            for row_index, frame_length in enumerate(lengths.tolist()):
                ids = frame_ids[row_index, :frame_length].tolist()
                target_length = int(target_lengths[row_index])
                reference_ids = flat_targets[offset:offset + target_length].tolist()
                offset += target_length
                counts.update(ids)
                sample_count += 1
                frame_count += len(ids)
                blank_frames += sum(token_id == 0 for token_id in ids)
                row = dataset.rows[sample_count - 1]
                record = {
                    "features": row["features"],
                    "reference_glosses": row["glosses"],
                    "frame_count": frame_length,
                    "raw_frame_ids": ids,
                    "raw_frame_tokens": [id_to_token[token_id] for token_id in ids],
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "analysis_type": "raw_framewise_argmax_inference_only",
        "checkpoint": str(Path(args.checkpoint)),
        "manifest": str(Path(args.manifest)),
        "samples": sample_count,
        "frames": frame_count,
        "blank_id_0_frame_count": blank_frames,
        "blank_id_0_frame_fraction": blank_frames / max(frame_count, 1),
        "raw_frame_token_counts": {
            id_to_token[token_id]: count
            for token_id, count in sorted(counts.items(), key=lambda item: item[0])
        },
        "ctc_loss_used": False,
        "ctc_decoding_used": False,
        "weights_updated": False,
        "wer_or_accuracy_computed": False,
        "interpretation": (
            "Frame-wise classes are shown without CTC blank removal or repeated-token "
            "collapse. These outputs are not trained accuracy or comparable WER."
        ),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
