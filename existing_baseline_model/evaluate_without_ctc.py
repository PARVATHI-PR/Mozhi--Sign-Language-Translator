"""Evaluate the attention-based gloss decoder using greedy autoregression."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_without_ctc import GlossManifest, collate, load_vocab
from model_without_ctc import LandmarkAttentionEncoderDecoder


def edit_counts(ref, hyp):
    prev = [(j, 0, j, 0) for j in range(len(hyp) + 1)]
    for i, ref_token in enumerate(ref, 1):
        row = [(i, 0, 0, i)]
        for j, hyp_token in enumerate(hyp, 1):
            if ref_token == hyp_token:
                row.append(prev[j - 1])
                continue
            candidates = [
                (prev[j - 1][0] + 1, prev[j - 1][1] + 1, prev[j - 1][2], prev[j - 1][3]),
                (row[j - 1][0] + 1, row[j - 1][1], row[j - 1][2] + 1, row[j - 1][3]),
                (prev[j][0] + 1, prev[j][1], prev[j][2], prev[j][3] + 1),
            ]
            row.append(min(candidates, key=lambda value: value[0]))
        prev = row
    _, substitutions, insertions, deletions = prev[-1]
    return substitutions, insertions, deletions


def evaluate(model, loader, id_to_token, device, max_steps):
    model.eval()
    substitutions = insertions = deletions = reference_tokens = exact = samples = 0
    with torch.no_grad():
        for x, lengths, _, targets, target_lengths in loader:
            predictions = model.greedy_decode(
                x.to(device), lengths, max_steps=max_steps
            )
            for row_index, (prediction, length) in enumerate(
                zip(predictions, target_lengths.tolist())
            ):
                reference = [
                    id_to_token[token_id]
                    for token_id in targets[row_index, :length].tolist()
                ]
                hypothesis = [id_to_token[token_id] for token_id in prediction]
                s, i, d = edit_counts(reference, hypothesis)
                substitutions += s
                insertions += i
                deletions += d
                reference_tokens += len(reference)
                exact += int(reference == hypothesis)
                samples += 1
    wer = (substitutions + insertions + deletions) / max(reference_tokens, 1)
    return {
        "wer": wer,
        "accuracy": 1.0 - wer,
        "sentence_accuracy": exact / max(samples, 1),
        "sentences_evaluated": samples,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "reference_glosses": reference_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument(
        "--checkpoint",
        default="existing_baseline_model/ablations/without_ctc/checkpoints/best.pt",
    )
    parser.add_argument(
        "--output", default="existing_baseline_model/ablations/without_ctc/metrics.json"
    )
    parser.add_argument("--max-decode-steps", type=int, default=32)
    args = parser.parse_args()
    vocab = load_vocab(args.vocab)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LandmarkAttentionEncoderDecoder(len(vocab) + 2).to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    loader = DataLoader(
        GlossManifest(args.manifest, vocab), batch_size=8, collate_fn=collate
    )
    metrics = evaluate(
        model, loader, {value: key for key, value in vocab.items()}, device,
        args.max_decode_steps,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
