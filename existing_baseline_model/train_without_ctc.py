"""Train the CNN + Bi-GRU attention decoder without CTC."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data_without_ctc import GlossManifest, collate, load_vocab, PAD_ID
from model_without_ctc import LandmarkAttentionEncoderDecoder


def run_epoch(model, loader, optimizer, device, loss_fn):
    training = optimizer is not None
    model.train(training)
    total = count = 0
    with torch.set_grad_enabled(training):
        for x, lengths, decoder_inputs, targets, _ in loader:
            x = x.to(device)
            decoder_inputs, targets = decoder_inputs.to(device), targets.to(device)
            logits = model(x, lengths, decoder_inputs)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += float(loss.detach())
            count += 1
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--output",
        default="existing_baseline_model/ablations/without_ctc/checkpoints/best.pt",
    )
    args = parser.parse_args()
    vocab = load_vocab(args.vocab)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        GlossManifest(args.train, vocab), batch_size=8, shuffle=True, collate_fn=collate
    )
    dev_loader = DataLoader(
        GlossManifest(args.dev, vocab), batch_size=8, collate_fn=collate
    )
    model = LandmarkAttentionEncoderDecoder(len(vocab) + 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=args.epochs
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    best = float("inf")
    best_epoch = 0
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, loss_fn)
        dev_loss = run_epoch(model, dev_loader, None, device, loss_fn)
        schedule.step()
        print(f"epoch={epoch:03d} train_ce={train_loss:.4f} dev_ce={dev_loss:.4f}")
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            torch.save(model.state_dict(), destination)
    metrics_path = destination.parent / "training_metrics.json"
    metrics_path.write_text(
        json.dumps({"best_dev_cross_entropy": best, "best_epoch": best_epoch}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
