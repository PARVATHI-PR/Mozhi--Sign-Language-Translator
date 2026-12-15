"""Manifest batching for the attention-based, non-CTC gloss experiment."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


PAD_ID = 0
BOS_ID = 168
EOS_ID = 169


class GlossManifest(Dataset):
    """Read rows containing a feature path and a list of gloss strings."""

    def __init__(self, manifest, vocab):
        if vocab.get("<blank>") != PAD_ID:
            raise ValueError("The existing vocabulary must keep <blank> at ID 0 (used as PAD here)")
        if len(vocab) != BOS_ID:
            raise ValueError(f"Expected the existing {BOS_ID}-entry vocabulary, found {len(vocab)} entries")
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        self.rows = [
            json.loads(line) for line in self.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.vocab = vocab

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = np.load(self.root / row["features"]).astype(np.float32)
        if x.ndim != 2 or x.shape[1] != 276:
            raise ValueError(f"{row['features']} must have shape [T,276], got {x.shape}")
        gloss_ids = [self.vocab[token] for token in row["glosses"]]
        if any(token_id in (PAD_ID, BOS_ID, EOS_ID) for token_id in gloss_ids):
            raise ValueError("Gloss targets must not contain PAD, BOS, or EOS IDs")
        decoder_input = torch.tensor([BOS_ID, *gloss_ids], dtype=torch.long)
        decoder_target = torch.tensor([*gloss_ids, EOS_ID], dtype=torch.long)
        return torch.from_numpy(x), decoder_input, decoder_target, len(gloss_ids)


def collate(batch):
    xs, decoder_inputs, decoder_targets, target_lengths = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    xpad = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    input_pad = torch.nn.utils.rnn.pad_sequence(
        decoder_inputs, batch_first=True, padding_value=PAD_ID
    )
    target_pad = torch.nn.utils.rnn.pad_sequence(
        decoder_targets, batch_first=True, padding_value=PAD_ID
    )
    return (
        xpad,
        lengths,
        input_pad,
        target_pad,
        torch.tensor(target_lengths, dtype=torch.long),
    )


def load_vocab(path):
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    if vocab.get("<blank>") != PAD_ID:
        raise ValueError("vocab.json must map <blank> to ID 0")
    if len(vocab) != BOS_ID:
        raise ValueError(f"Expected {BOS_ID} vocabulary entries before BOS/EOS, found {len(vocab)}")
    return vocab
