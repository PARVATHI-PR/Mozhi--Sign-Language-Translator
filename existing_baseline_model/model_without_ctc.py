"""Attention encoder-decoder ablation that replaces CTC with token generation."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LandmarkAttentionEncoderDecoder(nn.Module):
    """Original CNN + Bi-GRU encoder with an additive-attention GRU decoder."""

    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 276,
        encoder_hidden: int = 256,
        embedding_dim: int = 128,
        decoder_hidden: int = 512,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.temporal = nn.GRU(
            256, encoder_hidden, num_layers=2, batch_first=True,
            bidirectional=True, dropout=0.25,
        )
        self.encoder_dim = 2 * encoder_hidden
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.initial_state = nn.Linear(self.encoder_dim, decoder_hidden)
        self.key_projection = nn.Linear(self.encoder_dim, decoder_hidden, bias=False)
        self.query_projection = nn.Linear(decoder_hidden, decoder_hidden, bias=False)
        self.attention_score = nn.Linear(decoder_hidden, 1, bias=False)
        self.decoder = nn.GRUCell(embedding_dim + self.encoder_dim, decoder_hidden)
        self.output_projection = nn.Linear(decoder_hidden + self.encoder_dim, decoder_hidden)
        self.classifier = nn.Linear(decoder_hidden, vocab_size)

    def encode(self, x, lengths):
        """Return encoder states [B,T,512] and initial decoder state [B,Hd]."""
        batch, time, _ = x.shape
        lengths = lengths.to(device="cpu", dtype=torch.long)
        if torch.any(lengths <= 0) or torch.any(lengths > time):
            raise ValueError("Every input length must be between 1 and padded time dimension")
        features = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        packed = pack_padded_sequence(features, lengths, batch_first=True, enforce_sorted=False)
        packed_states, _ = self.temporal(packed)
        states, _ = pad_packed_sequence(packed_states, batch_first=True, total_length=time)
        mask = torch.arange(time, device=x.device).unsqueeze(0) < lengths.to(x.device).unsqueeze(1)
        pooled = (states * mask.unsqueeze(-1)).sum(dim=1) / lengths.to(x.device).unsqueeze(1)
        return states, torch.tanh(self.initial_state(pooled))

    def attend(self, query, encoder_states, lengths):
        """Return context [B,512] and normalized attention [B,T], masking padding."""
        batch, time, _ = encoder_states.shape
        positions = torch.arange(time, device=encoder_states.device).unsqueeze(0)
        valid = positions < lengths.to(encoder_states.device).unsqueeze(1)
        energy = self.attention_score(
            torch.tanh(self.key_projection(encoder_states) + self.query_projection(query).unsqueeze(1))
        ).squeeze(-1)
        energy = energy.masked_fill(~valid, torch.finfo(energy.dtype).min)
        weights = torch.softmax(energy, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_states).squeeze(1)
        return context, weights

    def decode_step(self, token, hidden, encoder_states, lengths):
        context, weights = self.attend(hidden, encoder_states, lengths)
        hidden = self.decoder(torch.cat((self.embedding(token), context), dim=-1), hidden)
        output = torch.tanh(self.output_projection(torch.cat((hidden, context), dim=-1)))
        return self.classifier(output), hidden, weights

    def forward(self, x, lengths, decoder_inputs):
        """Teacher-forced logits [B,U,V], one output per decoder input token."""
        encoder_states, hidden = self.encode(x, lengths)
        outputs = []
        for step in range(decoder_inputs.shape[1]):
            logits, hidden, _ = self.decode_step(
                decoder_inputs[:, step], hidden, encoder_states, lengths
            )
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def greedy_decode(self, x, lengths, bos_id=168, eos_id=169, max_steps=32):
        """Autoregressively return gloss token IDs, stopping each sequence at EOS."""
        encoder_states, hidden = self.encode(x, lengths)
        batch = x.shape[0]
        token = torch.full((batch,), bos_id, dtype=torch.long, device=x.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=x.device)
        results = [[] for _ in range(batch)]
        for _ in range(max_steps):
            logits, hidden, _ = self.decode_step(token, hidden, encoder_states, lengths)
            token = logits.argmax(dim=-1)
            for row, token_id in enumerate(token.tolist()):
                if finished[row]:
                    continue
                if token_id == eos_id:
                    finished[row] = True
                elif token_id not in (0, bos_id):
                    results[row].append(token_id)
            if bool(finished.all()):
                break
        return results
