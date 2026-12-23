"""UTMOS22-style MOS predictor: SSL encoder -> [features, corpus embedding, listener embedding] -> BLSTM -> frame scores.

Scores live in the normalised space (MOS - 3) / 2, as in UTMOS22.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MOSModel(nn.Module):
    def __init__(self, cfg: dict, n_listeners: int, n_corpora: int):
        super().__init__()
        from transformers import AutoModel

        self.cfg = cfg
        # No SpecAugment masking and no LayerDrop: every layer is needed for the weighted sum, and inputs are not ASR data.
        self.encoder = AutoModel.from_pretrained(cfg["encoder"], apply_spec_augment=False, layerdrop=0.0)
        conf = self.encoder.config
        self.fbank = type(self.encoder).__name__ == "Wav2Vec2BertModel"
        if hasattr(self.encoder, "freeze_feature_encoder"):
            self.encoder.freeze_feature_encoder()  # the convolutional waveform encoder stays fixed, as is usual
        self.freeze_encoder = bool(cfg["freeze_encoder"])
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
        self.layers = cfg["layers"]
        if self.layers == "weighted":
            self.layer_weights = nn.Parameter(torch.zeros(conf.num_hidden_layers + 1))
        dim = conf.hidden_size
        self.use_listener, self.use_corpus = bool(cfg["use_listener"]), bool(cfg["use_corpus"])
        emb = 128
        if self.use_corpus:
            self.corpus_emb = nn.Embedding(n_corpora, emb)
        if self.use_listener:
            self.listener_emb = nn.Embedding(n_listeners, emb)
        in_dim = dim + emb * (int(self.use_corpus) + int(self.use_listener))
        self.head_type = cfg["head"]
        if self.head_type == "blstm":
            self.blstm = nn.LSTM(in_dim, 512, batch_first=True, bidirectional=True)
            self.proj = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Dropout(0.3), nn.Linear(2048, 1))
        else:  # 'meanpool': SSL-MOS style, average the frames and apply one linear layer
            self.proj = nn.Linear(in_dim, 1)
        self.bounded = cfg["output"] == "bounded"

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, batch: dict) -> tuple[Tensor, Tensor]:
        """Encoder inputs -> frame features (B, T, D) and frame mask (B, T)."""
        with torch.set_grad_enabled(self.training and not self.freeze_encoder):
            if self.fbank:
                mask = batch["attention_mask"].bool()
                out = self.encoder(input_features=batch["input_features"], attention_mask=batch["attention_mask"], output_hidden_states=True)
            else:
                wave, lengths = batch["input_values"], batch["lengths"]
                sample_mask = (torch.arange(wave.size(1), device=wave.device)[None, :] < lengths[:, None]).long()
                use_mask = getattr(self.encoder.config, "feat_extract_norm", "layer") == "layer"
                out = self.encoder(input_values=wave, attention_mask=sample_mask if use_mask else None, output_hidden_states=True)
                frames = self.encoder._get_feat_extract_output_lengths(lengths)
                mask = torch.arange(out.last_hidden_state.size(1), device=wave.device)[None, :] < frames[:, None]
            if self.layers == "weighted":
                hs = torch.stack([F.layer_norm(h.float(), h.shape[-1:]) for h in out.hidden_states], dim=0)
                feats = (torch.softmax(self.layer_weights, 0)[:, None, None, None] * hs).sum(0)
            else:
                feats = out.last_hidden_state.float()
        return feats, mask

    def head(self, feats: Tensor, mask: Tensor, corpus: Tensor, listener: Tensor) -> tuple[Tensor | None, Tensor]:
        """-> frame scores (B, T) or None, and utterance scores (B,), both in the normalised space."""
        extra = []
        if self.use_corpus:
            extra.append(self.corpus_emb(corpus))
        if self.use_listener:
            extra.append(self.listener_emb(listener))
        x = feats
        if extra:
            cond = torch.cat(extra, dim=-1)[:, None, :].expand(-1, feats.size(1), -1)
            x = torch.cat([feats, cond.to(feats.dtype)], dim=-1)
        mask_f = mask.to(x.dtype)
        n = mask_f.sum(1).clamp_min(1.0)
        if self.head_type == "blstm":
            packed = pack_padded_sequence(x, mask.sum(1).clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
            h, _ = pad_packed_sequence(self.blstm(packed)[0], batch_first=True, total_length=x.size(1))
            frame = self.proj(h).squeeze(-1)
            if self.bounded:
                frame = torch.tanh(frame / 2)  # = (1 + 4 sigmoid(z) - 3) / 2, UTMOST's bound to 1-5
            return frame, (frame * mask_f).sum(1) / n
        pooled = (x * mask_f[:, :, None]).sum(1) / n[:, None]
        utt = self.proj(pooled).squeeze(-1)
        return None, torch.tanh(utt / 2) if self.bounded else utt

    def forward(self, batch: dict) -> tuple[Tensor | None, Tensor, Tensor]:
        feats, mask = self.encode(batch)
        frame, utt = self.head(feats, mask, batch["corpus"], batch["listener"])
        return frame, utt, mask


def compute_loss(frame: Tensor | None, utt: Tensor, mask: Tensor, target: Tensor, group: Tensor, cfg: dict) -> dict[str, Tensor]:
    """Regression + pairwise ranking. cfg['loss']: 'utmos22' (clipped MSE on frames + margin loss on score
    differences) or 'utmost' (SmoothL1 + RankNet). Ranking pairs: same (corpus, language) group, or all pairs."""
    frame, utt, target = (None if frame is None else frame.float()), utt.float(), target.float()
    pred_diff = utt[:, None] - utt[None, :]
    true_diff = target[:, None] - target[None, :]
    pairs = ~torch.eye(len(utt), dtype=torch.bool, device=utt.device)
    if cfg["rank_pairs"] == "within":
        pairs &= group[:, None] == group[None, :]
    if cfg["loss"] == "utmos22":
        if frame is not None:
            diff = frame - target[:, None]
            reg = ((diff ** 2) * (diff.abs() > cfg["tau"]) * mask).sum() / mask.sum()
        else:
            diff = utt - target
            reg = ((diff ** 2) * (diff.abs() > cfg["tau"])).mean()
        per_pair = F.relu((pred_diff - true_diff).abs() - cfg["margin"])
    else:
        reg = F.smooth_l1_loss(utt, target, beta=0.5)  # threshold of 1 MOS point
        pairs &= true_diff.abs() > 0.15  # ratings more than 0.3 MOS apart
        per_pair = F.softplus(-torch.sign(true_diff) * pred_diff * 2.0)  # differences in MOS points
    rank = per_pair[pairs].mean() / 2 if pairs.any() else utt.sum() * 0.0
    return dict(loss=cfg["w_reg"] * reg + cfg["w_rank"] * rank, reg=reg.detach(), rank=rank.detach())
