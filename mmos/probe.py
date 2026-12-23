"""Frozen-encoder probe: which encoder, and which of its layers, carries naturalness across unseen languages?

For every encoder, each in-house clip is reduced to the mean of every layer's hidden states. A ridge regression
per layer is then trained on four folds of languages and scored on the fifth (utterance-level SRCC per corpus and
language, averaged). Targets are z-scored within corpus and language, since only the ranking within a language
matters. The locked test languages are scored too but written to a separate file.

python -m mmos.probe --out ROOT/probe --data PACKED_DIR [--encoders a b c]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from mmos.data import FOLDS, INHOUSE, Audio, EvalClips, Frontend, load_packed, make_collate
from mmos.model import MOSModel

ENCODERS = ["facebook/wav2vec2-xls-r-300m", "facebook/mms-300m", "microsoft/wavlm-large", "facebook/wav2vec2-base",
            "utter-project/mHuBERT-147", "facebook/w2v-bert-2.0"]


@torch.no_grad()
def layer_means(encoder: str, clips: pd.DataFrame, data: str, device: torch.device) -> np.ndarray:
    """(n_clips, n_layers + 1, dim) float16: the masked time-average of every layer, in the order of clips.uid."""
    cfg = dict(encoder=encoder, freeze_encoder=True, layers="last", use_listener=False, use_corpus=False, head="meanpool", output="linear")
    model = MOSModel(cfg, 1, 1).to(device).eval()
    uids = clips["uid"].to_numpy()
    loader = DataLoader(EvalClips(uids, Audio(data, clips_all), 16.0), batch_size=16, num_workers=3, collate_fn=make_collate(Frontend(encoder), False))
    out = {}
    for batch in loader:
        batch_uids = batch.pop("uid").tolist()
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            if model.fbank:
                mask = batch["attention_mask"].bool()
                hs = model.encoder(input_features=batch["input_features"], attention_mask=batch["attention_mask"], output_hidden_states=True).hidden_states
            else:
                _, mask = model.encode(batch)
                wave, lengths = batch["input_values"], batch["lengths"]
                sample_mask = (torch.arange(wave.size(1), device=device)[None, :] < lengths[:, None]).long()
                use_mask = getattr(model.encoder.config, "feat_extract_norm", "layer") == "layer"
                hs = model.encoder(input_values=wave, attention_mask=sample_mask if use_mask else None, output_hidden_states=True).hidden_states
        m = mask[:, :, None].float()
        pooled = torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs], dim=1)  # (B, L + 1, D)
        for u, p in zip(batch_uids, pooled.cpu().numpy().astype(np.float16)):
            out[u] = p
    return np.stack([out[u] for u in uids])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--encoders", nargs="*", default=ENCODERS)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many clips")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips_all, _ = load_packed(args.data)
    clips = clips_all[clips_all["corpus"].isin(INHOUSE)].reset_index(drop=True)
    if args.limit:
        clips = clips.groupby("group", group_keys=False).head(max(2, args.limit // clips["group"].nunique())).reset_index(drop=True)
    z = clips.groupby("group")["mean_score"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-6)).to_numpy()
    fold = clips["fold"].to_numpy()
    device = torch.device("cuda")
    for encoder in args.encoders:
        tag = encoder.split("/")[-1]
        result = os.path.join(args.out, f"probe_{tag}.csv")
        if os.path.exists(result):
            print(f"{tag}: already done")
            continue
        feats = layer_means(encoder, clips, args.data, device).astype(np.float32)
        lines = []
        for layer in range(feats.shape[1]):
            x = feats[:, layer]
            for dev_fold in FOLDS:
                train = np.isin(fold, [f for f in FOLDS if f != dev_fold]) & ~clips["heldout_sent"].to_numpy()
                scaler = StandardScaler().fit(x[train])
                for alpha in [10.0, 100.0, 1000.0]:
                    pred = Ridge(alpha=alpha).fit(scaler.transform(x[train]), z[train]).predict(scaler.transform(x))
                    for name, mask in [("dev", fold == dev_fold), ("test", fold == "test")]:
                        for group, g in clips[mask].assign(pred=pred[mask]).groupby("group"):
                            lines.append(dict(encoder=tag, layer=layer, dev_fold=dev_fold, alpha=alpha, set=name, group=group,
                                              srcc=spearmanr(g["pred"], g["mean_score"])[0]))
        df = pd.DataFrame(lines)
        df[df["set"] == "test"].to_csv(os.path.join(args.out, f"probe_{tag}_TEST.csv"), index=False)
        df = df[df["set"] == "dev"]
        df.to_csv(result, index=False)
        per_layer = df.groupby(["alpha", "layer"])["srcc"].mean().unstack(0)
        best = per_layer.stack().idxmax()
        print(f"{tag}: best dev SRCC {per_layer.stack().max():.3f} at layer {best[0]} (alpha {best[1]}); by layer (best alpha): "
              + " ".join(f"{v:.2f}" for v in per_layer.max(axis=1)), flush=True)
    os._exit(0)
