"""Packed-corpus loading, training rows (listener-dependent), group-balanced batches, and the encoder frontend."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SR = 16000
FOLDS = ["A", "B", "C", "D", "E"]
INHOUSE = ["new", "pilot"]


def load_packed(root: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All corpora found in `root`: clips (one row per clip, `uid` = row index) and ratings (one row per rating)."""
    clips, ratings = [], []
    for path in sorted(glob.glob(os.path.join(root, "clips_*.parquet"))):
        corpus = os.path.basename(path)[len("clips_"):-len(".parquet")]
        clips.append(pd.read_parquet(path))
        ratings.append(pd.read_parquet(os.path.join(root, f"ratings_{corpus}.parquet")))
    clips = pd.concat(clips, ignore_index=True)
    clips["uid"] = np.arange(len(clips))
    clips["group"] = clips["corpus"] + "/" + clips["lang"]
    ratings = pd.concat(ratings, ignore_index=True)
    ratings["uid"] = ratings["clip_key"].map(clips.set_index("clip_key")["uid"])
    return clips, ratings


def split_sets(clips: pd.DataFrame, dev_fold: str, train_corpora: list[str], n_english_eval: int = 500) -> dict[str, np.ndarray]:
    """uids of train and evaluation sets. dev_fold 'all' = no in-house fold is trained on (English-only training)."""
    inhouse = clips["corpus"].isin(INHOUSE)
    train_folds = [] if dev_fold == "all" else [f for f in FOLDS if f != dev_fold]
    dev_folds = FOLDS if dev_fold == "all" else [dev_fold]
    in_train_langs = inhouse & clips["fold"].isin(train_folds)
    train = (in_train_langs & ~clips["heldout_sent"]) | (~inhouse & (clips["fold"] == "en_train"))
    train &= clips["corpus"].isin(train_corpora)
    sets = {
        "train": train,
        "dev": inhouse & clips["fold"].isin(dev_folds),
        "test": inhouse & (clips["fold"] == "test"),
        "seen": in_train_langs & clips["heldout_sent"],
    }
    out = {name: clips.loc[mask, "uid"].to_numpy() for name, mask in sets.items()}
    rng = np.random.default_rng(0)
    for name in ["en_dev", "en_test"]:
        for corpus, g in clips[clips["fold"] == name].groupby("corpus"):
            uids = np.sort(g["uid"].to_numpy())
            out[f"{name}_{corpus}"] = np.sort(rng.choice(uids, min(n_english_eval, len(uids)), replace=False))
    return out


def mean_listener_name(mode: str, corpus: str, lang: str) -> str:
    return {"corpus": f"MEAN/{corpus}", "global": "MEAN", "corpus_lang": f"MEAN/{corpus}/{lang}"}[mode]


def build_rows(clips: pd.DataFrame, ratings: pd.DataFrame, train_uids: np.ndarray, use_listener: bool, mean_listener: str) -> pd.DataFrame:
    """Training rows: one per individual rating (if use_listener) plus one mean-listener row per clip."""
    c = clips.set_index("uid").loc[train_uids]
    mean_rows = pd.DataFrame({
        "uid": c.index.to_numpy(), "score": c["mean_score"].to_numpy(),
        "listener": [mean_listener_name(mean_listener, a, b) for a, b in zip(c["corpus"], c["lang"])],
    })
    rows = mean_rows
    if use_listener:
        r = ratings[ratings["uid"].isin(set(train_uids))][["uid", "score", "listener"]]
        rows = pd.concat([r, mean_rows], ignore_index=True)
    rows["group"] = rows["uid"].map(clips.set_index("uid")["group"])
    return rows.reset_index(drop=True)


class Audio:
    """Random access to the packed int16 arrays (memory-mapped, opened lazily in each worker)."""

    def __init__(self, root: str, clips: pd.DataFrame):
        self.root = root
        self.corpus = clips["corpus"].to_numpy()
        self.offset = clips["offset"].to_numpy()
        self.length = clips["n_samples"].to_numpy()
        self._arrays: dict[str, np.ndarray] = {}

    def get(self, uid: int, max_samples: int, random_crop: bool, rng: np.random.Generator | None = None) -> np.ndarray:
        corpus = self.corpus[uid]
        if corpus not in self._arrays:
            self._arrays[corpus] = np.load(os.path.join(self.root, f"audio_{corpus}.npy"), mmap_mode="r")
        start, n = int(self.offset[uid]), int(self.length[uid])
        if n > max_samples:
            shift = int(rng.integers(0, n - max_samples + 1)) if random_crop else (n - max_samples) // 2
            start, n = start + shift, max_samples
        return np.asarray(self._arrays[corpus][start:start + n], dtype=np.float32) / 32768.0


class TrainRows(Dataset):
    def __init__(self, rows: pd.DataFrame, audio: Audio, listener_vocab: dict, corpus_vocab: dict, clips: pd.DataFrame, max_sec: float):
        self.uid = rows["uid"].to_numpy()
        self.score = ((rows["score"].to_numpy() - 3.0) / 2.0).astype(np.float32)
        self.listener = rows["listener"].map(listener_vocab).to_numpy()
        corpus_of = clips.set_index("uid")["corpus"]
        self.corpus = rows["uid"].map(corpus_of).map(corpus_vocab).to_numpy()
        self.group = rows["group"].astype("category").cat.codes.to_numpy()
        self.audio, self.max_samples = audio, int(max_sec * SR)
        self.rng = None

    def __len__(self):
        return len(self.uid)

    def __getitem__(self, i):
        if self.rng is None:
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(None if info is None else info.seed)
        wave = self.audio.get(int(self.uid[i]), self.max_samples, True, self.rng)
        return dict(wave=wave, score=self.score[i], listener=int(self.listener[i]), corpus=int(self.corpus[i]), group=int(self.group[i]))


class EvalClips(Dataset):
    def __init__(self, uids: np.ndarray, audio: Audio, max_sec: float):
        order = np.argsort(-audio.length[uids], kind="stable")  # long clips first: similar lengths share a batch
        self.uids, self.audio, self.max_samples = uids[order], audio, int(max_sec * SR)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        uid = int(self.uids[i])
        return dict(wave=self.audio.get(uid, self.max_samples, False), uid=uid)


class GroupBatchSampler:
    """Endless batches. mode 'group': each batch holds `groups_per_batch` (corpus, language) groups, so that ranking
    pairs can stay within one listening test and language. mode 'mixed': every row draws its group independently.
    A group is drawn with probability proportional to (its number of clips) ** alpha."""

    def __init__(self, rows: pd.DataFrame, batch_size: int, mode: str, groups_per_batch: int, alpha: float, seed: int):
        codes = rows["group"].astype("category").cat.codes.to_numpy()
        self.members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
        n_clips = rows.groupby(codes)["uid"].nunique().to_numpy().astype(np.float64)
        self.p = n_clips ** alpha / (n_clips ** alpha).sum()
        self.batch_size, self.mode, self.groups_per_batch = batch_size, mode, groups_per_batch
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        while True:
            if self.mode == "mixed":
                groups = self.rng.choice(len(self.p), self.batch_size, p=self.p)
                yield [int(self.rng.choice(self.members[g])) for g in groups]
            else:
                groups = self.rng.choice(len(self.p), self.groups_per_batch, p=self.p)
                per = self.batch_size // self.groups_per_batch
                batch = []
                for g in groups:
                    m = self.members[g]
                    batch.extend(self.rng.choice(m, per, replace=len(m) < per).tolist())
                yield batch


class Frontend:
    """Turns a list of waveforms into encoder inputs. 'wave' encoders (wav2vec 2.0, WavLM, HuBERT) take padded
    waveforms, normalised per utterance when their preprocessor says so; 'fbank' encoders (w2v-BERT 2.0) take
    filter-bank features from their own feature extractor."""

    def __init__(self, encoder_name: str):
        from transformers import AutoFeatureExtractor

        self.fe = AutoFeatureExtractor.from_pretrained(encoder_name)
        self.mode = "fbank" if type(self.fe).__name__ == "SeamlessM4TFeatureExtractor" else "wave"
        self.normalize = bool(getattr(self.fe, "do_normalize", False))
        self.pass_mask = bool(getattr(self.fe, "return_attention_mask", False))

    def __call__(self, waves: list[np.ndarray]) -> dict[str, torch.Tensor]:
        if self.mode == "fbank":
            out = self.fe(waves, sampling_rate=SR, return_tensors="pt", padding=True)
            return dict(input_features=out["input_features"], attention_mask=out["attention_mask"].long())
        lengths = torch.tensor([len(w) for w in waves])
        batch = torch.zeros(len(waves), int(lengths.max()))
        for i, w in enumerate(waves):
            w = torch.from_numpy(np.ascontiguousarray(w))
            if self.normalize:
                w = (w - w.mean()) / torch.sqrt(w.var(unbiased=False) + 1e-7)
            batch[i, : len(w)] = w
        return dict(input_values=batch, lengths=lengths)


def make_collate(frontend: Frontend, train: bool):
    def collate(items):
        out = frontend([it["wave"] for it in items])
        if train:
            out["score"] = torch.tensor([it["score"] for it in items], dtype=torch.float32)
            for key in ["listener", "corpus", "group"]:
                out[key] = torch.tensor([it[key] for it in items], dtype=torch.long)
        else:
            out["uid"] = torch.tensor([it["uid"] for it in items], dtype=torch.long)
        return out

    return collate
