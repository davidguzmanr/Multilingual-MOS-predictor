"""Pack MOS corpora into one layout: clips_{corpus}.parquet, ratings_{corpus}.parquet, audio_{corpus}.npy.

- audio_{corpus}.npy: all clips of the corpus as one int16 array at 16 kHz (few big files: the scratch file quota is tight).
- clips: one row per clip (offset/length into the audio array, language, system, text source, split fields).
- ratings: one row per rating. Listener names are anonymous ("new/Hausa/r2"); annotator emails are never written.

Splits (see README): TEST_LANGS are never trained on; the other in-house languages are in 5 folds grouped by
language (dev = one fold of unseen languages); `heldout_sent` marks ~15% of sentences of every language, which are
kept out of training so that seen-language performance can be measured.

Usage: python -m mmos.prepare_data {new,pilot,somos,bvcc} [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import os
import re
import unicodedata
import urllib.parse
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
OUT = "/network/scratch/g/guzmand/datasets/mos/packed"
ANNOTATIONS = "/home/mila/g/guzmand/scratch/Repositories/Multilingual-MOS/data/annotations"
NEW_REPO = "davidguzmanr/multilingual-mos-listening-test"
PILOT_REPO = "davidguzmanr/open-bible-tts-mos"

TEST_LANGS = ["Yoruba", "Turkish", "Japanese"]
FOLDS = {
    "A": ["Swahili", "Shona"],
    "B": ["Haitian Creole", "French", "Spanish"],
    "C": ["Hindi", "Telugu"],
    "D": ["Hausa", "Oromo", "Arabic"],
    "E": ["Vietnamese", "Indonesian", "Korean", "German"],
}
LANG2FOLD = {lang: fold for fold, langs in FOLDS.items() for lang in langs}
LANG2FOLD.update({lang: "test" for lang in TEST_LANGS})
HELDOUT_SENT_FRAC = 0.15


def to_16k_int16(wave: np.ndarray, sr: int) -> np.ndarray:
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = wave.astype(np.float32)
    if sr != SR:
        import soxr

        wave = soxr.resample(wave, sr, SR, quality="HQ")
    return np.round(np.clip(wave, -1.0, 1.0) * 32767.0).astype(np.int16)


def likert(value) -> float:
    """'4 - Mostly natural' -> 4.0 (the raw exports hold the choice label; older ones hold the number)."""
    score = float(str(value).strip().split()[0])
    assert 1 <= score <= 5, value
    return score


def sent_key(lang: str, text: str) -> str:
    norm = "".join(ch for ch in unicodedata.normalize("NFKC", str(text)).casefold() if ch.isalnum())
    return hashlib.md5(f"{lang}|{norm}".encode()).hexdigest()[:16]


def mark_heldout_sentences(clips: pd.DataFrame) -> pd.Series:
    """~15% of the sentences (all systems of a sentence together). The choice depends only on the hash of
    (language, text), so a sentence used in both the pilot and the new study is held out in both or in neither."""
    return clips["sent_key"].map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 100 < round(100 * HELDOUT_SENT_FRAC))


def write(out: str, corpus: str, clips: list[dict], ratings: list[dict], audio: list[np.ndarray]) -> None:
    os.makedirs(out, exist_ok=True)
    c = pd.DataFrame(clips)
    lengths = np.array([len(a) for a in audio], dtype=np.int64)
    c["n_samples"] = lengths
    c["offset"] = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    c["duration_s"] = lengths / SR
    r = pd.DataFrame(ratings)
    c["mean_score"] = c["clip_key"].map(r.groupby("clip_key")["score"].mean())
    c["n_ratings"] = c["clip_key"].map(r.groupby("clip_key").size())
    assert c["clip_key"].is_unique and c["mean_score"].notna().all()
    np.save(os.path.join(out, f"audio_{corpus}.npy"), np.concatenate(audio))
    c.to_parquet(os.path.join(out, f"clips_{corpus}.parquet"), index=False)
    r.to_parquet(os.path.join(out, f"ratings_{corpus}.parquet"), index=False)
    print(f"[{corpus}] clips={len(c)} ratings={len(r)} listeners={r['listener'].nunique()} hours={lengths.sum() / SR / 3600:.1f}")
    print(c.groupby(["fold", "lang"]).agg(clips=("clip_key", "size"), heldout=("heldout_sent", "sum"), mean=("mean_score", "mean")).round(2).to_string())


def prepare_new(out: str) -> None:
    from huggingface_hub import snapshot_download

    clips, ratings, audio = [], [], []
    for path in sorted(glob.glob(os.path.join(ANNOTATIONS, "*.csv"))):
        lang = os.path.basename(path)[:-4]
        df = pd.read_csv(path, usecols=["annotator", "audio_url", "naturalness", "intelligibility", "reference_text"])
        rater = {a: f"new/{lang}/r{i}" for i, a in enumerate(sorted(df["annotator"].unique()))}
        parts = df["audio_url"].str.extract(r"resolve/([0-9a-f]+)/(.+)$")
        df["rev"], df["relpath"] = parts[0], parts[1].map(urllib.parse.unquote)
        for rev in df["rev"].unique():
            snap = snapshot_download(NEW_REPO, repo_type="dataset", revision=rev, allow_patterns=[f"{lang}/*"])
            for relpath, g in df[df["rev"] == rev].groupby("relpath", sort=True):
                _, system, source, fname = relpath.split("/")
                wave, sr = sf.read(os.path.join(snap, relpath), dtype="float32", always_2d=False)
                key = f"new/{relpath}"
                text = g["reference_text"].iloc[0]
                clips.append(dict(clip_key=key, corpus="new", lang=lang, system=system, text_source=source, text=text,
                                  sent_key=sent_key(lang, text), orig_sr=sr, fold=LANG2FOLD[lang]))
                audio.append(to_16k_int16(wave, sr))
                for _, row in g.iterrows():
                    ratings.append(dict(clip_key=key, listener=rater[row["annotator"]], score=likert(row["naturalness"]),
                                        intelligibility=likert(row["intelligibility"])))
        print(f"  {lang}: {sum(c['lang'] == lang for c in clips)} clips", flush=True)
    c = pd.DataFrame(clips)
    held = mark_heldout_sentences(c)
    for clip, h in zip(clips, held):
        clip["heldout_sent"] = bool(h)
    write(out, "new", clips, ratings, audio)


def prepare_pilot(out: str) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    snap = snapshot_download(PILOT_REPO, repo_type="dataset")
    clips, ratings, audio = [], [], []
    for path in sorted(glob.glob(os.path.join(snap, "*", "*.parquet"))):
        lang = os.path.basename(os.path.dirname(path)).replace("_", " ").title()
        df = pq.ParquetFile(path).read().to_pandas()
        rater = {a: f"pilot/{lang}/r{i}" for i, a in enumerate(sorted(df["annotator"].unique()))}
        for clip_id, g in df.groupby("clip_id", sort=True):
            first = g.iloc[0]
            wave, sr = sf.read(io.BytesIO(first["audio"]["bytes"]), dtype="float32", always_2d=False)
            key = f"pilot/{lang}/{clip_id}"
            clips.append(dict(clip_key=key, corpus="pilot", lang=lang, system=first["model"], text_source=first["dataset"],
                              text=first["text"], sent_key=sent_key(lang, first["text"]), orig_sr=sr, fold=LANG2FOLD[lang]))
            audio.append(to_16k_int16(wave, sr))
            for _, row in g.iterrows():
                ratings.append(dict(clip_key=key, listener=rater[row["annotator"]], score=float(row["mos"]), intelligibility=np.nan))
        print(f"  {lang}: {sum(c['lang'] == lang for c in clips)} clips", flush=True)
    c = pd.DataFrame(clips)
    held = mark_heldout_sentences(c)
    for clip, h in zip(clips, held):
        clip["heldout_sent"] = bool(h)
    write(out, "pilot", clips, ratings, audio)


def prepare_somos(out: str, zip_path: str) -> None:
    """SOMOS (English), the authors' 'clean' split: individual ratings from training_files/split1/clean/{TRAINSET,
    VALIDSET,TESTSET}; wavs are read straight from the nested zip. Clip ids are kept as released, including the
    'gt_' prefix of the 100 natural recordings."""
    z = zipfile.ZipFile(zip_path)
    audios = zipfile.ZipFile(io.BytesIO(z.read("audios.zip")))  # nested, stored uncompressed (4 GB in memory)
    wavs = {os.path.basename(n)[:-4]: n for n in audios.namelist() if n.endswith(".wav")}
    parts = []
    for name, fold in [("TRAINSET", "en_train"), ("VALIDSET", "en_dev"), ("TESTSET", "en_test")]:
        df = pd.read_csv(z.open(f"training_files/split1/clean/{name}"), dtype=str)
        df["fold"] = fold
        parts.append(df)
    scores = pd.concat(parts, ignore_index=True)
    scores["utt"] = scores["utteranceId"].str.replace(".wav", "", regex=False)
    assert scores["utt"].isin(wavs).all(), "a rated clip has no audio"
    clips, ratings, audio = [], [], []
    for utt, g in scores.groupby("utt", sort=True):
        wave, sr = sf.read(io.BytesIO(audios.read(wavs[utt])), dtype="float32", always_2d=False)
        key = f"somos/{utt}"
        clips.append(dict(clip_key=key, corpus="somos", lang="English", system=g["systemId"].iloc[0], text_source="somos", text="",
                          sent_key=utt.rsplit("_", 1)[0], orig_sr=sr, fold=g["fold"].iloc[0], heldout_sent=False))
        audio.append(to_16k_int16(wave, sr))
        ratings.extend(dict(clip_key=key, listener=f"somos/{l}", score=float(c), intelligibility=np.nan) for l, c in zip(g["listenerId"], g["choice"]))
        if len(clips) % 4000 == 0:
            print(f"  somos: {len(clips)} clips", flush=True)
    write(out, "somos", clips, ratings, audio)
    # the packed means must equal the official ones
    official = pd.concat([pd.read_csv(z.open(f"training_files/split1/clean/{p}_mos_list.txt")) for p in ["train", "valid", "test"]])
    official = official.set_index(official["utteranceId"].str.replace(".wav", "", regex=False))["mean"]
    packed = pd.read_parquet(os.path.join(out, "clips_somos.parquet")).set_index("clip_key")["mean_score"]
    diff = (packed.rename(lambda k: k[len("somos/"):]) - official).abs()
    print(f"  somos: {len(packed)} clips; largest difference from the official mean MOS: {diff.max():.6f}; clips without an official mean: {int(diff.isna().sum())}")


def prepare_bvcc(out: str, root: str) -> None:
    """BVCC (VoiceMOS 2022 main track) from an assembled phase1-main/DATA directory."""
    clips, ratings, audio = [], [], []
    for part, fold in [("TRAINSET", "en_train"), ("DEVSET", "en_dev"), ("TESTSET", "en_test")]:
        path = os.path.join(root, "sets", part)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, names=["sys", "wav", "rating", "ignore", "info"])
        df["listener"] = "bvcc/" + df["info"].str.split("_").str[2]
        for wav, g in df.groupby("wav", sort=True):
            if not os.path.exists(os.path.join(root, "wav", wav)) or wav == "sys4bafa-uttc2e86f6.wav":
                continue  # Blizzard samples are absent until scripts/build_bvcc.sh has run; the named clip is silence (UTMOS22 drops it too)
            wave, sr = sf.read(os.path.join(root, "wav", wav), dtype="float32", always_2d=False)
            key = f"bvcc/{wav[:-4]}"
            clips.append(dict(clip_key=key, corpus="bvcc", lang="English", system=g["sys"].iloc[0], text_source="bvcc", text="",
                              sent_key=wav[:-4].split("-")[-1], orig_sr=sr, fold=fold, heldout_sent=False))
            audio.append(to_16k_int16(wave, sr))
            for _, row in g.iterrows():
                ratings.append(dict(clip_key=key, listener=row["listener"], score=float(row["rating"]), intelligibility=np.nan))
    write(out, "bvcc", clips, ratings, audio)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["new", "pilot", "somos", "bvcc"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--src", default=None, help="somos: path to somos.zip; bvcc: path to phase1-main/DATA")
    args = ap.parse_args()
    if args.corpus == "new":
        prepare_new(args.out)
    elif args.corpus == "pilot":
        prepare_pilot(args.out)
    elif args.corpus == "somos":
        prepare_somos(args.out, args.src or "/network/scratch/g/guzmand/datasets/mos/somos/somos.zip")
    else:
        prepare_bvcc(args.out, args.src)
