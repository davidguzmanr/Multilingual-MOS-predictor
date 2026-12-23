"""Upload a private Hugging Face copy of a public MOS corpus: one row per clip (audio + every rating), in the
corpus's own train/validation/test splits, with the original rating and split files under original/.

python scripts/hf_upload.py somos --src /network/scratch/g/guzmand/datasets/mos/somos/somos.zip
python scripts/hf_upload.py bvcc  --src <dir holding DATA/, README.txt, LICENSE*.txt from the VoiceMOS 2022 main track>
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import zipfile

import pandas as pd
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, Features, Value
from huggingface_hub import HfApi

USER = "davidguzmanr"
CACHE = f"/tmp/{os.environ.get('USER', 'user')}/hf_upload_cache"
STATE: dict = {}


def clip_row(clip_id: str, wav: bytes, extra: dict) -> dict:
    info = sf.info(io.BytesIO(wav))
    return dict(clip_id=clip_id, audio=dict(bytes=wav, path=f"{clip_id}.wav"), sampling_rate=info.samplerate,
                duration_s=info.frames / info.samplerate, **extra)


# ----------------------------------------------------------------------------------------------- SOMOS
SOMOS_FEATURES = Features(dict(
    clip_id=Value("string"), audio=Audio(), sampling_rate=Value("int32"), duration_s=Value("float32"), dataset=Value("string"),
    system_id=Value("string"), model_id=Value("string"), sentence_id=Value("string"), mos=Value("float32"),
    ratings=[dict(annotator=Value("string"), score=Value("int32"), locale=Value("string"), is_native=Value("bool"),
                  clean=Value("bool"), listener_reliability=Value("float32"))],
))


def somos_state(src: str) -> dict:
    if "somos" not in STATE:
        z = zipfile.ZipFile(src)
        audios = zipfile.ZipFile(io.BytesIO(z.read("audios.zip")))
        wavs = {os.path.basename(n)[:-4]: n for n in audios.namelist() if n.endswith(".wav")}
        scores = pd.read_csv(z.open("raw_scores_with_metadata/raw_scores_removed_excess_gt.tsv"), sep="\t", dtype={"systemId": str, "listenerId": str})
        scores["utt"] = scores["utteranceId"]
        split, mos = {}, {}
        for part, name in [("train", "train"), ("valid", "validation"), ("test", "test")]:
            for line in z.open(f"training_files/split1/clean/{part}_mos_list.txt").read().decode().splitlines()[1:]:
                if line.strip():
                    utt, mean = line.split(",")
                    split[utt.replace(".wav", "")], mos[utt.replace(".wav", "")] = name, float(mean)
        STATE["somos"] = dict(audios=audios, wavs=wavs, by_utt=dict(tuple(scores.groupby("utt"))), split=split, mos=mos)
    return STATE["somos"]


def somos_rows(src: str, split: str):
    s = somos_state(src)
    for utt in sorted(s["wavs"]):
        if s["split"].get(utt, "other") != split:
            continue
        g = s["by_utt"].get(utt)
        ratings = [] if g is None else [
            dict(annotator=r.listenerId, score=int(r.choice), locale=str(r.locale), is_native=bool(r.isNative), clean=bool(r.clean),
                 listener_reliability=float(r.listenerReliability)) for r in g.itertuples()]
        first = None if g is None else g.iloc[0]
        yield clip_row(utt, s["audios"].read(s["wavs"][utt]), dict(
            dataset="SOMOS", system_id=None if first is None else first["systemId"], model_id=None if first is None else str(first["modelId"]),
            sentence_id=None if first is None else str(first["sentenceId"]), mos=s["mos"].get(utt), ratings=ratings))


SOMOS_CARD = """
# SOMOS (private copy)

Private copy of **SOMOS: The Samsung Open MOS Dataset for the Evaluation of Neural Text-to-Speech Synthesis**
(Maniati et al., Interspeech 2022), taken from the Zenodo release https://zenodo.org/records/7378801.
License of the original: CC BY-NC-SA 4.0.

- English, 200 TTS systems built on LJ Speech plus natural speech, naturalness rated 1-5 by crowd listeners.
- One row per clip (20,100 clips: 20,000 synthetic and 100 natural, the latter with ids starting `gt_`): the original
  audio, and `ratings`, the list of individual ratings from `raw_scores_removed_excess_gt.tsv`, the file the authors
  built their splits from. `clean` marks the ratings they kept after their quality checks.
- Splits `train` / `validation` / `test` are the authors' split 1. `mos` is the mean in the **clean** version of that
  split (`training_files/split1/clean`), i.e. the mean of the ratings with `clean` true.
- `original/` holds the release's rating, split and transcript files unchanged, including the full `raw_scores.tsv`
  with the extra ratings collected for natural clips.
"""


# ------------------------------------------------------------------------------------------------ BVCC
BVCC_FEATURES = Features(dict(
    clip_id=Value("string"), audio=Audio(), sampling_rate=Value("int32"), duration_s=Value("float32"), dataset=Value("string"),
    system_id=Value("string"), mos=Value("float32"),
    ratings=[dict(annotator=Value("string"), score=Value("int32"), age_range=Value("string"), gender=Value("string"),
                  hearing_impairment=Value("string"))],
))


def bvcc_rows(src: str, split: str):
    sets = {"train": ("TRAINSET", "train_mos_list.txt"), "validation": ("DEVSET", "val_mos_list.txt"), "test": ("TESTSET", "test_mos_list.txt")}[split]
    data = os.path.join(src, "DATA")
    df = pd.read_csv(os.path.join(data, "sets", sets[0]), names=["sys", "wav", "rating", "ignore", "info"])
    mos = dict(line.strip().split(",") for line in open(os.path.join(data, "sets", sets[1])) if line.strip())
    for wav, g in df.groupby("wav", sort=True):
        ratings = []
        for r in g.itertuples():
            info = r.info.split("_")
            ratings.append(dict(annotator=info[2], score=int(r.rating), age_range=info[1], gender=info[3], hearing_impairment=info[-1]))
        yield clip_row(wav[:-4], open(os.path.join(data, "wav", wav), "rb").read(),
                       dict(dataset="BVCC", system_id=g["sys"].iloc[0], mos=float(mos[wav]), ratings=ratings))


BVCC_CARD = """
# BVCC, VoiceMOS Challenge 2022 main track (private copy)

Private copy of the **BVCC** dataset (Cooper and Yamagishi, SSW 2021) as distributed for the main track of the
VoiceMOS Challenge 2022 (Huang et al., 2022): https://zenodo.org/records/6572573, built with the release's own
scripts (16 kHz, sv56 amplitude normalisation).

**This repository must stay private and must not be shared.** It contains samples from the Blizzard Challenges
2008-2016, whose terms of use forbid redistribution (https://www.cstr.ed.ac.uk/projects/blizzard/data.html). The
Voice Conversion Challenge and ESPnet-TTS samples have their own licenses, see `original/`.

- English, 187 systems (Blizzard Challenge, Voice Conversion Challenge, ESPnet-TTS), naturalness rated 1-5,
  8 ratings per clip, by listeners in Japan.
- One row per clip: the processed 16 kHz audio and `ratings`, the list of individual ratings with the listener's
  id and demographic fields from `TRAINSET` / `DEVSET` / `TESTSET`. `mos` is the mean from the official lists.
- Splits `train` / `validation` / `test` are the challenge's train, dev and test sets.
- File names are the challenge's obfuscated ones; `original/secret_*_mappings.txt` map them to the source systems.
- `original/` holds the rating and split files, licenses and README of the release unchanged.
"""


def push(name: str, features: Features, rows, src: str, splits: list[str], card: str, originals: str) -> None:
    repo = f"{USER}/{name}"
    splits = [s for s in splits if next(iter(rows(src, s)), None) is not None]  # from_generator rejects an empty split
    data = DatasetDict({s: Dataset.from_generator(rows, gen_kwargs=dict(src=src, split=s), features=features, cache_dir=CACHE) for s in splits})
    print({s: len(d) for s, d in data.items()}, flush=True)
    data.push_to_hub(repo, private=True, max_shard_size="500MB")
    api = HfApi()
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=originals, path_in_repo="original")
    readme = open(api.hf_hub_download(repo, "README.md", repo_type="dataset", force_download=True)).read()
    api.upload_file(path_or_fileobj=(readme.rstrip() + "\n" + card).encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    info = api.dataset_info(repo)
    print(f"uploaded https://huggingface.co/datasets/{repo} private={info.private}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["somos", "bvcc"])
    ap.add_argument("--src", required=True)
    args = ap.parse_args()
    originals = os.path.join(CACHE, f"original_{args.corpus}")
    shutil.rmtree(originals, ignore_errors=True)
    os.makedirs(originals)
    if args.corpus == "somos":
        z = zipfile.ZipFile(args.src)
        z.extractall(originals, [n for n in z.namelist() if n != "audios.zip"])
        push("somos", SOMOS_FEATURES, somos_rows, args.src, ["train", "validation", "test"], SOMOS_CARD, originals)
    else:
        shutil.copytree(os.path.join(args.src, "DATA", "sets"), os.path.join(originals, "sets"))
        for f in os.listdir(args.src):
            if f.endswith(".txt") or f == "mydata_system.csv":
                shutil.copy(os.path.join(args.src, f), originals)
        shutil.copy(os.path.join(args.src, "DATA", "mydata_system.csv"), originals)
        push("bvcc", BVCC_FEATURES, bvcc_rows, args.src, ["train", "validation", "test"], BVCC_CARD, originals)
