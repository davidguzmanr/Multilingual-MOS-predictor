"""Move the packed training data between clusters through a private Hugging Face dataset repository.

  upload     push the packed directory (audio_*.npy, clips_*.parquet, ratings_*.parquet) with a SHA256SUMS file
  download   fetch it into a directory, verify the checksums, and pre-download the speech encoders

Run both on a node with internet access (a login node on Alliance clusters), logged in with `hf auth login`.

python scripts/packed_data.py upload   --data /network/scratch/g/guzmand/datasets/mos/packed
python scripts/packed_data.py download --data $SCRATCH/mos/packed
"""
from __future__ import annotations

import argparse
import hashlib
import os

from huggingface_hub import HfApi, snapshot_download

REPO = "davidguzmanr/multilingual-mos-predictor-packed"
ENCODERS = ["facebook/wav2vec2-xls-r-300m", "facebook/mms-300m", "microsoft/wavlm-large", "facebook/wav2vec2-base",
            "utter-project/mHuBERT-147", "facebook/w2v-bert-2.0"]
CARD = """---
license: other
---
# Packed training data of the Multilingual MOS predictor (private)

The four MOS corpora in the layout read by `mmos/` (https://github.com/davidguzmanr/Multilingual-MOS-predictor):
per corpus, `audio_<corpus>.npy` (all clips as one int16 array at 16 kHz), `clips_<corpus>.parquet` (one row per
clip: offset and length into the array, language, system, split fields) and `ratings_<corpus>.parquet` (one row per
rating, anonymous listener names). Built by `python -m mmos.prepare_data {new,pilot,somos,bvcc}`.

| corpus | source |
|---|---|
| `new` | the 14-language listening study (naturalness) |
| `pilot` | the OpenBibleTTS listening study (one overall score) |
| `somos` | SOMOS, clean split (CC BY-NC-SA 4.0) |
| `bvcc` | BVCC, VoiceMOS Challenge 2022 main track, without its one silent clip |

**This repository must stay private.** `audio_bvcc.npy` contains Blizzard Challenge samples, whose terms of use
forbid redistribution.

`SHA256SUMS` lists the checksum of every file; `scripts/packed_data.py download` verifies them.
"""


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def data_files(folder: str) -> list[str]:
    return sorted(f for f in os.listdir(folder) if f.endswith((".npy", ".parquet")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["upload", "download"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--no-encoders", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    if args.action == "upload":
        sums = "".join(f"{sha256(os.path.join(args.data, f))}  {f}\n" for f in data_files(args.data))
        open(os.path.join(args.data, "SHA256SUMS"), "w").write(sums)
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=args.data, allow_patterns=["*.npy", "*.parquet", "SHA256SUMS"])
        print(f"uploaded {len(data_files(args.data))} files to https://huggingface.co/datasets/{REPO} private={api.dataset_info(REPO).private}", flush=True)
    else:
        snapshot_download(REPO, repo_type="dataset", local_dir=args.data, allow_patterns=["*.npy", "*.parquet", "SHA256SUMS"])
        bad = [line.split()[1] for line in open(os.path.join(args.data, "SHA256SUMS")) if sha256(os.path.join(args.data, line.split()[1])) != line.split()[0]]
        print(f"data in {args.data}: {len(data_files(args.data))} files, " + ("all checksums match" if not bad else f"CHECKSUM MISMATCH: {bad}"), flush=True)
        if not args.no_encoders:
            for name in ENCODERS:
                snapshot_download(name, allow_patterns=["config.json", "preprocessor_config.json", "*.safetensors", "pytorch_model.bin"])
                print("encoder cached:", name, flush=True)
        raise SystemExit(1 if bad else 0)
