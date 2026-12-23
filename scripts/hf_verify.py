"""Check a private Hugging Face copy against its source: download it back and compare every clip.

For each split: the clip ids equal the official list, every audio file is byte-identical to the source, `mos`
equals the official mean, and the mean of the individual ratings reproduces it. Also checks that the repository is
private, that original/ is there, and that `datasets.load_dataset` can read and decode a row.

python scripts/hf_verify.py somos --src /network/scratch/g/guzmand/datasets/mos/somos/somos.zip
python scripts/hf_verify.py bvcc  --src <dir holding DATA/>
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import os
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("corpus", choices=["somos", "bvcc"])
ap.add_argument("--src", required=True)
args = ap.parse_args()
repo = f"davidguzmanr/{args.corpus}"
ok = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= bool(passed)
    print(f"  [{'ok' if passed else 'FAIL'}] {name} {detail}", flush=True)


info = HfApi().dataset_info(repo, files_metadata=True)
files = [s.rfilename for s in info.siblings]
print(f"{repo}: {len(files)} files, {sum((s.size or 0) for s in info.siblings) / 1e9:.2f} GB")
check("repository is private", info.private is True)
check("original/ files uploaded", sum(f.startswith("original/") for f in files) >= 5, f"({sum(f.startswith('original/') for f in files)} files)")
local = snapshot_download(repo, repo_type="dataset", local_dir=f"/tmp/{os.environ['USER']}/hf_verify/{args.corpus}")

if args.corpus == "somos":
    z = zipfile.ZipFile(args.src)
    audios = zipfile.ZipFile(io.BytesIO(z.read("audios.zip")))
    names = {os.path.basename(n)[:-4]: n for n in audios.namelist() if n.endswith(".wav")}
    source_audio = lambda cid: audios.read(names[cid])
    official = {}
    for split, part in [("train", "train"), ("validation", "valid"), ("test", "test")]:
        df = pd.read_csv(z.open(f"training_files/split1/clean/{part}_mos_list.txt"))
        official[split] = dict(zip(df["utteranceId"].str.replace(".wav", "", regex=False), df["mean"]))
    rating_mean = lambda ratings: np.mean([r["score"] for r in ratings if r["clean"]])
else:
    data = os.path.join(args.src, "DATA")
    source_audio = lambda cid: open(os.path.join(data, "wav", cid + ".wav"), "rb").read()
    official = {}
    for split, part in [("train", "train"), ("validation", "val"), ("test", "test")]:
        df = pd.read_csv(os.path.join(data, "sets", f"{part}_mos_list.txt"), names=["wav", "mean"])
        official[split] = dict(zip(df["wav"].str.replace(".wav", "", regex=False), df["mean"]))
    rating_mean = lambda ratings: np.mean([r["score"] for r in ratings])

total_clips = total_ratings = 0
total_hours = 0.0
for split, want in official.items():
    paths = sorted(glob.glob(os.path.join(local, "**", f"{split}-*.parquet"), recursive=True))
    rows = [r for p in paths for r in pq.read_table(p).to_pylist()]
    ids = [r["clip_id"] for r in rows]
    print(f" split {split}: {len(rows)} clips in {len(paths)} parquet files")
    check("clip ids equal the official list", len(ids) == len(set(ids)) and set(ids) == set(want), f"(official {len(want)})")
    bad_audio = sum(hashlib.md5(r["audio"]["bytes"]).digest() != hashlib.md5(source_audio(r["clip_id"])).digest() for r in rows)
    check("every audio file is byte-identical to the source", bad_audio == 0, f"({bad_audio} differ)")
    check("mos equals the official mean", max(abs(r["mos"] - want[r["clip_id"]]) for r in rows) < 1e-4)
    check("mean of the individual ratings reproduces mos", max(abs(rating_mean(r["ratings"]) - r["mos"]) for r in rows) < 1e-4)
    check("every clip has ratings and a system id", all(r["ratings"] and r["system_id"] for r in rows))
    total_clips += len(rows)
    total_ratings += sum(len(r["ratings"]) for r in rows)
    total_hours += sum(r["duration_s"] for r in rows) / 3600
    rates = sorted({r["sampling_rate"] for r in rows})
print(f" total: {total_clips} clips, {total_ratings} ratings, {total_hours:.1f} hours, sampling rates {rates}")

from datasets import load_dataset

row = next(iter(load_dataset(repo, split="validation", streaming=True)))
audio = row["audio"]
check("load_dataset reads and decodes a row", len(audio["array"]) > 0 and audio["sampling_rate"] == row["sampling_rate"],
      f"({row['clip_id']}, {len(audio['array']) / audio['sampling_rate']:.1f} s, {len(row['ratings'])} ratings)")
print("RESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED", flush=True)
os._exit(0 if ok else 1)  # skip interpreter teardown: the streaming reader's threads crash it after the result is printed
