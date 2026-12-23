"""Audit the packed training data: completeness against the sources, label sanity, audio sanity, and split hygiene.

Prints [ok] / [FAIL] per check; never prints rating rows or annotator identities.

python scripts/audit_data.py [--data PACKED_DIR]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmos.data import FOLDS, build_rows, load_packed, split_sets  # noqa: E402
from mmos.prepare_data import ANNOTATIONS, LANG2FOLD, TEST_LANGS, likert  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/network/scratch/g/guzmand/datasets/mos/packed")
args = ap.parse_args()
MOS = "/network/scratch/g/guzmand/datasets/mos"
fails = []


def check(name: str, passed: bool, detail: str = "") -> None:
    if not passed:
        fails.append(name)
    print(f"  [{'ok' if passed else 'FAIL'}] {name}{' ' + detail if detail else ''}", flush=True)


clips, ratings = load_packed(args.data)
pd.set_option("display.width", 220)

print("== 1. What is in the packed data")
overview = clips.groupby("corpus").agg(clips=("uid", "size"), languages=("lang", "nunique"), systems=("system", "nunique"),
                                       hours=("duration_s", lambda s: round(s.sum() / 3600, 1)))
overview["ratings"] = ratings.groupby(ratings["clip_key"].str.split("/").str[0]).size()
overview["listeners"] = ratings.groupby(ratings["clip_key"].str.split("/").str[0])["listener"].nunique()
print(overview.to_string())

print("\n== 2. Completeness against the sources")
per_clip = ratings.groupby("clip_key").size()
new, pilot = clips[clips.corpus == "new"], clips[clips.corpus == "pilot"]
# new study: raw annotation exports
raw = []
for path in sorted(glob.glob(os.path.join(ANNOTATIONS, "*.csv"))):
    d = pd.read_csv(path, usecols=["audio_url", "naturalness"])
    d["lang"] = os.path.basename(path)[:-4]
    raw.append(d)
raw = pd.concat(raw)
raw["score"] = raw["naturalness"].map(likert)
check("new study: every rating of the 14 exports is packed", len(raw) == (ratings.clip_key.str.startswith("new/")).sum(), f"({len(raw)} ratings)")
check("new study: 14 languages, 306 clips each (304 for Haitian Creole and Hausa)", new.groupby("lang").size().to_dict() ==
      {lang: (304 if lang in ["Haitian Creole", "Hausa"] else 306) for lang in sorted(new.lang.unique())} and new.lang.nunique() == 14)
check("new study: exactly 5 ratings per clip from 5 raters per language", (per_clip[new.clip_key] == 5).all() and
      (ratings[ratings.clip_key.str.startswith("new/")].groupby(ratings.clip_key.str.split("/").str[1])["listener"].nunique() == 5).all())
check("new study: packed mean naturalness equals the mean of the raw exports", abs(new.mean_score.mean() - raw.score.mean()) < 1e-9 and
      np.allclose(new.groupby("lang").mean_score.mean().sort_index(), raw.groupby(["lang", "audio_url"]).score.mean().groupby("lang").mean().sort_index()))
ref = pd.read_csv("/home/mila/g/guzmand/scratch/Repositories/Multilingual-MOS/data/hf-upload/clips.csv")
ref["clip_key"] = "new/" + ref["path"]
m = new.merge(ref[["clip_key", "duration_s", "sample_rate"]], on="clip_key", how="left", suffixes=("", "_ref"))
check("new study: every clip is in the study's clip table, with the same duration and sampling rate",
      m.duration_s_ref.notna().all() and (m.duration_s - m.duration_s_ref).abs().max() < 0.02 and (m.orig_sr == m.sample_rate).all(),
      f"(largest duration difference {(m.duration_s - m.duration_s_ref).abs().max():.3f} s)")
# pilot: paper table 4
check("pilot: 10 languages, 340 clips each (320 for Haitian Creole), 3 ratings per clip", (per_clip[pilot.clip_key] == 3).all() and
      pilot.groupby("lang").size().to_dict() == {lang: (320 if lang == "Haitian Creole" else 340) for lang in sorted(pilot.lang.unique())} and pilot.lang.nunique() == 10)
TABLE4 = {"Haitian Creole": [2.70, 4.82, 2.18, 2.90, 2.37, 2.17], "Hausa": [4.50, 4.13, 2.96, 3.72, 3.23, 2.85], "Hindi": [3.10, 4.83, 3.62, 3.43, 3.08, 2.29],
          "Oromo": [3.58, 2.50, 3.49, 4.18, 3.21, 3.11], "Shona": [4.26, 2.92, 2.75, 3.13, 2.66, 2.63], "Swahili": [4.14, 4.88, 4.71, 4.55, 3.80, 3.36],
          "Telugu": [4.26, 4.77, 4.59, 4.24, 3.41, 3.36], "Turkish": [3.81, 4.81, 3.26, 3.33, 3.16, 2.44], "Vietnamese": [4.15, 4.54, 4.36, 3.56, 3.11, 2.91],
          "Yoruba": [3.94, 2.36, 2.83, 2.93, 2.61, 2.23]}
order = ["ground-truth", "Gemini", "OmniVoice", "EveryVoice", "VITS", "F5"]
got = pilot.groupby(["lang", "system"]).mean_score.mean().unstack()[order]
diff = max(abs(got.loc[lang, s] - v) for lang, vals in TABLE4.items() for s, v in zip(order, vals))
check("pilot: per-language, per-system MOS reproduces Table 4 of the paper", diff < 0.006, f"(largest difference {diff:.3f})")
# SOMOS and BVCC: official lists
z = zipfile.ZipFile(f"{MOS}/somos/somos.zip")
off = pd.concat([pd.read_csv(z.open(f"training_files/split1/clean/{p}_mos_list.txt")).assign(fold=f) for p, f in [("train", "en_train"), ("valid", "en_dev"), ("test", "en_test")]])
off["clip_key"] = "somos/" + off["utteranceId"].str.replace(".wav", "", regex=False)
m = clips[clips.corpus == "somos"].merge(off, on="clip_key", how="outer", suffixes=("", "_off"))
check("SOMOS: all 20,100 clips of the official clean split, same split and same mean MOS", len(m) == 20100 and m.uid.notna().all() and
      (m.fold == m.fold_off).all() and (m.mean_score - m["mean"]).abs().max() < 1e-6)
tar_sets = {}
import tarfile
with tarfile.open(f"{MOS}/voicemos2022/bvcc_main_DATA.tar") as tf:
    for p, f in [("train", "en_train"), ("val", "en_dev"), ("test", "en_test")]:
        tar_sets[f] = pd.read_csv(tf.extractfile(f"DATA/sets/{p}_mos_list.txt"), names=["wav", "mean"])
off = pd.concat([v.assign(fold=f) for f, v in tar_sets.items()])
off["clip_key"] = "bvcc/" + off["wav"].str.replace(".wav", "", regex=False)
m = clips[clips.corpus == "bvcc"].merge(off, on="clip_key", how="outer", suffixes=("", "_off"))
missing = m[m.uid.isna()].clip_key.tolist()
check("BVCC: all 7,106 official clips except the deliberately silent one, same split, same mean MOS, 8 ratings each", missing == ["bvcc/sys4bafa-uttc2e86f6"] and
      (m.dropna(subset=["uid"]).fold == m.dropna(subset=["uid"]).fold_off).all() and (m.mean_score - m["mean"]).abs().max() < 1e-6 and
      (per_clip[clips[clips.corpus == "bvcc"].clip_key] == 8).all())

print("\n== 3. Labels")
check("every rating is an integer from 1 to 5, none missing", ratings.score.isin([1, 2, 3, 4, 5]).all())
check("every clip has a mean score, a system, a language and a fold", clips[["mean_score", "system", "lang", "fold", "sent_key"]].notna().all().all())
check("clip ids are unique across the four corpora", clips.clip_key.is_unique)
inhouse = ratings[ratings.clip_key.str.split("/").str[0].isin(["new", "pilot"])]
langs_per_listener = inhouse.assign(lang=inhouse.clip_key.str.split("/").str[1]).groupby("listener")["lang"].nunique()
check("each in-house rater rated one language only", (langs_per_listener == 1).all(), f"({len(langs_per_listener)} raters)")
hist = ratings.assign(corpus=ratings.clip_key.str.split("/").str[0]).groupby("corpus").score.value_counts(normalize=True).unstack().round(2)
print("  share of each score:\n" + hist.to_string().replace("\n", "\n  "))

print("\n== 4. Audio")
stats = []
for corpus, g in clips.groupby("corpus"):
    arr = np.load(os.path.join(args.data, f"audio_{corpus}.npy"), mmap_mode="r")
    check(f"{corpus}: clip offsets tile the audio file exactly", int(g.offset.iloc[0]) == 0 and (g.offset.to_numpy()[1:] == (g.offset + g.n_samples).to_numpy()[:-1]).all()
          and int(g.offset.iloc[-1] + g.n_samples.iloc[-1]) == len(arr))
    for uid, off_, n in zip(g.uid, g.offset, g.n_samples):
        x = np.asarray(arr[off_:off_ + n], dtype=np.float32) / 32768
        stats.append(dict(uid=uid, rms_db=20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9), peak=np.abs(x).max(), md5=hashlib.md5(arr[off_:off_ + n].tobytes()).hexdigest()))
a = clips.merge(pd.DataFrame(stats), on="uid")
check("no clip is digital silence", (a.peak > 0).all())
quiet = a[a.rms_db < -55]
print(f"  note: {len(quiet)} clips are very quiet (below -55 dB), as in their sources: "
      + str(quiet.groupby(["corpus", "lang", "system"]).size().to_dict()) + f"; their mean score is {quiet.mean_score.mean():.2f}")
check("no empty or sub-0.5 s clip", (a.duration_s >= 0.5).all(), f"(shortest {a.duration_s.min():.2f} s)")
print("  per corpus: duration s (min / median / max), clips over 16 s (centre-cropped at evaluation), median level dB, clips at full scale, source sampling rates")
for corpus, g in a.groupby("corpus"):
    print(f"   {corpus:6} {g.duration_s.min():5.2f} / {g.duration_s.median():5.2f} / {g.duration_s.max():5.2f}   over 16 s: {int((g.duration_s > 16).sum()):4d}   "
          f"{g.rms_db.median():6.1f} dB   full scale: {int((g.peak >= 0.999).sum()):4d}   {g.orig_sr.value_counts().to_dict()}")

print("\n== 5. Splits")
print("  test (never trained on):", TEST_LANGS, "| folds:", {f: sorted(lang for lang, ff in LANG2FOLD.items() if ff == f) for f in FOLDS})
ok_lang = ok_sent = ok_dup = True
c = clips.set_index("uid")
dup_groups = a.groupby("md5").uid.apply(list)
dup_groups = dup_groups[dup_groups.map(len) > 1]
for fold in FOLDS + ["all"]:
    s = split_sets(clips, fold, ["somos", "bvcc"] if fold == "all" else ["new", "pilot", "somos", "bvcc"])
    train = c.loc[s["train"]]
    train_langs = set(train[train.corpus.isin(["new", "pilot"])].lang)
    evals = np.concatenate([v for k, v in s.items() if k != "train"])
    ok_lang &= not (train_langs & (set(c.loc[s["dev"], "lang"]) | set(TEST_LANGS))) and not (set(s["train"]) & set(evals))
    ok_sent &= not (set(c.loc[s["seen"], "sent_key"]) & set(train.sent_key))
    train_set, eval_set = set(s["train"]), set(evals)
    ok_dup &= not any(set(g) & train_set and set(g) & eval_set for g in dup_groups)
    rows = build_rows(clips, ratings, s["train"], True, "corpus")
    print(f"   dev fold {fold:3}: train {len(train):5d} clips ({len(train_langs):2d} in-house languages, {len(rows):6d} rating rows) | " +
          " ".join(f"{k} {len(v)}" for k, v in s.items() if k != "train"))
check("no test or dev language, and no evaluation clip, is in any training set", ok_lang)
check("no held-out sentence appears in training (in either study)", ok_sent)
check("no identical audio is on both sides of a train/evaluation split", ok_dup, f"({len(dup_groups)} groups of identical audio in total)")
check("every one of the 14 non-test languages is dev exactly once", sorted(lang for f in FOLDS for lang, ff in LANG2FOLD.items() if ff == f) ==
      sorted(set(clips[clips.corpus.isin(['new', 'pilot'])].lang) - set(TEST_LANGS)))
print("\nRESULT:", "ALL CHECKS PASSED" if not fails else f"{len(fails)} CHECK(S) FAILED: {fails}", flush=True)
