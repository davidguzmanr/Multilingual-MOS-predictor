"""Summarise a sweep: one row per configuration.

For each run the stopping step is the one with the best dev score (mean utterance-level SRCC over the unseen dev
languages of its fold). Reported per configuration, averaged over its folds:
  dev      unseen-language SRCC from cross-validation (use this to compare configurations)
  seen     SRCC on held-out sentences of the training languages
  test     SRCC on the locked test languages, per fold model, new-study naturalness and pilot score separately
  test_ens the same after averaging the predictions of the fold models
Select configurations on `dev`; look at `test` only for the configuration you selected.

python scripts/aggregate.py ROOT [--data PACKED_DIR] [--show-test]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--data", help="packed data directory; default: the frozen copy in ROOT/data")
ap.add_argument("--show-test", action="store_true")
args = ap.parse_args()

clips = pd.concat([pd.read_parquet(p) for p in glob.glob(os.path.join(args.data or os.path.join(args.root, "data"), "clips_*.parquet"))]).set_index("clip_key")
rows, test_preds = [], {}
for run_dir in sorted(glob.glob(os.path.join(args.root, "runs", "*"))):
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        continue
    name = os.path.basename(run_dir)
    tag = name.split("__f")[0]
    m = pd.DataFrame([json.loads(line) for line in open(path)]).drop_duplicates(["step", "set", "corpus", "lang"], keep="last")
    dev = m[m["set"] == "dev"].groupby("step")["srcc"].mean()
    best = int(dev.idxmax())
    at = m[m["step"] == best]
    row = dict(tag=tag, run=name, done=os.path.exists(os.path.join(run_dir, "done.json")), last_step=int(m["step"].max()), best_step=best, dev=dev.max())
    for (s, corpus), g in at.groupby(["set", "corpus"]):
        row[f"{s}/{corpus}"] = g["srcc"].mean()
    rows.append(row)
    p = pd.read_parquet(os.path.join(run_dir, "preds", f"step_{best:06d}.parquet"))
    test_preds.setdefault(tag, []).append(p[p["set"] == "test"].set_index("clip_key")["pred"])

runs = pd.DataFrame(rows)
if runs.empty:
    raise SystemExit("no runs with metrics yet")
runs.to_csv(os.path.join(args.root, "summary_runs.csv"), index=False)
order = list(dict.fromkeys(runs["tag"]))
num = [c for c in runs.columns if "/" in c or c == "dev"]
summary = runs.groupby("tag")[num].mean().loc[order]
summary.insert(0, "runs", runs.groupby("tag").size().loc[order])
summary.insert(1, "done", runs.groupby("tag")["done"].sum().loc[order])
for tag, preds in test_preds.items():
    ens = pd.concat(preds, axis=1).mean(axis=1).rename("pred").to_frame().join(clips[["corpus", "lang", "mean_score"]])
    for corpus, g in ens.groupby("corpus"):
        summary.loc[tag, f"test_ens/{corpus}"] = np.mean([spearmanr(h["pred"], h["mean_score"])[0] for _, h in g.groupby("lang")])
if not args.show_test:
    summary = summary[[c for c in summary.columns if not c.startswith("test")]]
summary.to_csv(os.path.join(args.root, "summary.csv"))
pd.set_option("display.width", 250)
print(summary.round(3).to_string())
print(f"\n{int(runs['done'].sum())} of {len(runs)} started runs are finished. Per-run table: {os.path.join(args.root, 'summary_runs.csv')}")
