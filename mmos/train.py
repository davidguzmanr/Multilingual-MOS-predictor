"""Train one configuration. Resumable (last.pt) and idempotent (done.json): safe to requeue or submit twice.

python -m mmos.train --grid grid.jsonl --index 3 --out RUNS_DIR --data PACKED_DIR
python -m mmos.train --config '{"name": "debug", "steps": 200}' --out RUNS_DIR --data PACKED_DIR

Outputs in RUNS_DIR/<name>/: config.json, vocab.json, train_log.jsonl, metrics.jsonl (one line per step, set,
corpus and language), preds/step_*.parquet (predictions for every evaluation clip at every evaluation step, so
the stopping step can be chosen from dev afterwards), best.pt (weights at the best dev step), done.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from mmos.data import (Audio, EvalClips, Frontend, GroupBatchSampler, TrainRows, build_rows, load_packed, make_collate,
                       mean_listener_name, split_sets)
from mmos.model import MOSModel, compute_loss

DEFAULTS = dict(
    name="default", seed=0, dev_fold="A",
    encoder="facebook/wav2vec2-xls-r-300m", layers="weighted", head="blstm", output="linear", freeze_encoder=False,
    use_listener=True, use_corpus=True, mean_listener="corpus",
    train_corpora=["new", "pilot", "somos", "bvcc"],
    loss="utmos22", w_reg=1.0, w_rank=0.5, tau=0.25, margin=0.1, rank_pairs="within",
    batch_mode="group", groups_per_batch=2, group_alpha=0.5, batch_size=16,
    steps=20000, warmup=2000, lr_enc=1e-5, lr_head=1e-4, weight_decay=0.01, grad_clip=1.0, amp=True,
    eval_every=2000, early_evals=[500, 1000], eval_batch_size=16, max_train_sec=10.0, max_eval_sec=16.0, workers=3,
    debug_eval_clips=0,  # > 0: evaluate on this many clips per set only (smoke tests)
)


def eval_ids(clips: pd.DataFrame, uids: np.ndarray, listener_vocab: dict, corpus_vocab: dict, mode: str) -> dict[int, tuple[int, list[int]]]:
    """For every evaluation clip: the corpus id and the mean-listener id(s) to predict with. A clip whose corpus was
    not trained on borrows 'new' (the definition of naturalness the model reports), else 'somos', else the first one.
    With per-language mean listeners, an unseen language is averaged over all mean listeners of its corpus."""
    fallback = next((c for c in ["new", "somos"] if c in corpus_vocab), sorted(corpus_vocab)[0])
    out = {}
    c = clips.set_index("uid").loc[uids]
    for uid, corpus, lang in zip(c.index, c["corpus"], c["lang"]):
        corpus = corpus if corpus in corpus_vocab else fallback
        name = mean_listener_name(mode, corpus, lang)
        if name in listener_vocab:
            listeners = [listener_vocab[name]]
        else:
            listeners = [i for n, i in listener_vocab.items() if n.startswith(f"MEAN/{corpus}/")]
        assert listeners, (corpus, lang, mode)
        out[int(uid)] = (corpus_vocab[corpus], listeners)
    return out


@torch.no_grad()
def predict(model: MOSModel, loader: DataLoader, ids: dict, device: torch.device, amp: bool) -> dict[int, float]:
    model.eval()
    preds = {}
    for batch in loader:
        uids = batch.pop("uid").tolist()
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            feats, mask = model.encode(batch)
            rows = [i for i, u in enumerate(uids) for _ in ids[u][1]]
            corpus = torch.tensor([ids[uids[i]][0] for i in rows], device=device)
            listener = torch.tensor([l for u in uids for l in ids[u][1]], device=device)
            index = torch.tensor(rows, device=device)
            scores = []
            for chunk in torch.arange(len(rows), device=device).split(64):
                _, utt = model.head(feats[index[chunk]], mask[index[chunk]], corpus[chunk], listener[chunk])
                scores.append(utt.float())
        scores = torch.cat(scores)
        total = torch.zeros(len(uids), device=device).index_add_(0, index, scores)
        count = torch.zeros(len(uids), device=device).index_add_(0, index, torch.ones_like(scores))
        for u, s in zip(uids, (total / count * 2.0 + 3.0).tolist()):
            preds[u] = s
    return preds


def metrics_for(df: pd.DataFrame) -> dict:
    """Utterance- and system-level agreement between `pred` and `mean_score` for one (corpus, language)."""
    out = dict(n=len(df), mse=float(((df["pred"] - df["mean_score"]) ** 2).mean()))
    ok = df["pred"].std() > 0 and df["mean_score"].std() > 0
    out["srcc"] = float(spearmanr(df["pred"], df["mean_score"])[0]) if ok else float("nan")
    out["lcc"] = float(pearsonr(df["pred"], df["mean_score"])[0]) if ok else float("nan")
    sys_df = df.groupby("system")[["pred", "mean_score"]].mean()
    ok = len(sys_df) >= 3 and sys_df["pred"].std() > 0 and sys_df["mean_score"].std() > 0
    out["sys_srcc"] = float(spearmanr(sys_df["pred"], sys_df["mean_score"])[0]) if ok else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid")
    ap.add_argument("--index", type=int)
    ap.add_argument("--config", help="JSON string of overrides")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    overrides = json.loads(open(args.grid).read().splitlines()[args.index]) if args.grid else json.loads(args.config or "{}")
    unknown = set(overrides) - set(DEFAULTS)
    assert not unknown, f"unknown config keys: {unknown}"
    cfg = {**DEFAULTS, **overrides}
    run_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(os.path.join(run_dir, "preds"), exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "done.json")):
        print(f"{cfg['name']}: already done, nothing to do")
        return
    print(json.dumps(cfg), flush=True)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")

    clips, ratings = load_packed(args.data)
    sets = split_sets(clips, cfg["dev_fold"], cfg["train_corpora"])
    if cfg["debug_eval_clips"]:
        sets = {k: (v if k == "train" else np.random.default_rng(0).permutation(v)[: cfg["debug_eval_clips"]]) for k, v in sets.items()}
    rows = build_rows(clips, ratings, sets["train"], cfg["use_listener"], cfg["mean_listener"])
    listener_vocab = {name: i for i, name in enumerate(sorted(rows["listener"].unique()))}
    corpus_vocab = {name: i for i, name in enumerate(sorted(clips.set_index("uid").loc[sets["train"], "corpus"].unique()))}
    json.dump(dict(listeners=listener_vocab, corpora=corpus_vocab), open(os.path.join(run_dir, "vocab.json"), "w"))
    train_langs = sorted(clips.set_index("uid").loc[sets["train"], "group"].unique())
    print(f"train rows={len(rows)} clips={len(sets['train'])} listeners={len(listener_vocab)} corpora={corpus_vocab}")
    print("train groups:", train_langs)
    print("eval sets:", {k: len(v) for k, v in sets.items() if k != "train"}, flush=True)
    test_langs = set(clips.loc[clips["fold"] == "test", "lang"])
    assert not test_langs & set(clips.set_index("uid").loc[sets["train"], "lang"]), "test language in training data"

    audio = Audio(args.data, clips)
    frontend = Frontend(cfg["encoder"])
    train_ds = TrainRows(rows, audio, listener_vocab, corpus_vocab, clips, cfg["max_train_sec"])
    sampler = GroupBatchSampler(rows, cfg["batch_size"], cfg["batch_mode"], cfg["groups_per_batch"], cfg["group_alpha"], cfg["seed"])
    eval_loaders, ids = {}, {}
    for name, uids in sets.items():
        if name == "train" or len(uids) == 0:
            continue
        eval_loaders[name] = DataLoader(EvalClips(uids, audio, cfg["max_eval_sec"]), batch_size=cfg["eval_batch_size"], shuffle=False,
                                        num_workers=2, collate_fn=make_collate(frontend, False))
        ids.update(eval_ids(clips, uids, listener_vocab, corpus_vocab, cfg["mean_listener"]))

    model = MOSModel(cfg, len(listener_vocab), len(corpus_vocab)).to(device)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    groups = [dict(params=head_params, lr=cfg["lr_head"])] + ([dict(params=enc_params, lr=cfg["lr_enc"])] if enc_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps, warmup = cfg["steps"], cfg["warmup"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    step, best = 0, dict(step=-1, dev_srcc=-2.0)
    last_path = os.path.join(run_dir, "last.pt")
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        sampler.rng = np.random.default_rng(cfg["seed"] + step)
        print(f"resumed from step {step}", flush=True)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=cfg["workers"], collate_fn=make_collate(frontend, True),
                              persistent_workers=cfg["workers"] > 0, prefetch_factor=4 if cfg["workers"] > 0 else None)
    clip_info = clips.set_index("uid")[["clip_key", "corpus", "lang", "system", "mean_score"]]

    def evaluate(step: int) -> float:
        t0 = time.time()
        frames, lines = [], []
        for name, loader in eval_loaders.items():
            preds = predict(model, loader, ids, device, cfg["amp"])
            df = clip_info.loc[list(preds)].assign(pred=list(preds.values()), set=name)
            frames.append(df)
            for (corpus, lang), g in df.groupby(["corpus", "lang"]):
                lines.append(dict(step=step, set=name, corpus=corpus, lang=lang, **metrics_for(g)))
        pd.concat(frames)[["clip_key", "set", "pred"]].to_parquet(os.path.join(run_dir, "preds", f"step_{step:06d}.parquet"), index=False)
        with open(os.path.join(run_dir, "metrics.jsonl"), "a") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        m = pd.DataFrame(lines)
        summary = m.groupby("set")["srcc"].mean().round(3).to_dict()
        print(f"[eval step {step}] mean utterance SRCC per set: {summary} ({time.time() - t0:.0f}s)", flush=True)
        return float(m[m["set"] == "dev"]["srcc"].mean())

    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    it = iter(train_loader)
    t0, bad, running = time.time(), 0, {}
    while step < steps:
        batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
            frame, utt, mask = model(batch)
        out = compute_loss(frame, utt, mask, batch["score"], batch["group"], cfg)
        if not torch.isfinite(out["loss"]):
            bad += 1
            assert bad < 50, "loss is not finite for 50 steps in a row"
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        for k, v in out.items():
            running[k] = running.get(k, 0.0) + float(v.detach())
        if step % 100 == 0:
            rate = 100 / (time.time() - t0)
            line = dict(step=step, **{k: round(v / 100, 4) for k, v in running.items()}, lr_head=sched.get_last_lr()[0], it_per_s=round(rate, 2))
            print(json.dumps(line), flush=True)
            with open(os.path.join(run_dir, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
            t0, running = time.time(), {}
        if step % cfg["eval_every"] == 0 or step == steps or step in cfg["early_evals"]:
            dev = evaluate(step)
            if dev > best["dev_srcc"]:
                best = dict(step=step, dev_srcc=dev)
                half = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
                torch.save(dict(model=half, cfg=cfg, listeners=listener_vocab, corpora=corpus_vocab, step=step), os.path.join(run_dir, "best.tmp"))
                os.replace(os.path.join(run_dir, "best.tmp"), os.path.join(run_dir, "best.pt"))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            step=step, best=best), last_path + ".tmp")
            os.replace(last_path + ".tmp", last_path)
            model.train()
            t0 = time.time()
    json.dump(dict(best=best, steps=steps, finished=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(run_dir, "done.json"), "w"))
    if os.path.exists(last_path):
        os.remove(last_path)
    print(f"done: best dev SRCC {best['dev_srcc']:.3f} at step {best['step']}", flush=True)
    os._exit(0)  # the endless train loader has no natural end; leave without waiting for its workers


if __name__ == "__main__":
    sys.exit(main())
