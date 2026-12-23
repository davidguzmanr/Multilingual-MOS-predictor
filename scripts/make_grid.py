"""Write the experiment grid (one JSON object of config overrides per line), in priority order.

Every configuration is trained once per dev fold (5 folds of unseen languages), except English-only training,
which never sees an in-house language and is trained once. Array task i runs line i.

python scripts/make_grid.py grid.jsonl
"""
import json
import sys

FOLDS = ["A", "B", "C", "D", "E"]
CONFIGS = [
    # Tier 1: the default (XLS-R 300M) and the other encoders
    ("enc-xlsr300m", {}),
    ("enc-mms300m", dict(encoder="facebook/mms-300m")),
    ("enc-wavlm-large", dict(encoder="microsoft/wavlm-large")),
    ("enc-w2v2-base", dict(encoder="facebook/wav2vec2-base")),
    ("enc-mhubert147", dict(encoder="utter-project/mHuBERT-147")),
    ("enc-w2vbert2", dict(encoder="facebook/w2v-bert-2.0")),
    # Tier 2: seeds of the default, to know how large a difference has to be before it means anything
    ("seed1", dict(seed=1)),
    ("seed2", dict(seed=2)),
    # Tier 3: listener and corpus IDs
    ("ids-nolistener", dict(use_listener=False)),
    ("ids-nocorpus", dict(use_corpus=False, mean_listener="global")),
    ("ids-none", dict(use_listener=False, use_corpus=False, mean_listener="global")),
    ("ids-meanlang", dict(mean_listener="corpus_lang")),
    # Tier 4: loss
    ("loss-regonly", dict(w_rank=0.0)),
    ("loss-rankonly", dict(w_reg=0.0)),
    ("loss-allpairs", dict(batch_mode="mixed", rank_pairs="all")),
    ("loss-utmost", dict(loss="utmost", output="bounded")),
    # Tier 5: training data
    ("data-noenglish", dict(train_corpora=["new", "pilot"])),
    ("data-nopilot", dict(train_corpora=["new", "somos", "bvcc"])),
    ("data-englishonly", dict(train_corpora=["somos", "bvcc"], dev_fold="all")),
    # Tier 6: head and fine-tuning
    ("head-frozen", dict(freeze_encoder=True, lr_head=1e-3)),
    ("head-lastlayer", dict(layers="last")),
    ("head-meanpool", dict(head="meanpool")),
    ("lr-enc3e-5", dict(lr_enc=3e-5)),
    # Tier 7: English-only training with each of the other encoders (is poor transfer due to the encoder or the data?)
    ("data-englishonly-mms300m", dict(train_corpora=["somos", "bvcc"], dev_fold="all", encoder="facebook/mms-300m")),
    ("data-englishonly-wavlm-large", dict(train_corpora=["somos", "bvcc"], dev_fold="all", encoder="microsoft/wavlm-large")),
    ("data-englishonly-w2v2-base", dict(train_corpora=["somos", "bvcc"], dev_fold="all", encoder="facebook/wav2vec2-base")),
    ("data-englishonly-mhubert147", dict(train_corpora=["somos", "bvcc"], dev_fold="all", encoder="utter-project/mHuBERT-147")),
    ("data-englishonly-w2vbert2", dict(train_corpora=["somos", "bvcc"], dev_fold="all", encoder="facebook/w2v-bert-2.0")),
]

lines = []
for tag, overrides in CONFIGS:
    for fold in ([overrides["dev_fold"]] if "dev_fold" in overrides else FOLDS):
        lines.append(json.dumps({"name": f"{tag}__f{fold}", "dev_fold": fold, **{k: v for k, v in overrides.items() if k != "dev_fold"}}))
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} runs from {len(CONFIGS)} configurations -> {sys.argv[1]}")
