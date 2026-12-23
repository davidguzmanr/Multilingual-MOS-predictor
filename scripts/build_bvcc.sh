#!/bin/bash
# Build the full BVCC corpus (VoiceMOS Challenge 2022 main track) and pack it for training.
#
# Runs the three official VoiceMOS scripts (01_get.py, 02_gather.py, 03_preprocess.py) unchanged, in a work
# directory on the node's local disk. The only addition: the six Blizzard archives (47 GB) are downloaded and
# unpacked in parallel first, so that 01_get.py finds them already there instead of fetching them one by one.
#
# Downloading the Blizzard samples means accepting their terms of use (no redistribution):
#   https://www.cstr.ed.ac.uk/projects/blizzard/data.html
#
# Usage, from the repository root, in a terminal on a compute node:   bash scripts/build_bvcc.sh
set -euo pipefail
REPO=$(pwd)
MOS=/network/scratch/g/guzmand/datasets/mos
WORK=${WORK:-/tmp/$USER/bvcc}
ENV_BIN=/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin
SV56_DIR=$MOS/voicemos2022/extract/main/STL-2009/src/sv56
BASE=https://data.cstr.ed.ac.uk/blizzard/wavs_and_scores
declare -A SUM=([2008]=5360686aac07ffe22420ffd00c90ea74 [2009]=1ffdf2c0ddb5f2e0c97908a70d0302b2 [2010]=e60d504c4e3a95d7792e6fd056e74aec
                [2011]=8e59a48f88568f86d1962644fdd568c5 [2013]=837e20399409393332322fdd59d114de [2016]=fff9d42a97161835f2545e02e5392e06)
archive() { if [ "$1" = 2013 ]; then echo "blizzard_wavs_and_scores_$1_release_version_2"; else echo "blizzard_wavs_and_scores_$1_release_version_1"; fi; }

echo "Blizzard Challenge terms of use: https://www.cstr.ed.ac.uk/projects/blizzard/data.html"
read -r -p "By downloading the Blizzard Challenge data you agree to abide by its terms of use. The data may NOT be redistributed. Do you agree? y/n > " yn
[ "$yn" = "y" ] || { echo "Nothing downloaded."; exit 1; }

export PATH=$ENV_BIN:$SV56_DIR:$PATH
command -v sox > /dev/null && command -v sv56demo > /dev/null || { echo "sox or sv56demo is not on the PATH"; exit 1; }
mkdir -p "$WORK" && cd "$WORK"
[ -d main ] || tar -xzf "$MOS/voicemos2022/main.tar.gz"
cd main && mkdir -p blizzard
START=$(date +%s)

echo "[1/5] $(date +%H:%M) downloading six archives (47 GB) in parallel to $WORK/main/blizzard"
( while sleep 60; do echo "      $(date +%H:%M) $(du -sh blizzard | cut -f1) downloaded"; done ) &
TICKER=$!
trap 'kill $TICKER 2> /dev/null || true' EXIT
pids=()
for y in "${!SUM[@]}"; do wget -q --continue -P blizzard "$BASE/$(archive "$y").tar.bz2" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
kill $TICKER 2> /dev/null || true

echo "[2/5] $(date +%H:%M) checking checksums"
pids=()
for y in "${!SUM[@]}"; do
    ( got=$(md5sum "blizzard/$(archive "$y").tar.bz2" | cut -d' ' -f1); [ "$got" = "${SUM[$y]}" ] || { echo "checksum mismatch for $y"; exit 1; } ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

echo "[3/5] $(date +%H:%M) unpacking in parallel"
pids=()
for y in "${!SUM[@]}"; do tar -xf "blizzard/$(archive "$y").tar.bz2" --directory blizzard & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done

echo "[4/5] $(date +%H:%M) official scripts: 01_get.py (verifies, fixes permissions, removes the archives), 02_gather.py, 03_preprocess.py"
printf 'y\n' | python 01_get.py > 01_get.log 2>&1
grep -q "UH OH" 01_get.log && { echo "01_get.py reported a corrupted archive, see $WORK/main/01_get.log"; exit 1; }
python 02_gather.py
python 03_preprocess.py | tail -3
missing=$(cat DATA/sets/train_mos_list.txt DATA/sets/val_mos_list.txt DATA/sets/test_mos_list.txt | cut -d, -f1 | while read -r f; do [ -f "DATA/wav/$f" ] || echo "$f"; done | wc -l)
[ "$missing" = 0 ] || { echo "$missing clips of the train/dev/test lists are missing from DATA/wav; not packing"; exit 1; }

echo "[5/5] $(date +%H:%M) packing: $(ls DATA/wav | wc -l) wav files"
tar -cf "$MOS/voicemos2022/bvcc_main_DATA.tar" DATA        # one file on scratch, for later use
cd "$REPO" && python -m mmos.prepare_data bvcc --src "$WORK/main/DATA" | head -8
echo "Done in $(( ($(date +%s) - START) / 60 )) minutes. Work files in $WORK (about 75 GB, node-local) can be deleted: rm -rf $WORK"
