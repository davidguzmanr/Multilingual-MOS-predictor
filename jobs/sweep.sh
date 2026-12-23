#!/bin/bash
#SBATCH --job-name=mmos-sweep
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00

# Runs after a training array has ended: resubmits the runs that did not finish (time limit, node failure, crash),
# then queues itself behind that new array. Stops when everything is done or after 3 rounds.
# Usage: sbatch --dependency=afterany:<array job id> --output=$ROOT/logs/sweep_%j.out jobs/sweep.sh $ROOT [round]
ROOT=$1
ROUND=${2:-1}
MISSING=$(/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python - "$ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
names = [json.loads(line)["name"] for line in open(os.path.join(root, "grid.jsonl")).read().splitlines()]
print(",".join(str(i) for i, n in enumerate(names) if not os.path.exists(os.path.join(root, "runs", n, "done.json"))))
PY
)
echo "round $ROUND at $(date): unfinished runs: ${MISSING:-none}"
if [ -z "$MISSING" ] || [ "$ROUND" -gt 3 ]; then exit 0; fi
JID=$(sbatch --parsable --partition=main,unkillable,long --array="${MISSING}%10" --output="$ROOT/logs/%A_%a.out" "$ROOT/code/jobs/train_array.sh" "$ROOT")
echo "resubmitted as array job $JID"
sbatch --partition=unkillable-cpu,main-cpu,long-cpu --dependency=afterany:"$JID" --output="$ROOT/logs/sweep_%j.out" "$ROOT/code/jobs/sweep.sh" "$ROOT" $((ROUND + 1))
