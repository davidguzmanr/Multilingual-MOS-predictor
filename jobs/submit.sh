#!/bin/bash
# Freeze the code and data, write the grid, and submit the worker jobs that train it.
# Each line of MMOS_WORKER_CHAINS (jobs/env_<cluster>.sh) is "<number of jobs>|<sbatch options>": the jobs of a
# chain run one after another (each starts when the previous one has ended), so a chain keeps one GPU busy for
# as long as there are runs left. A job that finds nothing left to do exits within a minute.
# Running it again on a ROOT that already holds a sweep only adds workers (to finish what is left).
# MMOS_SBATCH_EXTRA adds options to every job, e.g. MMOS_SBATCH_EXTRA=--hold to queue them without starting.
# Usage, from the repository root:   bash jobs/submit.sh [jobs/env_<cluster>.sh] [ROOT]
set -uo pipefail
ENV_FILE=${1:-jobs/env_mila.sh}
source "$ENV_FILE"
ROOT=${2:-$MMOS_ROOT}
if [ -e "$ROOT/grid.jsonl" ]; then
    echo "$ROOT already holds a sweep: adding workers to it, code and data stay as frozen"
else
    mkdir -p "$ROOT/logs" "$ROOT/runs" "$ROOT/code" || exit 1
    cp -r mmos jobs scripts "$ROOT/code/" && cp "$ENV_FILE" "$ROOT/code/jobs/cluster.env" || exit 1
    cp -r "$MMOS_DATA" "$ROOT/data" || exit 1   # the sweep trains on this frozen copy of the data
    $MMOS_PYTHON scripts/make_grid.py "$ROOT/grid.jsonl.tmp" && mv "$ROOT/grid.jsonl.tmp" "$ROOT/grid.jsonl" || exit 1
fi

submit() {  # sbatch with retries: a full or busy scheduler answers "temporarily unable to accept job"
    local id
    for attempt in 1 2 3 4 5; do
        id=$(sbatch --parsable "$@" 2> /dev/null) && [[ "$id" =~ ^[0-9]+ ]] && { echo "${id%%;*}"; return 0; }
        sleep 20
    done
    return 1
}

# First the head of every chain, so that each GPU slot has a worker even if the queue fills up; then the followers.
heads=()
for chain in "${MMOS_WORKER_CHAINS[@]}"; do
    options=${chain#*|}
    if id=$(submit $options ${MMOS_SBATCH_EXTRA:-} --output="$ROOT/logs/worker_%j.out" "$ROOT/code/jobs/worker.sh" "$ROOT"); then
        echo "worker $id  ($options)"
    else
        echo "FAILED to submit a worker with: $options"; id=""
    fi
    heads+=("$id")
done
n=0
for chain in "${MMOS_WORKER_CHAINS[@]}"; do
    count=${chain%%|*}
    options=${chain#*|}
    previous=${heads[$n]}
    n=$((n + 1))
    for i in $(seq 2 "$count"); do
        [ -n "$previous" ] || break
        if id=$(submit $options ${MMOS_SBATCH_EXTRA:-} --dependency=afterany:"$previous" --output="$ROOT/logs/worker_%j.out" "$ROOT/code/jobs/worker.sh" "$ROOT"); then
            echo "worker $id  (follows $previous)"; previous=$id
        else
            echo "FAILED to submit a follower of $previous"; break
        fi
    done
done
echo "Results later: $MMOS_PYTHON scripts/aggregate.py $ROOT"
