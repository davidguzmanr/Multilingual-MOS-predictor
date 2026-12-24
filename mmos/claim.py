"""Hand out the runs of a grid to worker jobs, one at a time and in grid order.

A worker claims the first run that is not finished, not being trained by a live job, and has not failed three
times. The claim is the directory runs/<name>/lock (creating a directory is atomic, so two workers cannot both get
it); lock/owner holds the worker's Slurm job id. A lock whose job no longer exists is taken over, and training
resumes from that run's last.pt.

python -m mmos.claim ROOT WORKER_ID                    -> prints the index of the claimed run, or nothing
python -m mmos.claim ROOT WORKER_ID --release IDX RC   -> releases it; a non-zero RC is recorded as a failure
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

MAX_FAILURES = 3


def job_active(owner: str) -> bool:
    """Is the Slurm job that owns a lock still pending or running? When in doubt (non-numeric id, squeue error or
    timeout) answer yes: taking over a run that is still training would corrupt it."""
    if not owner.isdigit():
        return True
    try:
        r = subprocess.run(["squeue", "-h", "-j", owner, "-o", "%T"], capture_output=True, text=True, timeout=180)
    except Exception:
        return True
    if r.returncode == 0:
        return bool(r.stdout.strip())
    return "Invalid job id" not in r.stderr


def names(root: str) -> list[str]:
    return [json.loads(line)["name"] for line in open(os.path.join(root, "grid.jsonl")).read().splitlines() if line.strip()]


def failures(run_dir: str) -> int:
    path = os.path.join(run_dir, "failures")
    return len(open(path).read().splitlines()) if os.path.exists(path) else 0


def claim(root: str, me: str) -> int | None:
    for index, name in enumerate(names(root)):
        run_dir = os.path.join(root, "runs", name)
        if os.path.exists(os.path.join(run_dir, "done.json")) or failures(run_dir) >= MAX_FAILURES:
            continue
        os.makedirs(run_dir, exist_ok=True)
        lock = os.path.join(run_dir, "lock")
        try:
            os.mkdir(lock)
        except FileExistsError:
            try:
                owner = open(os.path.join(lock, "owner")).read().split()[0]
            except (FileNotFoundError, IndexError):
                continue  # another worker is creating this lock right now
            if owner != me:  # owner == me: this job was requeued and comes back to its own run
                if job_active(owner):
                    continue
                stale = f"{lock}.stale.{me}"
                try:
                    os.rename(lock, stale)  # atomic: only one worker wins the take-over
                    shutil.rmtree(stale, ignore_errors=True)
                    os.mkdir(lock)
                except OSError:
                    continue
        with open(os.path.join(lock, "owner"), "w") as f:
            f.write(f"{me} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        return index
    return None


def release(root: str, me: str, index: int, rc: int) -> None:
    run_dir = os.path.join(root, "runs", names(root)[index])
    if rc != 0:
        with open(os.path.join(run_dir, "failures"), "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} job {me} exit code {rc}\n")
    lock = os.path.join(run_dir, "lock")
    try:
        if open(os.path.join(lock, "owner")).read().split()[0] == me:
            shutil.rmtree(lock, ignore_errors=True)
    except (FileNotFoundError, IndexError):
        pass


if __name__ == "__main__":
    root, me = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3 and sys.argv[3] == "--release":
        release(root, me, int(sys.argv[4]), int(sys.argv[5]))
    else:
        index = claim(root, me)
        if index is not None:
            print(index)
