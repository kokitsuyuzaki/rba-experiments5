#!/usr/bin/env python
"""One queue for every GPU job, because last round they fought over the card.

Round 5 §10.  There is one L40S.  In round 4 the MXfold2 ablation and the
ArchiveII retraining were launched independently, both asked for device
memory, and eleven runs died with an out-of-memory that PyTorch reported as
an NVML assert.  Nothing arbitrated between them because nothing was in
charge.  This is what is in charge.

What it does
------------
* runs at most ``--concurrency`` jobs at once (default 2: the one-hot model
  is small, and two fit comfortably on 48 GB)
* skips a job whose completion marker is already on disk, so re-running the
  queue is free and interrupting it costs at most the jobs in flight
* retries a failed job ``--retries`` times, with a pause, because the
  failure mode we actually saw was transient contention
* writes one log per job and one line per state change to the queue log, so
  "what is running" is a question with an answer

The jobs file is TSV with a header: ``job_id`` and ``command``, plus any
other columns you like (they are carried into the state file and ignored
here).  A job is done when ``<markers>/<job_id>.done`` exists; the command
is responsible for its own idempotence beyond that.

Usage::

    python scripts/gpu_queue.py --jobs queue/p3_archiveii.tsv --concurrency 2
    python scripts/gpu_queue.py --jobs queue/p3_archiveii.tsv --status
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "queue"
LOGS = ROOT / "logs" / "gpu_queue"

_print_lock = threading.Lock()
_gpu_lock = threading.Lock()

#: The probe runs in the torch environment, because this script's own
#: environment has no torch.  ``nvidia-smi`` is not used: this host's kernel
#: module and ``libnvidia-ml`` are a version apart, so NVML reports nothing
#: while compute works fine, and torch's ``mem_get_info`` goes through the
#: driver API instead.
TORCH_PYTHON = os.environ.get("RBA5_TORCH_PYTHON",
                              "/data/conda/envs/rba5-ufold/bin/python")
PROBE = ("import torch;f,t=torch.cuda.mem_get_info();print(f)")


def free_gpu_bytes() -> int | None:
    """Free device memory, or None if it cannot be determined."""
    try:
        r = subprocess.run([TORCH_PYTHON, "-c", PROBE], capture_output=True,
                           text=True, timeout=120)
        return int(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except Exception:
        return None


def wait_for_gpu(need_gib: float, jid: str, poll: int = 180,
                 max_wait: int = 7200) -> bool:
    """Block until the card has room, or give up after ``max_wait``.

    Another project has had processes on this card for over a day and they
    are not ours to stop, so "enough memory" is a moving target set by
    someone else.  Waiting is the correct response to that; failing into a
    busy card is what produced the round 4 and round 5 crashes, where the
    real cause -- no memory -- surfaced as an assert inside the allocator's
    own error reporting and looked like a driver fault.
    """
    if need_gib <= 0:
        return True
    waited = 0
    while waited <= max_wait:
        free = free_gpu_bytes()
        if free is None:
            say(f"gpu      {jid}: cannot read free memory, starting anyway")
            return True
        if free / 2 ** 30 >= need_gib:
            return True
        say(f"gpu      {jid}: {free / 2**30:.1f} GiB free, needs {need_gib:.1f}; "
            f"waiting {poll}s (waited {waited // 60} min)")
        time.sleep(poll)
        waited += poll
    say(f"gpu      {jid}: still short after {max_wait // 60} min, giving up")
    return False


def say(msg: str) -> None:
    with _print_lock:
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def load_jobs(path: Path) -> list[dict]:
    with path.open() as fh:
        return [r for r in csv.DictReader(fh, delimiter="\t") if r.get("job_id")]


def run_job(job: dict, markers: Path, retries: int, pause: int,
            need_gib: float = 0.0) -> str:
    jid = job["job_id"]
    done = markers / f"{jid}.done"
    if done.exists():
        say(f"skip     {jid} (already done)")
        return "skipped"

    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{jid}.log"
    for attempt in range(1, retries + 2):
        # One job at a time asks about memory, so two starting together do
        # not both see the same free bytes and both decide to take them.
        with _gpu_lock:
            if not wait_for_gpu(need_gib, jid):
                return "failed"
        say(f"start    {jid} (attempt {attempt})")
        t0 = time.time()
        with log.open("a") as fh:
            fh.write(f"\n=== attempt {attempt} at {time.strftime('%FT%T')}\n")
            fh.flush()
            rc = subprocess.call(job["command"], shell=True, cwd=ROOT,
                                 stdout=fh, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        if rc == 0:
            done.write_text(f"{time.strftime('%FT%T')} {mins:.1f} min\n")
            say(f"done     {jid} in {mins:.1f} min")
            return "done"
        say(f"failed   {jid} rc={rc} after {mins:.1f} min "
            f"({'retrying' if attempt <= retries else 'giving up'})")
        if attempt <= retries:
            time.sleep(pause)
    return "failed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="TSV with job_id and command")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--pause", type=int, default=300,
                    help="seconds to wait before retrying a failed job")
    ap.add_argument("--markers", default=None)
    ap.add_argument("--status", action="store_true", help="report and exit")
    ap.add_argument("--need-gib", type=float, default=0.0,
                    help="wait until this much device memory is free before "
                         "starting each job.  The one-hot ArchiveII model "
                         "peaks near 20 GiB on the longest sequences.")
    args = ap.parse_args()

    jobs_path = Path(args.jobs)
    if not jobs_path.is_absolute():
        jobs_path = ROOT / jobs_path
    jobs = load_jobs(jobs_path)
    markers = Path(args.markers) if args.markers else QUEUE / (jobs_path.stem + "_markers")
    markers.mkdir(parents=True, exist_ok=True)

    if args.status:
        done = [j for j in jobs if (markers / f"{j['job_id']}.done").exists()]
        print(f"{jobs_path.name}: {len(done)}/{len(jobs)} done")
        for j in jobs:
            if (markers / f"{j['job_id']}.done").exists():
                continue
            print(f"  pending {j['job_id']}")
        return 0

    say(f"queue {jobs_path.name}: {len(jobs)} jobs, concurrency {args.concurrency}")
    results: dict[str, str] = {}
    sem = threading.Semaphore(args.concurrency)
    threads = []

    def worker(job):
        with sem:
            results[job["job_id"]] = run_job(job, markers, args.retries,
                                             args.pause, args.need_gib)

    for job in jobs:
        t = threading.Thread(target=worker, args=(job,), daemon=False)
        t.start()
        threads.append(t)
        # Stagger starts so two jobs do not allocate device memory in the
        # same instant, which is how the round 4 collision actually looked.
        time.sleep(2)
    for t in threads:
        t.join()

    counts: dict[str, int] = {}
    for v in results.values():
        counts[v] = counts.get(v, 0) + 1
    say(f"queue {jobs_path.name} finished: {counts}")
    (QUEUE / f"{jobs_path.stem}_state.json").write_text(
        json.dumps({"finished": time.strftime("%FT%T"), "results": results}, indent=2))
    return 0 if counts.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
