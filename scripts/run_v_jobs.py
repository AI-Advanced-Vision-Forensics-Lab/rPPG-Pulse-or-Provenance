#!/usr/bin/env python3
"""
run_v_jobs.py - the V table cells: runs configs/v_jobs.txt (one JSON argv per line, all `v_runs.py train --spec ...`) with at
most 4 parallel processes, each job retried once, then `v_runs.py boot` and `v_runs.py p3bg`. Logs in <results_root>/V/logs.
Same procedure as the original runner; only the locations come from configs/paths.json.

Usage: python scripts/run_v_jobs.py [--jobs configs/v_jobs.txt] [--par 4]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "src" / "fg2027"
sys.path.insert(0, str(REPO / "src"))
import rppg_paths as RP  # noqa: E402

V = RP.RESULTS / "V"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")


def log(m):
    with open(V / "logs" / "run_v.log", "a") as f: f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC] {m}\n")


def run(i_args):
    i, args = i_args
    for t in (1, 2):
        with open(V / "logs" / f"job_{i:03d}.log", "w") as f:
            r = subprocess.run([RP.PYTHON] + args, cwd=HERE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode == 0:
            log(f"ok {i} {' '.join(args[:2])} {args[-1][:100]}"); return True
        log(f"FAIL {i} try {t} rc={r.returncode} {args[-1][:100]}")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default=str(REPO / "configs" / "v_jobs.txt")); ap.add_argument("--par", type=int, default=4)
    a = ap.parse_args()
    (V / "logs").mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    log(f"start: {len(jobs)} jobs")
    with ThreadPoolExecutor(a.par) as ex: res = list(ex.map(run, enumerate(jobs)))
    log(f"jobs done: {sum(res)}/{len(jobs)} ok")
    for name, args in (("boot", ["v_runs.py", "boot"]), ("p3bg", ["v_runs.py", "p3bg"])):
        with open(V / "logs" / f"{name}.log", "w") as f:
            r = subprocess.run([RP.PYTHON] + args, cwd=HERE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        log(f"{name} rc={r.returncode}")
    log("finished")


if __name__ == "__main__":
    main()
