#!/usr/bin/env python3
"""
c_pipeline.py — run C2a, C1, C2b, C2c, C3, C4, C5 unattended, then resume E2 (pipeline.py).

Rules: up to 4 processes; each command retried once, then logged to failures.log and skipped;
resumable (finished outputs are skipped); progress.log; upload after each experiment.
Child processes get LD_LIBRARY_PATH=src/fg2027/glstub (MediaPipe needs GLES/EGL, see decisions.md).
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P          # reuse progress / failures / decisions / upload helpers
import c_lib as C
import fglib as L

PY = P.PY
ENV = dict(P.ENV, LD_LIBRARY_PATH=str(HERE / "glstub"))
SIGNALS_C1 = ["rppg", "green", "chrom"]
VARIANTS_C2 = ["native", "fps30", "reenc_native_fps"]
VARIANTS_C3 = ["native", "fps30"]
DRY = "--dry" in sys.argv


def run_cmds(stage, cmds, done=lambda c: False, par=4, timeout=6 * 3600):
    """cmds: list of (tag, argv). Retry once; failures logged; never raises."""
    todo = [c for c in cmds if not done(c)]
    P.progress(f"{stage}: {len(cmds)} commands, {len(cmds) - len(todo)} already done, {len(todo)} to run")
    queue = [(c, 0) for c in todo]
    running, failed = [], []
    P.JOBLOGS.mkdir(parents=True, exist_ok=True)
    while queue or running:
        while queue and len(running) < par:
            (tag, argv), att = queue.pop(0)
            lf = open(P.JOBLOGS / f"C_{tag}{'_dry' if DRY else ''}.log", "a")
            lf.write(f"\n=== {P.now()} attempt {att + 1}\n"); lf.flush()
            p = subprocess.Popen([PY] + argv, stdout=lf, stderr=subprocess.STDOUT, env=ENV, cwd=str(HERE))
            running.append((p, tag, argv, att, time.time(), lf))
        time.sleep(2)
        still = []
        for p, tag, argv, att, t0, lf in running:
            rc = p.poll()
            if rc is None and time.time() - t0 > timeout:
                p.kill(); rc = -9; lf.write("TIMEOUT\n")
            if rc is None:
                still.append((p, tag, argv, att, t0, lf)); continue
            lf.close()
            if rc == 0:
                P.progress(f"{stage}: done {tag} in {time.time() - t0:.0f}s")
            elif att == 0:
                P.progress(f"{stage}: {tag} failed rc={rc} -> retry once"); queue.append(((tag, argv), 1))
            else:
                tail = (P.JOBLOGS / f"C_{tag}{'_dry' if DRY else ''}.log").read_text()[-2000:]
                P.log(P.FAILURES, f"[{P.now()}] {stage} {tag} failed twice (rc={rc}); skipped\n{tail}\n---")
                P.progress(f"{stage}: {tag} FAILED twice -> failures.log"); failed.append(tag)
        running = still
    return failed


def dry(a):
    return a + (["--dry"] if DRY else [])


def extract_cmds(set_name):
    return [(f"extract_{set_name}_{i}", dry([str(HERE / "c_extract.py"), "--set", set_name, "--shard", str(i), "--nshards", "4"]))
            for i in range(4)]


def train_specs(exp, sets, signals):
    return [dict(experiment=exp, set=s, signal=g, seed=sd) for s in sets for g in signals
            for sd in (L.SEEDS_5[:1] if DRY else L.SEEDS_5)]


def train_cmd(spec):
    tag = f"train_{spec['experiment']}_{spec['set']}_{spec['signal']}_{spec['seed']}"
    return (tag, dry([str(HERE / "c_train.py"), "--spec", json.dumps(spec)]))


def train_done(spec):
    proto = "tf_iddisj_" + ("native_full" if spec["set"] == "full_native" else spec["set"])
    model = "clip_only" if spec["signal"] == "clip" else f"resnet1d_{spec['signal']}"
    return (C.CX / ("raw_dry" if DRY else "raw") / spec["experiment"] / proto / model / f"s{spec['seed']}.csv").exists()


def run_training(stage, specs):
    cmds = [train_cmd(s) for s in specs]
    done_map = {train_cmd(s)[0]: s for s in specs}
    return run_cmds(stage, cmds, done=lambda c: (not DRY) and train_done(done_map[c[0]]))


def report(which):
    subprocess.run([PY, str(HERE / "c_report.py")] + (["--c2-only"] if which == "c2" else []) + (["--dry"] if DRY else []),
                   env=ENV, cwd=str(HERE))


def stage(name, fn):
    try:
        fn()
    except Exception:
        P.log(P.FAILURES, f"[{P.now()}] C stage {name} crashed:\n{traceback.format_exc()}\n---")
        P.progress(f"{name}: CRASHED (see failures.log); continuing")


def main():
    if DRY:
        P.PROGRESS = C.CX / "dry" / "progress_dry.log"; P.FAILURES = C.CX / "dry" / "failures_dry.log"; P.DECISIONS = C.CX / "dry" / "decisions_dry.md"
    C.CX.mkdir(parents=True, exist_ok=True)
    P.progress("=" * 15 + f" C pipeline start{' (DRY RUN)' if DRY else ''} " + "=" * 15)
    meta_done = lambda c: (not DRY) and (C.CX / f"c2a_metadata_{c[0].split('meta_')[1]}.csv").exists()

    stage("C2a-original", lambda: run_cmds("C2a", [("meta_original", dry([str(HERE / "c_meta.py"), "--set", "original"]))],
                                          done=meta_done, par=1))

    def c1():
        run_cmds("C1 extract", extract_cmds("full_native"))
        run_training("C1 train", train_specs("C1", ["full_native"], SIGNALS_C1))
        if not DRY: P.upload("C1")
    stage("C1", c1)

    def c2b():
        if not (C.CX / "c2b_sample.csv").exists():
            subprocess.run([PY, str(HERE / "c_sample.py"), "--select"], env=ENV, cwd=str(HERE), check=True)
        free = shutil.disk_usage(str(C.DATA)).free / 1e9
        P.decision(f"C2b disk check: {free:.1f} GB free before transcoding (expected need ~5-8 GB for 2 variants)")
        if free < 20:
            raise RuntimeError(f"only {free:.1f} GB free; transcoding skipped")
        for v in ("fps30", "reenc_native_fps"):
            run_cmds(f"C2b transcode {v}", [(f"transcode_{v}_{i}", dry([str(HERE / "c_sample.py"), "--transcode", v,
                                                                        "--shard", str(i), "--nshards", "4"])) for i in range(4)])
        run_cmds("C2a variants", [(f"meta_sample:{v}", dry([str(HERE / "c_meta.py"), "--set", f"sample:{v}"]))
                                  for v in VARIANTS_C2], done=lambda c: (not DRY) and (C.CX / f"c2a_metadata_{c[0].split('meta_')[1].replace(':', '_')}.csv").exists(), par=3)
    stage("C2b", c2b)

    def c2c():
        for v in VARIANTS_C2:
            run_cmds(f"C2c extract {v}", extract_cmds(v))
        run_training("C2 train", train_specs("C2", VARIANTS_C2, SIGNALS_C1))
        report("c2")
        if not DRY: P.upload("C2")
    stage("C2c", c2c)

    def c3():
        run_training("C3a train", train_specs("C3a", VARIANTS_C3, ["bg_green", "bg_chrom"]))
        run_training("C3b train", train_specs("C3b", VARIANTS_C3, ["rppg_shuf", "green_shuf", "chrom_shuf"]))
        run_cmds("C3c/d scalars", [(f"scalars_{v}", dry([str(HERE / "c_stats.py"), "--scalars", v])) for v in VARIANTS_C3],
                 done=lambda c: (not DRY) and (C.CX / f"c3_scalars_{c[0].split('_', 1)[1]}.csv").exists(), par=2)
        if not DRY: P.upload("C3")
    stage("C3", c3)

    def c4():
        run_cmds("C4 CLIP", [(f"clip_{v}", dry([str(HERE / "c_clip.py"), "--variant", v])) for v in VARIANTS_C3], par=2)
        run_training("C4 train", train_specs("C4", VARIANTS_C3, ["clip"]))
        if not DRY: P.upload("C4")
    stage("C4", c4)

    def c5():
        run_cmds("C5 bootstrap", [("bootstrap", dry([str(HERE / "c_stats.py"), "--bootstrap"]))],
                 done=lambda c: (not DRY) and (C.CX / "c5_bootstrap.csv").exists(), par=1)
        report("all")
        if not DRY: P.upload("C5")
    stage("C5", c5)
    P.progress("=" * 15 + " C pipeline finished " + "=" * 15)

    if not DRY:
        P.progress("resuming E2 via pipeline.py (finished runs are skipped)")
        subprocess.run([PY, str(HERE / "pipeline.py")], env=P.ENV, cwd=str(HERE))


if __name__ == "__main__":
    main()
