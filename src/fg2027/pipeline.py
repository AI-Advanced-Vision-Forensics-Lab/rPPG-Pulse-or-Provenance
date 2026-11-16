#!/usr/bin/env python3
"""
pipeline.py — run the whole FG 2027 plan unattended.

Order: S0 (iddisj loose_v2 / strict / appearance) -> E1 -> E3 -> E4 -> E5 -> E6 (if triggered) -> E2
       -> summary.md -> final upload.
* up to 4 run_one.py processes at a time (one process per run: RNG isolated)
* resumable: a run is skipped if its raw/.../s<seed>[__<heldout>].csv exists
* failed run: retried once; exit code 3 (deterministic-algorithm error) is retried with
  --fallback first; a run that still fails goes to failures.log and is skipped
* one failed experiment never stops the pipeline
* progress.log: runs done / total and ETA after every run
* after every experiment: aggregate CSVs + gsutil rsync to the bucket (results_fg2027/)
"""

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fglib as L

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import rppg_paths as RP   # release: paths from configs/paths.json
PY        = RP.PYTHON
FG        = L.FG
RAW       = FG / "raw"
JOBLOGS   = FG / "logs" / "jobs"
PROGRESS  = FG / "progress.log"
FAILURES  = FG / "failures.log"
DECISIONS = FG / "decisions.md"
BUCKET    = RP.BUCKET
MAX_PAR   = 4
JOB_TIMEOUT_S = 90 * 60
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")

E1_MODELS = ["clip_only", "clip_only_mlp", "clip_rppg", "clip_dct", "clip_rppg_dct"]
E1_LONG   = ["gfeval", "gfeval_clean", "gfeval_nopretrain", "gfeval_nopretrain_clean",
             "xdata_cdfpp_to_ff", "xdata_ff_to_cdfv2"]
E2_MODELS = ["rppg_dct", "clip_only", "clip_rppg_dct"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(line.rstrip() + "\n")


def progress(msg):
    log(PROGRESS, f"[{now()}] {msg}")
    print(f"[{now()}] {msg}", flush=True)


def decision(msg):
    log(DECISIONS, f"- [{now()}] {msg}")


def done_path(spec):
    tag = f"s{spec['seed']}" + (f"__{spec['heldout']}" if spec.get("heldout") else "")
    return RAW / spec["experiment"] / spec["protocol"] / spec["model"] / f"{tag}.csv"


def spec_tag(spec):
    return "_".join(str(spec[k]) for k in ("experiment", "protocol", "model", "seed")) + \
        (f"_{spec['heldout']}" if spec.get("heldout") else "")


class Totals:
    def __init__(self):
        self.total = 0; self.done = 0; self.durations = []; self.t0 = time.time()


TOT = Totals()


def run_jobs(stage, specs, dry=False):
    """Run specs with up to MAX_PAR processes; returns list of failed specs."""
    todo = [s for s in specs if dry or not done_path(s).exists()]
    skipped = len(specs) - len(todo)
    progress(f"{stage}: {len(specs)} runs, {skipped} already done, {len(todo)} to run")
    queue = [(s, 0, False) for s in todo]          # (spec, attempts, fallback)
    running, failed = [], []
    while queue or running:
        while queue and len(running) < MAX_PAR:
            spec, att, fb = queue.pop(0)
            JOBLOGS.mkdir(parents=True, exist_ok=True)
            lf = open(JOBLOGS / f"{spec_tag(spec)}{'_dry' if dry else ''}.log", "a")
            lf.write(f"\n=== {now()} attempt {att + 1} fallback={fb}\n"); lf.flush()
            cmd = [PY, str(HERE / "run_one.py"), "--spec", json.dumps(spec)] + \
                  (["--dry"] if dry else []) + (["--fallback"] if fb else [])
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=ENV, cwd=str(HERE))
            running.append((p, spec, att, fb, time.time(), lf))
        time.sleep(1)
        still = []
        for p, spec, att, fb, t0, lf in running:
            rc = p.poll()
            if rc is None and time.time() - t0 > JOB_TIMEOUT_S:
                p.kill(); rc = -9
                lf.write(f"TIMEOUT after {JOB_TIMEOUT_S}s\n")
            if rc is None:
                still.append((p, spec, att, fb, t0, lf)); continue
            lf.close()
            dt = time.time() - t0
            if rc == 0:
                TOT.done += 1; TOT.durations.append(dt)
                if fb:
                    decision(f"{spec_tag(spec)}: ran with cudnn-only determinism (fallback) because "
                             f"torch.use_deterministic_algorithms raised an error")
                rem = TOT.total - TOT.done
                avg = np.mean(TOT.durations[-50:])
                eta = rem * avg / MAX_PAR / 60
                progress(f"{stage}: done {spec_tag(spec)} in {dt:.0f}s | overall {TOT.done}/{TOT.total} "
                         f"| ETA {eta:.0f} min ({eta/60:.1f} h)")
            elif rc == 3 and not fb:
                progress(f"{stage}: {spec_tag(spec)} deterministic-algorithm error -> retry with fallback")
                queue.append((spec, att, True))
            elif att == 0:
                progress(f"{stage}: {spec_tag(spec)} failed (rc={rc}) -> retry once")
                queue.append((spec, 1, fb))
            else:
                tail = (JOBLOGS / f"{spec_tag(spec)}{'_dry' if dry else ''}.log").read_text()[-2000:]
                log(FAILURES, f"[{now()}] {stage} {spec_tag(spec)} failed twice (rc={rc}); skipped\n{tail}\n---")
                progress(f"{stage}: {spec_tag(spec)} FAILED twice -> failures.log, skipped")
                TOT.done += 1
                failed.append(spec)
        running = still
    return failed


def aggregate(experiment):
    d = RAW / experiment
    res = sorted(p for p in d.rglob("s*.csv") if not p.name.endswith(".counts.csv"))
    cnt = sorted(d.rglob("s*.counts.csv"))
    if res:
        L.write_csv_atomic(FG / f"{experiment}_results.csv", pd.concat([pd.read_csv(p) for p in res]))
    if cnt:
        L.write_csv_atomic(FG / f"{experiment}_counts.csv", pd.concat([pd.read_csv(p) for p in cnt]))
    progress(f"aggregated {experiment}: {len(res)} run files")


def upload(label):
    if not BUCKET: return                    # release: no bucket configured, no upload
    cmd = ["gsutil", "-m", "-q", "rsync", "-r", "-x", r"^cache/.*", str(FG), BUCKET]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode == 0:
            progress(f"upload after {label}: OK")
        else:
            log(FAILURES, f"[{now()}] upload after {label} failed rc={r.returncode}: {r.stderr[-1500:]}")
            progress(f"upload after {label}: FAILED (see failures.log)")
    except Exception as e:
        log(FAILURES, f"[{now()}] upload after {label} exception: {e}")


def run_script(stage, script, args=(), out=None):
    global FAILURES
    """E3/E5 helper scripts: retry once, never raise."""
    if out is not None and Path(out).exists():
        progress(f"{stage}: output exists, skipped"); return True
    for att in range(2):
        lf = JOBLOGS / f"{stage}.log"
        JOBLOGS.mkdir(parents=True, exist_ok=True)
        with open(lf, "a") as f:
            f.write(f"\n=== {now()} attempt {att + 1}\n"); f.flush()
            r = subprocess.run([PY, str(HERE / script), *args], stdout=f, stderr=subprocess.STDOUT,
                               env=ENV, cwd=str(HERE), timeout=4 * 3600)
        if r.returncode == 0:
            progress(f"{stage}: OK"); return True
        progress(f"{stage}: failed rc={r.returncode} (attempt {att + 1})")
    log(FAILURES, f"[{now()}] {stage} ({script}) failed twice; skipped\n{lf.read_text()[-2000:]}\n---")
    return False


# ── stage definitions ─────────────────────────────────────────────────────────

def specs_S0():
    return [dict(experiment="S0", protocol=p, model=m, seed=s)
            for p in ("iddisj_loose_v2", "iddisj_strict", "iddisj_appearance")
            for m in ("rppg_dct", "clip_rppg_dct") for s in L.SEEDS_5]


def specs_E1():
    out = [dict(experiment="E1", protocol=p, model=m, seed=s)
           for p in ("iddisj_strict", "iddisj_appearance")
           for m in E1_MODELS if m != "clip_rppg_dct" for s in L.SEEDS_5]   # clip_rppg_dct: from S0
    out += [dict(experiment="E1", protocol=p, model=m, seed=s)
            for p in E1_LONG for m in E1_MODELS for s in L.SEEDS_10]
    return out


def specs_E2():
    out = [dict(experiment="E2", protocol="random_split", model=m, seed=s) for m in E2_MODELS for s in L.SEEDS_5]
    out += [dict(experiment="E2", protocol=p, model=m, seed=s, heldout=h)
            for p in ("lomo_loose", "lomo_loose_clean", "lomo_strict")
            for m in E2_MODELS for h in L.ALL_METHODS for s in L.SEEDS_5]
    return out


def e6_trigger():
    """Models whose strict FS or FR AUC drops > 0.03 vs iddisj_loose_v2 (mean over seeds)."""
    p = FG / "S0_results.csv"
    if not p.exists():
        return [], "S0_results.csv missing"
    df = pd.read_csv(p)
    per = df.groupby(["protocol", "model", "seed", "category"]).auc.mean().groupby(
        ["protocol", "model", "category"]).mean()
    trig, notes = [], []
    for m in ("rppg_dct", "clip_rppg_dct"):
        for c in ("FS", "FR"):
            try:
                drop = per[("iddisj_loose_v2", m, c)] - per[("iddisj_strict", m, c)]
            except KeyError:
                notes.append(f"{m} {c}: missing"); continue
            notes.append(f"{m} {c}: loose_v2 {per[('iddisj_loose_v2', m, c)]:.4f} -> strict "
                         f"{per[('iddisj_strict', m, c)]:.4f} (drop {drop:+.4f})")
            if drop > 0.03 and m not in trig:
                trig.append(m)
    return trig, "; ".join(notes)


def e4_aggregate():
    rows, wrows = [], []
    for proto, exp in (("iddisj_strict", "S0"), ("gfeval", "E1")):
        for j in sorted((RAW / exp / proto / "clip_rppg_dct").glob("s*.json")):
            pj = json.loads(j.read_text())
            e4 = (pj.get("extra") or {}).get("e4_branch_analysis")
            if not e4: continue
            wrows.append(dict(protocol=proto, seed=pj["seed"], **{f"w_{k}": v for k, v in e4["weights"].items()},
                              source=str(j.relative_to(FG))))
            for m, r in e4["per_method"].items():
                rows.append(dict(protocol=proto, seed=pj["seed"], method=m, category=L.CAT_OF.get(m, "FF"), **r))
    if rows:
        L.write_csv_atomic(FG / "e4_drop_one.csv", pd.DataFrame(rows))
        L.write_csv_atomic(FG / "e4_weights.csv", pd.DataFrame(wrows))
        progress(f"E4: aggregated {len(wrows)} runs")
        return True
    log(FAILURES, f"[{now()}] E4: no branch-analysis data found in clip_rppg_dct runs")
    return False


def stage(name, fn):
    """Run one experiment; any exception is logged and the pipeline continues."""
    try:
        fn()
    except Exception:
        log(FAILURES, f"[{now()}] stage {name} crashed:\n{traceback.format_exc()}\n---")
        progress(f"{name}: CRASHED (see failures.log); continuing")


def main():
    dry = "--dry" in sys.argv
    if dry:
        return dry_run()
    FG.mkdir(parents=True, exist_ok=True)
    progress("=" * 20 + " pipeline start " + "=" * 20)
    all_specs = specs_S0() + specs_E1() + specs_E2()
    TOT.total = sum(1 for s in all_specs if not done_path(s).exists())
    progress(f"runs remaining at start (excluding optional E6): {TOT.total}")

    def s0():
        run_jobs("S0", specs_S0()); aggregate("S0"); upload("S0")
    stage("S0", s0)

    def e1():
        run_jobs("E1", specs_E1()); aggregate("E1")
        subprocess.run([PY, str(HERE / "summarize.py"), "--e1-only"], env=ENV, cwd=str(HERE))
        upload("E1")
    stage("E1", e1)

    stage("E3", lambda: (run_script("E3", "e3_identity.py", out=FG / "identity_sensitivity.csv"), upload("E3")))
    stage("E4", lambda: (e4_aggregate(), upload("E4")))
    stage("E5", lambda: (run_script("E5", "e5_fps.py", out=FG / "e5_fps_summary.csv"), upload("E5")))

    def e6():
        trig, notes = e6_trigger()
        decision(f"E6 trigger check: {notes} -> {'run balval for ' + ', '.join(trig) if trig else 'not triggered'}")
        if trig:
            specs = [dict(experiment="E6", protocol="iddisj_strict_balval", model=m, seed=s)
                     for m in trig for s in L.SEEDS_5]
            TOT.total += sum(1 for s in specs if not done_path(s).exists())
            run_jobs("E6", specs); aggregate("E6"); upload("E6")
    stage("E6", e6)

    def e2():
        run_jobs("E2", specs_E2()); aggregate("E2"); upload("E2")
    stage("E2", e2)

    stage("summary", lambda: subprocess.run([PY, str(HERE / "summarize.py")], env=ENV, cwd=str(HERE), check=True))
    upload("final")
    progress("=" * 20 + " pipeline finished " + "=" * 20)


def dry_run():
    """1 seed, 1 epoch, one run of every protocol type (and every model where the code path differs)."""
    specs = [
        dict(experiment="S0", protocol="iddisj_loose_v2", model="rppg_dct", seed=42),
        dict(experiment="S0", protocol="iddisj_strict", model="clip_rppg_dct", seed=42),
        dict(experiment="S0", protocol="iddisj_appearance", model="clip_only", seed=42),
        dict(experiment="E1", protocol="iddisj_strict", model="clip_only_mlp", seed=42),
        dict(experiment="E1", protocol="iddisj_strict", model="clip_rppg", seed=42),
        dict(experiment="E1", protocol="iddisj_strict", model="clip_dct", seed=42),
        dict(experiment="E1", protocol="gfeval", model="clip_rppg_dct", seed=42),
        dict(experiment="E1", protocol="gfeval_clean", model="clip_only_mlp", seed=42),
        dict(experiment="E1", protocol="gfeval_nopretrain", model="clip_rppg", seed=42),
        dict(experiment="E1", protocol="gfeval_nopretrain_clean", model="clip_dct", seed=42),
        dict(experiment="E1", protocol="xdata_cdfpp_to_ff", model="clip_only", seed=42),
        dict(experiment="E1", protocol="xdata_ff_to_cdfv2", model="clip_rppg_dct", seed=42),
        dict(experiment="E6", protocol="iddisj_strict_balval", model="rppg_dct", seed=42),
        dict(experiment="E2", protocol="random_split", model="clip_only", seed=42),
        dict(experiment="E2", protocol="lomo_loose", model="rppg_dct", seed=42, heldout="FLOAT"),
        dict(experiment="E2", protocol="lomo_loose_clean", model="clip_rppg_dct", seed=42, heldout="BlendFace"),
        dict(experiment="E2", protocol="lomo_strict", model="clip_only", seed=42, heldout="DaGAN"),
    ]
    global PROGRESS, FAILURES, DECISIONS
    PROGRESS, FAILURES, DECISIONS = (FG / "dryrun" / "progress_dry.log", FG / "dryrun" / "failures_dry.log",
                                     FG / "dryrun" / "decisions_dry.md")
    TOT.total = len(specs)
    failed = run_jobs("DRYRUN", specs, dry=True)
    ok3 = run_script("DRY_E3", "e3_identity.py", ["--dry"])
    ok5 = run_script("DRY_E5", "e5_fps.py", ["--dry"])
    print(f"DRY RUN: {len(specs) - len(failed)}/{len(specs)} runs OK; E3 {ok3}; E5 {ok5}")
    for s in failed:
        print("FAILED:", s)


if __name__ == "__main__":
    main()
