"""
u_stages.py — stage U for u_pipeline.py (re-imported before every stage). Same rules as S/T: matched sampling everywhere, dry run
first, a command failing twice fails its stage (skipped and logged, the queue continues), uploads only through upload_guard.
  U1  R8 band-removal control (u1.py)
  U2  T5 rerun with the batch-of-one fix (t_root.py skips a training batch of size 1): the 5 missing E2 runs, E2 / N3 aggregation,
      L2, N2, O1 (+ bootstraps), N1 bootstrap from saved predictions, O2, O3 — t_stages.stage_T5 unchanged (finished runs skipped)
  U3  R11 cross-file consistency (report fix in r11.py; no runs)
  U4  FF++ matched store (t1_extract FF++ path fix) → FF++ matched cache → T4 (dry run, then real) → N1 bootstrap incl. E1 / S0
  U5  T6 retry, 2 h time box from U5 start: u5_ckpt.py (README Google Drive / Yandex, Hugging Face search) → t_stages.stage_T6
"""

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import night_stages as S
import pipeline as P
import fglib as L

HERE = Path(__file__).resolve().parent
FG = L.FG; UD = FG / "U"; TD = FG / "T"


def _run(name, cmds, dry, **kw):
    failed = S.run(name, cmds, dry, **kw)
    if failed: raise RuntimeError(f"{name}{' [dry]' if dry else ''}: {len(failed)} command(s) failed twice: {failed[:5]}")


def stage_U1(dry):
    UD.mkdir(parents=True, exist_ok=True)
    _run("U1 band-removal control", [S._cmd("u1", "u1.py", [], dry)], dry, par=1)


def stage_U2(dry):
    import importlib, t_stages
    TS = importlib.reload(t_stages)
    if not dry: P.decision("U2: T5 rerun with the batch-of-one fix (t_root.py replaces fglib._epoch by a version that skips a training batch of size 1; "
                           "identical for every run without such a batch, so the 1,000 finished E2 runs stay valid); finished runs are skipped.")
    TS.stage_T5(dry)


def stage_U3(dry):
    if dry: return
    _run("U3 R11 consistency (report fix)", [S._cmd("u3_r11", "r11.py", [], dry, dryflag=False)], dry, par=1)
    import pandas as pd
    c = pd.read_csv(FG / "R" / "r11_consistency.csv"); un = c[c.explained.astype(str).str.startswith("NO")]
    P.decision(f"U3: R11 consistency after the fix: {len(c)} rows, {len(un)} unexplained. Cause of the 16 earlier rows: 12 = J3 vs S4J3 and J2 vs S3, "
               f"the matched re-runs reuse the protocol names and test videos (legitimate difference: one window per video vs multi-window; now marked "
               f"explained when the pair is in S/s_comparison.csv or T/t_comparison.csv); 4 = markdown 0.989 [0.969, 0.999] (an L2 subset AUC computed "
               f"in l_report, in no CSV) whose CI coincided with an R6 overall row (rule now requires the line to name the experiment or protocol).")


def stage_U4(dry):
    import importlib, t_stages
    TS = importlib.reload(t_stages)
    _run("U4 FF++ window-0 store (path fix)", S.shards("u4_t1_extract_ff", "t1_extract.py", ["--only", "ff"], dry), dry)
    if dry: return                                         # T4 needs the full FF++ cache: its dry run follows the real build below
    _run("U4 build FF++ matched cache", [S._cmd("u4_build_ff", "t1_cache.py", ["build", "--only", "ff"], dry, dryflag=False)], dry, par=1)
    _run("U4 verify stores", [S._cmd("u4_verify", "t1_cache.py", ["verify"], dry, dryflag=False)], dry, par=1)
    TS.stage_T4(True); TS.stage_T4(False)
    _run("U4 N1 bootstrap incl. E1 / S0", [S._cmd("u4_n1", "t5_n1.py", [], dry, dryflag=False)], dry, par=1)


def stage_U5(dry):
    import importlib, t_stages
    TS = importlib.reload(t_stages)
    q2 = TD / "q2"; q2.mkdir(parents=True, exist_ok=True); stamp = q2 / "u5_start_utc.txt"
    if not stamp.exists(): stamp.write_text(datetime.now(timezone.utc).isoformat())
    t0 = datetime.fromisoformat(stamp.read_text().strip()); dl = t0 + timedelta(hours=2)
    left = (dl - datetime.now(timezone.utc)).total_seconds()
    import rppg_paths as RP; ck = RP.TPSMM / "checkpoints" / "vox.pth.tar"
    if not (ck.exists() and ck.stat().st_size > 1_000_000):
        if left <= 0:
            P.decision("U5: 2 h time box reached before a working checkpoint was found (sources in T/q2/u5_sources.csv); T6 skipped"); raise RuntimeError("U5 time box")
        r = subprocess.run([RP.TPSMM_PYTHON, str(HERE / "u5_ckpt.py"), "--deadline", dl.isoformat()],
                           timeout=max(120, left), stdout=open(q2 / "u5_ckpt.log", "a"), stderr=subprocess.STDOUT)
        if r.returncode != 0:
            P.decision("U5: no working TPSMM vox checkpoint within the 2 h box (sources tried: T/q2/u5_sources.csv); T6 skipped"); raise RuntimeError("U5 no checkpoint")
        P.decision(f"U5: verified TPSMM checkpoint installed at {datetime.now(timezone.utc).isoformat()} (source in T/q2/u5_sources.csv)")
    (q2 / "setup_start_utc.txt").write_text(t0.isoformat())           # T6's own box now counts from U5's start, 2 h
    TS.T6_BOX_H = 2.0
    TS.stage_T6(dry)


# ── U6: C3d, D3 notches and J6 under matched sampling (fps25) ─────────────────

def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def stage_U6(dry):
    import json
    import night_lib as N
    UD.mkdir(parents=True, exist_ok=True)
    _run("U6 C3d static colour statistics (window 0)", [S._cmd("u6_c3d", "u6.py", ["c3d"], dry)], dry, par=1)
    specs = [dict(experiment="U6D3", set="fps25", signal=g, cond=c, seed=sd) for g in ("green", "chrom", "rppg") for c in ("notchkf", "notchctl") for sd in seeds(dry)]
    def tag(s): return f"u6d3_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("U6 D3 notches (matched fps25)", [(tag(s), [str(HERE / "r_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
         done=lambda c: (not dry) and N.run_done("U6D3", "tf_fps25", f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))
    _run("U6 J6a matched models on CRF (window 0)", [S._cmd("u6_j6eval", "u6.py", ["j6eval"], dry)], dry, par=1,
         done=lambda c: (not dry) and N.run_done("U6J6", "t2model_on_fps25_crf40", "resnet1d_rppg", L.SEEDS_5[-1]))
    js = [dict(set=c, signal=g, seed=sd) for c in ("fps25_crf35", "fps25_crf40") for g in ("green", "chrom", "bg_green", "bg_chrom", "rppg") for sd in seeds(dry)]
    def jtag(s): return f"u6j6_{s['set']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    jm = {jtag(s): s for s in js}
    _run("U6 J6b retrain on CRF (window 0)", [(jtag(s), [str(HERE / "u6.py"), "j6train", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in js], dry,
         done=lambda c: (not dry) and N.run_done("U6J6", f"tf_{jm[c[0]]['set']}_matched", f"resnet1d_{jm[c[0]]['signal']}", jm[c[0]]["seed"]))
    out = UD / f"u6_bootstrap{'_dry' if dry else ''}.csv"
    _run("U6 bootstrap", [S._cmd("boot_U6", "c_stats.py", ["--bootstrap", "--exps", "U6D3", "U6J6", "--out", str(out)], dry)], dry, par=1)


# ── U7: spectra, per-method table, high-band fraction (no training) ───────────

def stage_U7(dry):
    UD.mkdir(parents=True, exist_ok=True)
    _run("U7 spectra / per-method table / high-band fraction", [S._cmd("u7", "u7.py", [], dry)], dry, par=1)


# ── U8: R8 fake pulse injection on matched-sampling models ────────────────────

def stage_U8(dry):
    UD.mkdir(parents=True, exist_ok=True)
    _run("U8 pulse injection, matched models", [S._cmd("u8", "u8.py", [], dry)], dry, par=1)


# ── U9: R9 on matched sampling; U10: paired O1 CIs ────────────────────────────

def stage_U9(dry):
    import json
    import night_lib as N
    UD.mkdir(parents=True, exist_ok=True); cmds, m = [], {}
    for sub in ("all22", "tf"):
        for sd in seeds(dry):
            for model in ("clip_only", "xception_only"):
                t = f"u9_deep_{model}_{sub}_{sd}" + ("_dry" if dry else ""); m[t] = (model, sub, sd)
                cmds.append((t, [str(HERE / "u9.py"), "deep", "--spec", json.dumps(dict(model=model, subset=sub, seed=sd))] + (["--dry"] if dry else [])))
            for g in ("chrom", "rppg"):
                t = f"u9_trace_{g}_{sub}_{sd}" + ("_dry" if dry else ""); m[t] = (f"resnet1d_{g}", sub, sd)
                cmds.append((t, [str(HERE / "u9.py"), "trace", "--spec", json.dumps(dict(signal=g, subset=sub, seed=sd))] + (["--dry"] if dry else [])))
    _run("U9 R9 detectors (matched)", cmds, dry, par=3, done=lambda c: (not dry) and N.run_done("U9", f"strict_{m[c[0]][1]}", m[c[0]][0], m[c[0]][2]))
    _run("U9 report", [S._cmd("u9_report", "u9.py", ["report"], dry)], dry, par=1)


def stage_U10(dry):
    UD.mkdir(parents=True, exist_ok=True)
    _run("U10 O1 paired bootstrap", [S._cmd("u10", "u10.py", [], dry)], dry, par=1)
