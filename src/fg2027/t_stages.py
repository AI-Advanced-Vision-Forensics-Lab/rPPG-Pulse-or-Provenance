"""
t_stages.py — stage T for t_pipeline.py (re-imported before every stage): every abstract / main-table result from MATCHED sampling
(one window per video = frames 0–159; videos < 160 frames excluded; identical windowing for reals and fakes in training and test).
Machinery as s_stages: <= 4 processes, retry once then failures.log, dry run first; any command failing twice fails its stage
(no real run after a failed dry run, no upload), the queue continues. Cache-based experiments run UNMODIFIED scripts through
t_root.py, which re-roots every output under results/fg2027/T/root/ (originals cannot be written).
"""

import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import night_stages as S
import pipeline as P
import fglib as L

HERE = Path(__file__).resolve().parent
FG = L.FG; TD = FG / "T"; TR = TD / "root"
CONDS = ("plain", "shuf", "bandlow", "bandcard", "bandhigh12")
E1_MODELS = ["clip_only", "clip_only_mlp", "clip_rppg", "clip_dct", "clip_rppg_dct"]
E1_LONG = ["gfeval", "gfeval_clean", "gfeval_nopretrain", "gfeval_nopretrain_clean", "xdata_cdfpp_to_ff", "xdata_ff_to_cdfv2"]
E2_MODELS = ["rppg_dct", "clip_only", "clip_rppg_dct"]


def seeds(dry, n=5): return L.SEEDS_5[:1] if dry else (L.SEEDS_5 if n == 5 else L.SEEDS_10)


def _run(name, cmds, dry, **kw):
    failed = S.run(name, cmds, dry, **kw)
    if failed: raise RuntimeError(f"{name}{' [dry]' if dry else ''}: {len(failed)} command(s) failed twice: {failed[:5]}")


def _rr(tag, script, args, dry, dryflag=True):
    """command running <script> through t_root.py (outputs re-rooted under T/root/)."""
    return (tag + ("_dry" if dry else ""), [str(HERE / "t_root.py"), script, *args] + (["--dry"] if dry and dryflag else []))


def _rboot(name, exps, out, dry):
    out = Path(str(out).replace(".csv", "_dry.csv")) if dry else Path(out)
    _run(name, [_rr(f"boot_{'_'.join(exps)}", "c_stats.py", ["--bootstrap", "--exps", *exps, "--out", str(out)], dry)], dry, par=1)


def _disk(stage, need_gb):
    free = shutil.disk_usage(str(L.DATA)).free / 1e9
    P.decision(f"{stage}: disk check {free:.1f} GB free (need ~{need_gb} GB)")
    if free < need_gb + 5: raise RuntimeError(f"{stage}: only {free:.1f} GB free")


def _done_runone(exp, s, dry):
    root = TR / ("dryrun" if dry else "raw")
    tag = f"s{s['seed']}" + (f"__{s['heldout']}" if s.get("heldout") else "")
    return (not dry) and (root / exp / s["protocol"] / s["model"] / f"{tag}.csv").exists()


def _runone(name, specs, dry):
    def tag(s): return f"t_{s['experiment']}_{s['protocol']}_{s['model']}_{s['seed']}" + (f"_{s['heldout']}" if s.get("heldout") else "")
    m = {tag(s) + ("_dry" if dry else ""): s for s in specs}
    _run(name, [_rr(tag(s), "n_runone.py", ["--spec", json.dumps(s)], dry) for s in specs], dry,
         done=lambda c: _done_runone(m[c[0]]["experiment"], m[c[0]], dry))


# ── T1: matched feature stores and matched cache ──────────────────────────────

def stage_T1(dry):
    TD.mkdir(parents=True, exist_ok=True)
    if not dry: _disk("T1", 3)
    _run("T1 setup T/root", [(f"t_root_setup{'_dry' if dry else ''}", [str(HERE / "t_root.py"), "--setup"])], dry, par=1)
    _run("T1 window-0 CLIP / Xception / lip DCT", S.shards("t1_extract", "t1_extract.py", [], dry), dry)
    if dry: return                                             # the cache is built from the full store only
    _run("T1 build matched cache", [S._cmd("t1_build", "t1_cache.py", ["build"], dry, dryflag=False)], dry, par=1)
    _run("T1 verify vs old stores", [S._cmd("t1_verify", "t1_cache.py", ["verify"], dry, dryflag=False)], dry, par=1)


# ── T2: causal tests on matched-sampling models ───────────────────────────────

def stage_T2(dry):
    import night_lib as N
    sfx = "_dry" if dry else ""
    sigs = ["green", "chrom", "bg_green", "bg_chrom", "rppg"]
    _run("T2 fps25 models", [S._cmd(f"t2_models_{g}", "t2.py", ["models", "--signal", g], dry) for g in sigs], dry,
         done=lambda c: (not dry) and all((N.MODELS_DIR / f"T2_fps25_{c[0].split('t2_models_')[1]}_s{sd}.pt").exists() for sd in seeds(dry)))
    _run("T2 window-0 CLIP (fps30 sample, J1b videos)", S.shards("t2_clip", "t2.py", ["clip"], dry), dry)
    _run("T2 CLIP model (fps30)", [S._cmd("t2_clipmodel", "t2.py", ["clipmodel"], dry)], dry, par=1,
         done=lambda c: (not dry) and all((N.MODELS_DIR / f"T2_fps30_clip_only_s{sd}.pt").exists() for sd in seeds(dry)))
    _run("T2 J1a", [S._cmd("t2_j1a", "t2.py", ["j1a"], dry)], dry, par=1)
    _run("T2 J1b", [S._cmd("t2_j1b", "t2.py", ["j1b"], dry)], dry, par=1)


# ── T3: normalization ladder with window 0 only ───────────────────────────────

def stage_T3(dry):
    import night_lib as N
    import r_train
    if not dry: _disk("T3", 1)
    for st in ("res_norm", "res25"):
        _run(f"T3 matched extraction {st}", S.shards(f"r_extract_{st}", "r_extract.py", ["--set", st], dry), dry)
    specs = [dict(experiment="T3", set="res_norm", signal=g, cond="plain", seed=sd, need_rf=False) for g in ("chrom", "green") for sd in seeds(dry)]
    specs += [dict(experiment="T3", set="res25", signal=g, cond=c, seed=sd) for g in ("chrom", "green", "rppg")
              for c in ("plain", "bandlow", "bandcard", "bandhigh12") for sd in seeds(dry)]
    def proto(s): return r_train.PROTO[s["set"]]
    def tag(s): return f"t3_{proto(s)}_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("T3 D5/H1 train", [(tag(s), [str(HERE / "r_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
         done=lambda c: (not dry) and N.run_done("T3", proto(m[c[0]]), f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))
    out = TD / f"t3_bootstrap{'_dry' if dry else ''}.csv"
    _run("T3 bootstrap", [S._cmd("boot_T3", "c_stats.py", ["--bootstrap", "--exps", "T3", "--out", str(out)], dry)], dry, par=1)
    csv = str(FG / "C" / "c2b_sample.csv"); res = str(TD / "t3_p3_results.csv")
    _run("T3 P3 matched (standalone)", [(f"t3_p3{'_dry' if dry else ''}", [str(HERE / "t3_p3.py"), "evaluate", "--csv", csv, "--out",
                                         str(FG / "P" / "p3_extract"), "--res", res] + (["--dry"] if dry else []))], dry, par=1)


# ── T4: CLIP vs fusion (E1, E4) from the matched cache ────────────────────────

def stage_T4(dry):
    specs = [dict(experiment="S0", protocol=p, model=m, seed=s) for p in ("iddisj_loose_v2", "iddisj_strict", "iddisj_appearance")
             for m in ("rppg_dct", "clip_rppg_dct") for s in seeds(dry)]
    specs += [dict(experiment="E1", protocol=p, model=m, seed=s) for p in ("iddisj_strict", "iddisj_appearance")
              for m in E1_MODELS if m != "clip_rppg_dct" for s in seeds(dry)]
    specs += [dict(experiment="E1", protocol=p, model=m, seed=s) for p in E1_LONG for m in E1_MODELS for s in seeds(dry, 10)]
    if dry: specs = specs[:4] + [s for s in specs if s["protocol"] == "gfeval"][:1] + [s for s in specs if s["protocol"].startswith("xdata")][:1]
    _runone("T4 S0 + E1 (matched cache)", specs, dry)
    if not dry: _run("T4 aggregate E1/S0 + E4", [_rr("t4_agg", "t_agg.py", ["S0", "E1", "--e4"], dry, dryflag=False)], dry, par=1)


# ── T5: evaluation pitfalls from the matched cache (+ O3 window-0 crops) ───────

def stage_T5(dry):
    import night_lib as N
    sfx = "_dry" if dry else ""
    specs = [dict(experiment="E2", protocol="random_split", model=m, seed=s) for m in E2_MODELS for s in seeds(dry)]
    specs += [dict(experiment="E2", protocol=p, model=m, seed=s, heldout=h) for p in ("lomo_loose", "lomo_loose_clean", "lomo_strict")
              for m in E2_MODELS for h in (L.ALL_METHODS[:1] if dry else L.ALL_METHODS) for s in seeds(dry)]
    specs += [dict(experiment="N3", protocol="iddisj_strict", model=m, seed=s, fixed_epochs=True) for m in E2_MODELS for s in seeds(dry)]
    _runone("T5 E2 + N3 (matched cache)", specs, dry)
    if not dry: _run("T5 aggregate E2/N3", [_rr("t5_agg", "t_agg.py", ["E2", "N3"], dry, dryflag=False)], dry, par=1)
    # L2 / N2 / O1 (official split; xception_only uses the matched window-0 Xception store)
    for exp, script, variants in (("L2", "l2.py", ("full", "rm_tf", "rm_fsfr", "rm_both")), ("N2", "n_l2.py", ("rand_tf", "rand_fsfr", "rand_both")),
                                  ("O1", "n_l2.py", ("same", "cross", "rand_same", "rand_cross"))):
        sp = [dict(protocol=p, variant=v, model=mo, seed=sd, **({} if exp == "L2" else {"experiment": exp}))
              for p in ("gfeval", "indata") for v in variants for mo in ("clip_only", "xception_only", "rppg_dct") for sd in seeds(dry)]
        def tag(s, exp=exp): return f"t5_{exp.lower()}_{s['protocol']}_{s['variant']}_{s['model']}_{s['seed']}"
        m = {tag(s) + sfx: s for s in sp}
        _run(f"T5 {exp} (matched)", [_rr(tag(s), script, ["--spec", json.dumps(s)], dry) for s in sp], dry,
             done=lambda c, exp=exp, m=m: (not dry) and (TR / "C" / "raw" / exp / f"{m[c[0]]['protocol']}_{m[c[0]]['variant']}" / m[c[0]]["model"] / f"s{m[c[0]]['seed']}.csv").exists())
        _rboot(f"T5 {exp} bootstrap", [exp], TD / f"t5_{exp.lower()}_bootstrap.csv", dry)
    # N1: bootstrap CIs from the saved per-video predictions
    if not dry: _run("T5 N1 bootstrap (saved predictions)", [S._cmd("t5_n1", "t5_n1.py", [], dry, dryflag=False)], dry, par=1)
    # O2: CLIP similarity with window-0 CLIP
    _run("T5 O2 (window-0 CLIP)", [_rr("t5_o2", "t5_o2.py", [], dry)], dry, par=1)
    # O3: fine-tuned Xception on window-0 crops; time budget 10 h from the start of O3 training
    if not dry: _disk("T5 O3", 4)
    _run("T5 O3 window-0 crops", [_rr(f"t5_o3_crops_{i}", "t5_o3.py", ["crops", "--shard", str(i), "--nshards", "4"], dry) for i in range(4)], dry)
    dl = (datetime.now(timezone.utc) + timedelta(hours=10)).isoformat(); os.environ["O3_DEADLINE_UTC"] = dl
    import c_pipeline as CP
    for env in (getattr(CP, "ENV", None), getattr(P, "ENV", None)):
        if isinstance(env, dict): env["O3_DEADLINE_UTC"] = dl
    order = [("full", 42), ("overlap_removed", 42), ("random_removed", 42), ("full", 7), ("overlap_removed", 7), ("random_removed", 7)]
    for cond, sd in (order[:1] if dry else order):
        if datetime.now(timezone.utc) > datetime.fromisoformat(dl): P.decision(f"T5 O3: {cond} seed {sd} not started - 10 h budget reached"); continue
        _run(f"T5 O3 train {cond} s{sd}", [_rr(f"t5_o3_{cond}_{sd}", "t5_o3.py", ["train", "--spec", json.dumps(dict(condition=cond, seed=sd))], dry)], dry, par=1,
             done=lambda c, cond=cond, sd=sd: (not dry) and (TR / "C" / "raw" / "O3" / f"indata_{cond}" / "xception_ft" / f"s{sd}.csv").exists())
    _rboot("T5 O3 bootstrap", ["O3"], TD / "t5_o3_bootstrap.csv", dry)


# ── T6: Q1 mechanism with a second generator (TPSMM), time-boxed setup ────────

T6_BOX_H = 3.0


def stage_T6(dry):
    import subprocess
    import time
    import night_lib as N
    q2 = TD / "q2"; q2.mkdir(parents=True, exist_ok=True)
    stamp = q2 / "setup_start_utc.txt"
    if not stamp.exists(): stamp.write_text(datetime.now(timezone.utc).isoformat())
    t0 = datetime.fromisoformat(stamp.read_text().strip()); deadline = t0 + timedelta(hours=T6_BOX_H)
    def left(): return (deadline - datetime.now(timezone.utc)).total_seconds()
    have_video = lambda: any((q2 / "gen" / "b_tps").glob("*.mp4")) if (q2 / "gen" / "b_tps").exists() else False
    if not have_video():
        if left() <= 0:
            P.decision(f"T6: no TPSMM video generated within {T6_BOX_H:.0f} h of setup start ({t0.isoformat()}); T6 stopped and skipped (see T/q2/setup.log)")
            raise RuntimeError("T6 time box exceeded before generation")
        r = subprocess.run(["bash", str(HERE / "t6_setup.sh")], timeout=max(60, left()))
        if r.returncode != 0:
            P.decision(f"T6: TPSMM setup failed (rc={r.returncode}; see T/q2/setup.log); T6 skipped")
            raise RuntimeError("T6 setup failed")
    _run("T6 prepare crops", [S._cmd("t6_prepare", "t6.py", ["prepare"], dry)], dry, par=1)
    import rppg_paths as RP; tps_py = RP.TPSMM_PYTHON
    sample = str(FG / "Q" / "q1_sample.csv")
    if not have_video():                                       # first generated video must appear inside the time box
        r = subprocess.run([tps_py, str(HERE / "t6_tps_generate.py"), "--sample", sample, "--q2", str(q2), "--limit", "1"],
                           timeout=max(60, left()), stdout=open(q2 / "gen_smoke.log", "a"), stderr=subprocess.STDOUT)
        if not have_video():
            P.decision(f"T6: TPSMM smoke generation produced no video (rc={r.returncode}; see T/q2/gen_smoke.log); T6 skipped")
            raise RuntimeError("T6 generation failed")
        P.decision(f"T6: first TPSMM video generated at {datetime.now(timezone.utc).isoformat()} ({(datetime.now(timezone.utc) - t0).total_seconds() / 60:.0f} min after setup start; inside the {T6_BOX_H:.0f} h box)")
    if dry:
        subprocess.run([tps_py, str(HERE / "t6_tps_generate.py"), "--sample", sample, "--q2", str(q2), "--limit", "3"],
                       stdout=open(q2 / "gen_dry.log", "a"), stderr=subprocess.STDOUT)
    else:
        procs = [subprocess.Popen([tps_py, str(HERE / "t6_tps_generate.py"), "--sample", sample, "--q2", str(q2), "--shard", str(i), "--nshards", "2"],
                                  stdout=open(q2 / f"gen_{i}.log", "a"), stderr=subprocess.STDOUT) for i in range(2)]
        rc = [p.wait() for p in procs]; n = len(list((q2 / "gen" / "b_tps").glob("*.mp4")))
        P.decision(f"T6: TPSMM generation finished rc={rc}, {n} videos")
        if n < 50: raise RuntimeError(f"T6: only {n} TPSMM videos")
    _run("T6 paste-back (mode a)", [S._cmd("t6_paste", "t6.py", ["paste"], dry)], dry, par=1)
    _run("T6 common re-encode", [S._cmd("t6_common", "t6.py", ["common"], dry)], dry, par=1)
    _run("T6 window-0 extraction", S.shards("t6_extract", "t6.py", ["extract"], dry), dry)
    specs = [dict(pair=p, signal=g, cond=c, seed=sd) for p in ("lp_a", "lp_a2", "lp_b", "tps_a", "tps_b") for g in ("chrom", "green", "bg_chrom", "ff_chrom", "rppg")
             for c in CONDS for sd in seeds(dry)]
    if dry: specs = [s for s in specs if s["cond"] in ("plain", "bandhigh12") and s["signal"] == "chrom"]
    def tag(s): return f"t6_{s['pair']}_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("T6 real vs reenacted (window 0)", [(tag(s), [str(HERE / "t6.py"), "train", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
         done=lambda c: (not dry) and N.run_done("T6", f"self_{m[c[0]]['pair']}", f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))
    out = TD / f"t6_bootstrap{'_dry' if dry else ''}.csv"
    _run("T6 bootstrap", [S._cmd("boot_T6", "c_stats.py", ["--bootstrap", "--exps", "T6", "--out", str(out)], dry)], dry, par=1)
    _run("T6 band power", [S._cmd("t6_power", "t6.py", ["power"], dry)], dry, par=1)
    _run("T6 window-0 CLIP", S.shards("t6_clip", "t6.py", ["clip"], dry), dry)
    ds = [dict(family=f, model=mo, seed=sd) for f in ("tf", "cdf") for mo in ("chrom", "bg_chrom", "green", "clip_only") for sd in seeds(dry)]
    def dtag(s): return f"t6_det_{s['family']}_{s['model']}_{s['seed']}" + ("_dry" if dry else "")
    dm = {dtag(s): s for s in ds}
    _run("T6 detectors", [(dtag(s), [str(HERE / "t6.py"), "detect", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in ds], dry, par=3,
         done=lambda c: (not dry) and (q2 / "detect" / f"{dm[c[0]]['family']}_{dm[c[0]]['model']}_s{dm[c[0]]['seed']}.csv").exists())
    _run("T6 detector summary", [S._cmd("t6_detsum", "t6.py", ["detect_summary"], dry)], dry, par=1)
