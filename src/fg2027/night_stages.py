"""
night_stages.py — overnight stage definitions (re-imported by night_pipeline.py before every stage).
Each stage_X(dry) runs its commands through c_pipeline.run_cmds (≤4 processes, retry once, failures.log).
dry=True: a handful of videos, 1 seed, 1 epoch, raw_dry / *_dry outputs (extraction outputs of the subset are real and
are skipped later). Report generation happens in night_report.py.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import c_pipeline as CP
import pipeline as P
import c_lib as C
import fglib as L

PAR = 4
FG = L.FG
H, I, J = FG / "H", FG / "I", FG / "J"


def _cmd(tag, script, args, dry, dryflag=True):
    return (tag + ("_dry" if dry else ""), [str(HERE / script), *args] + (["--dry"] if dry and dryflag else []))


def run(stage, cmds, dry, par=PAR, done=None):
    CP.DRY = dry
    return CP.run_cmds(stage + (" [dry]" if dry else ""), cmds, done=done or (lambda c: False), par=par)


def shards(tag, script, args, dry, n=PAR):
    return [_cmd(f"{tag}_{i}", script, [*args, "--shard", str(i), "--nshards", str(n)], dry) for i in range(n)]


def train(stage, specs, dry):
    def proto(s):
        return ("ff_official_native" if s["set"] == "g_native" else
                f"iddisj_strict_native_{s['category']}" if s["set"] == "f_native" else f"tf_iddisj_{s['set']}")
    def tag(s): return "train_" + "_".join(str(s[k]) for k in ("experiment", "set", "signal", "seed"))
    def path(s): return C.CX / ("raw_dry" if dry else "raw") / s["experiment"] / proto(s) / f"resnet1d_{s['signal']}" / f"s{s['seed']}.csv"
    m = {tag(s) + ("_dry" if dry else ""): s for s in specs}
    cmds = [(tag(s) + ("_dry" if dry else ""), [str(HERE / "c_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs]
    return run(stage, cmds, dry, done=lambda c: (not dry) and path(m[c[0]]).exists())


def boot(stage, exps, out, dry):
    out = Path(str(out).replace(".csv", "_dry.csv")) if dry else Path(out)
    return run(stage, [_cmd(f"boot_{'_'.join(exps)}", "c_stats.py", ["--bootstrap", "--exps", *exps, "--out", str(out)], dry)], dry, par=1,
               done=lambda c: (not dry) and out.exists())


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def disk_ok(stage, need_gb):
    free = shutil.disk_usage(str(L.DATA)).free / 1e9
    P.decision(f"{stage}: disk check {free:.1f} GB free (need ~{need_gb} GB)")
    if free < need_gb + 10:
        raise RuntimeError(f"{stage}: only {free:.1f} GB free")


def py(script, args, dry):
    """Single in-order helper script (report-like), retried once via run_cmds."""
    return [_cmd(Path(script).stem + "_" + "_".join(a.strip("-") for a in args)[:40], script, args, dry)]


# ── H1: res25 = face crop 256² + 25 fps (frame dropping) + fixed encode ─────────

def stage_H1(dry):
    H.mkdir(parents=True, exist_ok=True)
    disk_ok("H1", 2)
    run("H1 transcode", shards("res25", "d_transcode.py", ["res25"], dry), dry)
    run("H1 metadata", [_cmd("meta_res25", "c_meta.py", ["--set", "sample:res25"], dry)], dry, par=1)
    run("H1 extract", shards("extract_res25", "c_extract.py", ["--set", "res25"], dry), dry)
    run("H1 frames", shards("frames_res25", "d_analysis.py", ["frames", "res25"], dry), dry)
    run("H1 D2 agg", [_cmd("d2agg_h1", "d_analysis.py", ["d2agg"], dry, dryflag=False)], dry, par=1)
    sig = [s + b for s in ("green", "chrom", "rppg") for b in ("", "_bandlow", "_bandcard", "_bandhigh12")]
    train("H1 train", [dict(experiment="H1", set="res25", signal=g, seed=sd) for g in sig for sd in seeds(dry)], dry)
    boot("H1 bootstrap", ["H1"], H / "h1_bootstrap.csv", dry)
    run("H1 band power", [_cmd("bandpower_res25", "d_analysis.py", ["bandpower", "res25"], dry, dryflag=False)], dry, par=1)


# ── J1: causal intervention ───────────────────────────────────────────────────

def stage_J1(dry):
    J.mkdir(parents=True, exist_ok=True)
    disk_ok("J1", 1)
    run("J1 models", [_cmd("j1_models", "j1.py", ["models"], dry)], dry, par=1)
    run("J1a trace", [_cmd("j1_trace", "j1.py", ["trace"], dry)], dry, par=1)
    run("J1b sample", [_cmd("j1_sample", "j1.py", ["sample"], dry)], dry, par=1)
    run("J1b make", shards("j1_make", "j1.py", ["make"], dry), dry)
    for v in ("j1b_ctl", "j1b_mod"):
        run(f"J1b extract {v}", shards(f"extract_{v}", "c_extract.py", ["--set", v], dry), dry)
    run("J1b evaluate", [_cmd("j1_video", "j1.py", ["video"], dry)], dry, par=1)


# ── J2: negative controls ─────────────────────────────────────────────────────

def stage_J2(dry):
    J.mkdir(parents=True, exist_ok=True)
    specs = [dict(control=c, signal=s, seed=sd) for c in ("a", "b", "c") for s in ("chrom", "bg_chrom", "green", "rppg") for sd in seeds(dry)]
    def tag(s): return f"j2_{s['control']}_{s['signal']}_{s['seed']}"
    cmds = [_cmd(tag(s), "j2.py", ["--spec", json.dumps(s)], dry) for s in specs]
    import night_lib as N
    m = {tag(s) + ("_dry" if dry else ""): s for s in specs}
    run("J2 train", cmds, dry, done=lambda c: (not dry) and N.run_done("J2", f"negctl_{m[c[0]]['control']}", f"resnet1d_{m[c[0]]['signal']}", m[c[0]]["seed"]))
    boot("J2 bootstrap", ["J2"], J / "j2_bootstrap.csv", dry)


# ── I1–I5: DCT (lip / background / zigzag bands / temporal) ───────────────────

def _i_extract(stage, sets, dry, temporal):
    for s in sets:
        run(f"{stage} extract {s}", shards(f"iext_{s}", "i_extract.py", ["--set", s] + (["--temporal"] if temporal else []), dry), dry)


def _i_train(stage, specs, dry):
    import night_lib as N
    def proto(s): return s["set"] + (f"_{s['category']}" if s.get("category") else "")
    def tag(s): return f"itrain_{s['experiment']}_{proto(s)}_{s['feature']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    cmds = [(tag(s), [str(HERE / "i_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs]
    run(f"{stage} train", cmds, dry, done=lambda c: (not dry) and N.run_done(m[c[0]]["experiment"], proto(m[c[0]]), f"dct_{m[c[0]]['feature']}", m[c[0]]["seed"]))


def stage_I1(dry):
    I.mkdir(parents=True, exist_ok=True)
    _i_extract("I1", ["native", "fps25"], dry, temporal=True)   # temporal lip DCT reused by I4
    _i_extract("I1", ["fps30", "res_norm", "res25"], dry, temporal=False)
    _i_train("I1", [dict(experiment="I1", set=s, feature="lip", seed=sd)
                    for s in ("native", "fps30", "fps25", "res_norm", "res25") for sd in seeds(dry)], dry)
    boot("I1 bootstrap", ["I1"], I / "i1_bootstrap.csv", dry)


def stage_I2(dry):
    _i_train("I2", [dict(experiment="I2", set=s, feature="bg", seed=sd) for s in ("native", "fps25", "res_norm") for sd in seeds(dry)], dry)
    boot("I2 bootstrap", ["I2"], I / "i2_bootstrap.csv", dry)


def stage_I3(dry):
    _i_train("I3", [dict(experiment="I3", set=s, feature=f, seed=sd) for s in ("native", "fps25", "res_norm")
                    for f in ("lip_low", "lip_mid", "lip_high") for sd in seeds(dry)], dry)
    boot("I3 bootstrap", ["I3"], I / "i3_bootstrap.csv", dry)


def stage_I4(dry):
    _i_train("I4", [dict(experiment="I4", set=s, feature=f, seed=sd) for s in ("native", "fps25")
                    for f in ("temporal", "temporal_shuf") for sd in seeds(dry)], dry)
    boot("I4 bootstrap", ["I4"], I / "i4_bootstrap.csv", dry)
    run("I4 scalar", [_cmd("i4_scalar_c2", "i_scalar.py", ["native", "fps25"], dry)], dry, par=1)


def stage_I5(dry):
    _i_extract("I5", ["f_native", "g_native"], dry, temporal=True)
    feats = ("lip", "bg", "lip_low", "lip_mid", "lip_high", "temporal", "temporal_shuf")
    specs = [dict(experiment="I5", set="f_native", category=c, feature=f, seed=sd) for c in ("FS", "FR") for f in feats for sd in seeds(dry)]
    specs += [dict(experiment="I5", set="g_native", feature=f, seed=sd) for f in feats for sd in seeds(dry)]
    _i_train("I5", specs, dry)
    boot("I5 bootstrap", ["I5"], I / "i5_bootstrap.csv", dry)
    run("I5 scalar", [_cmd("i4_scalar_fg", "i_scalar.py", ["f_native", "g_native"], dry)], dry, par=1)


# ── H2: FF++ face-green per-method diagnostics (read-only unless a bug is found) ──

def stage_H2(dry):
    H.mkdir(parents=True, exist_ok=True)
    run("H2 diagnostics", [_cmd("h2", "h2.py", [], dry)], dry, par=1)
    if not dry:
        ck = json.loads((H / "h2_checks.json").read_text())
        P.decision(f"H2: bug_suspected={ck['bug_suspected']} (same test reals for every method: {ck['per_method_auc_uses_all_test_reals']}; "
                   f"test videos lost per method {ck['test_videos_lost_per_method']}; max green seed std {ck['green_seed_std_max']:.3f}) "
                   + ("-> no rerun needed" if not ck["bug_suspected"] else "-> flagged for the report; no automatic fix"))


# ── H3: FF++ background regions, packet sizes, coupling ───────────────────────

def stage_H3(dry):
    H.mkdir(parents=True, exist_ok=True)
    run("H3 extract", shards("h3_extract", "h3.py", ["extract"], dry), dry)
    run("H3 packets", shards("h3_packets", "h3.py", ["packets"], dry), dry)
    run("H3 regions", [_cmd("h3_regions", "h3.py", ["regions"], dry)], dry, par=1)
    run("H3 analyze", [_cmd("h3_analyze", "h3.py", ["analyze"], dry)], dry, par=1)
    import night_lib as N
    specs = [dict(region=g, signal=s, seed=sd) for g in ("face", "ring", "mid", "far") for s in ("chrom", "green") for sd in seeds(dry)]
    def tag(s): return f"h3_train_{s['region']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    cmds = [(tag(s), [str(HERE / "h3.py"), "train", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs]
    run("H3 train", cmds, dry, done=lambda c: (not dry) and N.run_done("H3", "ff_official_native", f"resnet1d_{m[c[0]]['region']}_{m[c[0]]['signal']}", m[c[0]]["seed"]))
    boot("H3 bootstrap", ["H3"], H / "h3_bootstrap.csv", dry)


# ── J5: training-free 4–12 Hz score ───────────────────────────────────────────

J5_SETS = ["native", "fps25", "res_norm", "res25", "f_native:FS", "f_native:FR", "g_native"]


def stage_J5(dry):
    J.mkdir(parents=True, exist_ok=True)
    def out(s): return J / f"j5_{s.replace(':', '-')}{'_dry' if dry else ''}.csv"
    m = {f"j5_{s.replace(':', '-')}" + ("_dry" if dry else ""): s for s in J5_SETS}
    run("J5 scores", [_cmd(f"j5_{s.replace(':', '-')}", "j5.py", [s], dry) for s in J5_SETS], dry,
        done=lambda c: (not dry) and out(m[c[0]]).exists())


# ── J3: cross-dataset transfer ────────────────────────────────────────────────

def stage_J3(dry):
    import night_lib as N
    specs = [dict(source=s, signal=g, seed=sd) for s in ("tf", "cdf", "ff") for g in ("chrom", "bg_chrom", "green") for sd in seeds(dry)]
    first = {"tf": "ff", "cdf": "ff", "ff": "fr"}            # last target written by j3.py for that source
    def tag(s): return f"j3_{s['source']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    cmds = [(tag(s), [str(HERE / "j3.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs]
    run("J3 train", cmds, dry, par=3,       # ~1.1 GB RAM each; 3 in parallel leaves room for other work
        done=lambda c: (not dry) and N.run_done("J3", f"{m[c[0]]['source']}_to_{first[m[c[0]]['source']]}", f"resnet1d_{m[c[0]]['signal']}", m[c[0]]["seed"]))
    boot("J3 bootstrap", ["J3"], J / "j3_bootstrap.csv", dry)


# ── J4: heart rate plausibility ───────────────────────────────────────────────

def stage_J4(dry):
    J.mkdir(parents=True, exist_ok=True)
    run("J4 heart rate", [_cmd("j4", "j4.py", [], dry)], dry, par=1, done=lambda c: (not dry) and (J / "j4_auc.csv").exists())


# ── J6: compression stress test (CRF 35 / 40) ─────────────────────────────────

def stage_J6(dry):
    disk_ok("J6", 3)
    for crf in ("fps25_crf35", "fps25_crf40"):
        run(f"J6 transcode {crf}", shards(crf, "d_transcode.py", [crf], dry), dry)
        run(f"J6 extract {crf}", shards(f"extract_{crf}", "c_extract.py", ["--set", crf], dry), dry)
    run("J6a D7 models on CRF", [_cmd("j6_eval", "j6.py", [], dry)], dry, par=1,
        done=lambda c: (not dry) and (C.CX / "raw" / "J6" / "d7model_on_fps25_crf40" / "resnet1d_rppg" / f"s{L.SEEDS_5[-1]}.csv").exists())
    train("J6b retrain", [dict(experiment="J6", set=crf, signal=g, seed=sd) for crf in ("fps25_crf35", "fps25_crf40")
                          for g in ("green", "chrom", "bg_green", "bg_chrom", "rppg") for sd in seeds(dry)], dry)
    boot("J6 bootstrap", ["J6"], J / "j6_bootstrap.csv", dry)
    def out(s): return J / f"j5_{s}{'_dry' if dry else ''}.csv"
    run("J6c J5 score", [_cmd(f"j5_{s}", "j5.py", [s], dry) for s in ("fps25_crf35", "fps25_crf40")], dry,
        done=lambda c: (not dry) and out(c[0].replace("_dry", "")[3:]).exists())
