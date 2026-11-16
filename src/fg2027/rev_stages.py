"""
rev_stages.py — review stages R1–R11 for rev_pipeline.py (re-imported before every stage).
Same machinery as before (night_stages helpers: ≤4 processes, retry once then failures.log, dry run first, bootstrap, upload).
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import night_stages as S
import pipeline as P
import fglib as L

HERE = Path(__file__).resolve().parent
FG = L.FG
RD = FG / "R"
SIGS = ("chrom", "bg_chrom", "ff_chrom", "green", "rppg")
CONDS = ("plain", "shuf", "bandlow", "bandcard", "bandhigh12")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def _train(stage, exp, sets, sigs, conds, dry, extra=None, par=4):
    import night_lib as N
    import r_train
    specs = [dict(experiment=exp, set=st, signal=sg, cond=cd, seed=sd, **(extra or {})) for st in sets for sg in sigs for cd in conds for sd in seeds(dry)]
    def proto(s): return r_train.PROTO[s["set"]] + (f"_L{s['L']}" if "L" in s else "")
    def tag(s): return f"{exp.lower()}_{proto(s)}_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    cmds = [(tag(s), [str(HERE / "r_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs]
    S.run(f"{stage} train", cmds, dry, par=par,
          done=lambda c: (not dry) and N.run_done(exp, proto(m[c[0]]), f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))


# ── R1: matched temporal sampling ─────────────────────────────────────────────

def stage_R1(dry):
    RD.mkdir(parents=True, exist_ok=True)
    S.disk_ok("R1", 2)
    for s in ("native", "fps25", "f_native", "g_native", "yt_native"):
        S.run(f"R1 extract {s}", S.shards(f"r_extract_{s}", "r_extract.py", ["--set", s], dry), dry)
    if not dry:
        import r_lib as R
        chk = __import__("pandas").concat([R.check(s, 40).assign(set=s) for s in ("native", "fps25", "f_native", "g_native")])
        L.write_csv_atomic(RD / "r1_trace_check.csv", chk)
        P.decision(f"R1: per-frame extraction reproduces the stored C window-0 traces: max |diff| chrom {chk.chrom.max():.2e}, green {chk.green.max():.2e}, "
                   f"bg_chrom {chk.bg_chrom.max():.2e} over {len(chk)} videos.")
    _train("R1", "R1", ("native", "fps25", "f_native:FS", "f_native:FR", "g_native"), SIGS, CONDS, dry)
    S.boot("R1 bootstrap", ["R1"], RD / "r1_bootstrap.csv", dry)


# ── R2: POS traces ────────────────────────────────────────────────────────────

def stage_R2(dry):
    _train("R2", "R2", ("fps25", "f_native:FS", "f_native:FR", "g_native"), ("pos", "bg_pos", "ff_pos"), CONDS, dry)
    S.boot("R2 bootstrap", ["R2"], RD / "r2_bootstrap.csv", dry)
    specs = [dict(family=f, signal=g, seed=sd) for f in ("tf", "cdf") for g in ("pos", "bg_pos", "ff_pos") for sd in seeds(dry)]
    def tag(s): return f"r2p2_{s['family']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    S.run("R2 P2 test (POS)", [(tag(s), [str(HERE / "r2_p2.py"), "run", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
          done=lambda c: (not dry) and (RD / "r2_p2" / f"{m[c[0]]['family']}_{m[c[0]]['signal']}_s{m[c[0]]['seed']}.csv").exists())
    if not dry:
        S.run("R2 P2 aggregate", [S._cmd("r2p2_agg", "r2_p2.py", ["aggregate"], dry, dryflag=False)], dry, par=1)


# ── R3: imbalance metrics (re-create E1 GF-eval and E2 LOMO strict with predictions first) ──

E1_GF_SEEDS = [42, 7, 123, 999, 2024, 314, 271, 100, 555, 888]


def stage_R3(dry):
    import c_lib as C
    specs = [dict(experiment="R3E", protocol="gfeval", model=m, seed=sd) for m in ("clip_only", "clip_rppg_dct") for sd in (E1_GF_SEEDS[:1] if dry else E1_GF_SEEDS)]
    specs += [dict(experiment="R3E", protocol="lomo_strict", model=m, seed=sd, heldout=h) for m in ("clip_only", "clip_rppg_dct", "rppg_dct")
              for sd in seeds(dry) for h in (L.ALL_METHODS[:1] if dry else L.ALL_METHODS)]
    root = FG / ("dryrun" if dry else "raw")
    def tag(s): return f"r3e_{s['protocol']}_{s['model']}_{s['seed']}" + (f"_{s['heldout']}" if "heldout" in s else "") + ("_dry" if dry else "")
    def path(s): return root / "R3E" / s["protocol"] / s["model"] / (f"s{s['seed']}" + (f"__{s['heldout']}" if "heldout" in s else "") + ".csv")
    m = {tag(s): s for s in specs}
    S.run("R3 re-create E1/E2 cells with predictions", [(tag(s), [str(HERE / "n_runone.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else []))
                                                       for s in specs], dry, done=lambda c: path(m[c[0]]).exists())
    if not dry:
        S.run("R3 re-create check", [S._cmd("r3_check", "r3.py", ["check"], dry, dryflag=False)], dry, par=1)
    S.run("R3 metrics", [S._cmd("r3_metrics", "r3.py", ["metrics"], dry)], dry, par=1)


# ── R4: test-only check and validation role ───────────────────────────────────

def stage_R4(dry):
    S.run("R4 audit", [S._cmd("r4_audit", "r4.py", ["audit"], dry, dryflag=False)], dry, par=1)
    S.run("R4 test-only recompute", [S._cmd("r4_recompute", "r4.py", ["recompute"], dry)], dry, par=1)


# ── R5: identity-level (cluster) bootstrap ────────────────────────────────────

def stage_R5(dry):
    S.run("R5 cluster bootstrap", [S._cmd("r5", "r5.py", [], dry)], dry, par=1)


# ── R6: window length (provenance + clean sweep) ──────────────────────────────

R6_LENS = (80, 128, 160, 240, 320)


def stage_R6(dry):
    import night_lib as N
    S.run("R6 provenance", [S._cmd("r6_prov", "r6.py", ["prov"], dry, dryflag=False)], dry, par=1)
    for s in ("fps25", "g_native"):
        S.run(f"R6 RhythmFormer at 5 lengths {s}", S.shards(f"r6_rf_{s}", "r6_rf.py", ["--set", s], dry), dry)
    if dry:
        design = {"fps25": {"main": [160], "secondary": []}, "g_native": {"main": [160], "secondary": []}}
    else:
        S.run("R6 RF check", [S._cmd("r6_check", "r6.py", ["check"], dry, dryflag=False)], dry, par=1)
        S.run("R6 design", [S._cmd("r6_design", "r6.py", ["design"], dry, dryflag=False)], dry, par=1)
        design = json.loads((RD / "r6_design.json").read_text())
        P.decision(f"R6 design: comparable sets = {design}; counts in R/r6_counts.csv. TF fps25 main = one common "
                   f"set (>= 160 native frames) at 80/128/160; 240/320 secondary on their own sets, not directly comparable. FF++: common set "
                   f"across all five lengths if it keeps >= 50% and >= 30 test videos per class, else longest lengths dropped to secondary.")
    specs = []
    for st, dsg in design.items():
        for g in ("chrom", "bg_chrom", "ff_chrom", "rppg_r6"):
            for c in CONDS:
                for sd in seeds(dry):
                    specs += [dict(experiment="R6", set=st, signal=g, cond=c, seed=sd, L=Lw, valpreds=True, common_lens=dsg["main"]) for Lw in dsg["main"]]
                    specs += [dict(experiment="R6", set=st, signal=g, cond=c, seed=sd, L=Lw, valpreds=True) for Lw in dsg["secondary"]]
    import r_train
    def proto(s): return r_train.PROTO[s["set"]] + f"_L{s['L']}" + (f"_common{max(s['common_lens'])}" if s.get("common_lens") else "")
    def tag(s): return f"r6_{proto(s)}_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    S.run("R6 train", [(tag(s), [str(HERE / "r_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
          done=lambda c: (not dry) and N.run_done("R6", proto(m[c[0]]), f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))
    S.boot("R6 bootstrap", ["R6"], RD / "r6_bootstrap.csv", dry)
    if not dry: S.run("R6 summary", [S._cmd("r6_summary", "r6.py", ["summary"], dry, dryflag=False)], dry, par=1)


# ── R7: extraction failures and exclusions ────────────────────────────────────

def stage_R7(dry):
    if dry: return
    S.run("R7 failures table", [S._cmd("r7", "r7.py", [], dry, dryflag=False)], dry, par=1)


# ── R8: synthetic pulse injection / cardiac-band removal ──────────────────────

def stage_R8(dry):
    import night_lib as N
    sfx = "_dry" if dry else ""
    S.run("R8 FF++ models", [S._cmd(f"r8_models_{g}", "r8.py", ["models", "--signal", g], dry) for g in ("chrom", "bg_chrom", "rppg")], dry,
          done=lambda c: all((N.MODELS_DIR / f"R8_ff_{c[0].split('r8_models_')[1].removesuffix('_dry')}_s{sd}{sfx}.pt").exists() for sd in seeds(dry)))
    S.run("R8 eval", [S._cmd("r8_eval", "r8.py", ["eval"], dry)], dry, par=1)


# ── R9: standard frame detectors on the strict identity-disjoint protocol ─────

def stage_R9(dry):
    import night_lib as N
    sfx = "_dry" if dry else ""
    cmds, m = [], {}
    for sub in ("all22", "tf"):
        for sd in seeds(dry):
            for model in ("xception_only", "clip_only"):
                t = f"r9_deep_{model}_{sub}_{sd}{sfx}"; m[t] = (model, sub, sd)
                cmds.append((t, [str(HERE / "r9.py"), "deep", "--spec", json.dumps(dict(model=model, subset=sub, seed=sd))] + (["--dry"] if dry else [])))
            for g in ("chrom", "rppg"):
                t = f"r9_trace_{g}_{sub}_{sd}{sfx}"; m[t] = (f"resnet1d_{g}", sub, sd)
                cmds.append((t, [str(HERE / "r9.py"), "trace", "--spec", json.dumps(dict(signal=g, subset=sub, seed=sd))] + (["--dry"] if dry else [])))
    S.run("R9 train", cmds, dry, done=lambda c: (not dry) and N.run_done("R9", f"strict_{m[c[0]][1]}", m[c[0]][0], m[c[0]][2]))
    S.run("R9 report", [S._cmd("r9_report", "r9.py", ["report"], dry)], dry, par=1)


# ── R10 (optional): DeepFakesON-Phys with BlazeFace 1.5x crops ────────────────

def stage_R10(dry):
    S.run("R10 score", S.shards("r10_score", "r10.py", ["score"], dry), dry)
    S.run("R10 report", [S._cmd("r10_report", "r10.py", ["report"], dry)], dry, par=1)


# ── R11: PAPER_NUMBERS.md ─────────────────────────────────────────────────────

def stage_R11(dry):
    if dry: return
    S.run("R11 PAPER_NUMBERS", [S._cmd("r11", "r11.py", [], dry, dryflag=False)], dry, par=1)


_orig_R8 = stage_R8


def stage_R8(dry):           # + R1 follow-up: FF++ window-position vs training-composition diagnostic
    _orig_R8(dry)
    S.run("R8 FF++ window diagnostic", [S._cmd("r8_windiag", "r8.py", ["windiag"], dry)], dry, par=1)
