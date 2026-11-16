"""
s_stages.py — stage S (matched temporal sampling follow-up to R1) for s_pipeline.py (re-imported before every stage).
Same machinery as rev_stages (night_stages helpers: <= 4 processes, retry once then failures.log, dry run first, bootstrap, upload).
Every run uses R1's matched sampling: one window per video (frames 0-159), videos < 160 native frames excluded.
"""

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import night_stages as S
import pipeline as P
import fglib as L

HERE = Path(__file__).resolve().parent
FG = L.FG; RD = FG / "R"; SD = FG / "S"
CONDS = ("plain", "shuf", "bandlow", "bandcard", "bandhigh12")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def _run(name, cmds, dry, **kw):
    """night_stages.run, but any command that failed twice makes the whole stage fail (dry: no real run; real: no upload)."""
    failed = S.run(name, cmds, dry, **kw)
    if failed: raise RuntimeError(f"{name}{' [dry]' if dry else ''}: {len(failed)} command(s) failed twice: {failed}")


def _boot(name, exps, out, dry):
    failed = S.boot(name, exps, out, dry)
    if failed: raise RuntimeError(f"{name}{' [dry]' if dry else ''}: bootstrap failed")


def stage_S1(dry):
    """FF++ window position vs training composition (r8.py windiag on the G3-equivalent R8 models)."""
    import night_lib as N
    sfx = "_dry" if dry else ""
    if not all((N.MODELS_DIR / f"R8_ff_{g}_s{sd}{sfx}.pt").exists() for g in ("chrom", "bg_chrom", "rppg") for sd in seeds(dry)):
        _run("S1 G3-equivalent models", [S._cmd(f"s1_models_{g}", "r8.py", ["models", "--signal", g], dry) for g in ("chrom", "bg_chrom", "rppg")], dry)
    out = RD / f"r8_ff_window_diag{sfx}.csv"
    _run("S1 window diagnostic", [S._cmd("s1_windiag", "r8.py", ["windiag"], dry)], dry, par=1, done=lambda c: (not dry) and out.exists())


def stage_S2(dry):
    SD.mkdir(parents=True, exist_ok=True)
    for st in ("native", "f_native", "yt_native", "g_native"):
        _run(f"S2 window-0 CLIP {st}", S.shards(f"s_clip_{st}", "s_clip.py", ["--set", st], dry), dry)
    specs = [dict(family=f, model=m, seed=sd) for f in ("tf", "cdf") for m in ("chrom", "bg_chrom", "green", "clip_only") for sd in seeds(dry)]
    def tag(s): return f"s2_{s['family']}_{s['model']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("S2 train+score", [(tag(s), [str(HERE / "s2.py"), "run", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry, par=3,
          done=lambda c: (not dry) and (SD / "s2" / f"{m[c[0]]['family']}_{m[c[0]]['model']}_s{m[c[0]]['seed']}.csv").exists())
    _run("S2 aggregate", [S._cmd("s2_agg", "s2.py", ["aggregate"], dry)], dry, par=1)


def stage_S3(dry):
    import night_lib as N
    specs = [dict(control=c, signal=g, seed=sd) for c in "abc" for g in ("chrom", "bg_chrom", "green", "rppg", "clip") for sd in seeds(dry)]
    def name(s): return "clip_only" if s["signal"] == "clip" else f"resnet1d_{s['signal']}"
    def tag(s): return f"s3_{s['control']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("S3 train", [(tag(s), [str(HERE / "s3.py"), "run", "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry, par=3,
          done=lambda c: (not dry) and N.run_done("S3", f"negctl_{m[c[0]]['control']}", name(m[c[0]]), m[c[0]]["seed"]))
    out = SD / "s3_label_permutations.csv"
    _run("S3 20-draw label null", [S._cmd("s3_perm", "s3.py", ["perm"], dry)], dry, par=1, done=lambda c: (not dry) and out.exists())
    _boot("S3 bootstrap", ["S3"], SD / "s3_bootstrap.csv", dry)


def stage_S4(dry):
    import night_lib as N
    import r_train
    specs = [dict(experiment="S4G", set="g_native", signal="bg_green", cond=c, seed=sd) for c in CONDS for sd in seeds(dry)]
    specs += [dict(experiment="S4K1", set=st, signal=g, cond="plain", seed=sd) for st in ("f_native:FS", "g_native") for g in ("chrom_resid", "green_resid") for sd in seeds(dry)]
    specs += [dict(experiment="S4P1", set=st, signal="ff_green", cond=c, seed=sd) for st in ("f_native:FS", "g_native") for c in CONDS for sd in seeds(dry)]
    def proto(s): return r_train.PROTO[s["set"]]
    def tag(s): return f"{s['experiment'].lower()}_{proto(s)}_{s['signal']}_{s['cond']}_{s['seed']}" + ("_dry" if dry else "")
    m = {tag(s): s for s in specs}
    _run("S4 G3/K1/P1 train", [(tag(s), [str(HERE / "r_train.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in specs], dry,
          done=lambda c: (not dry) and N.run_done(m[c[0]]["experiment"], proto(m[c[0]]), f"resnet1d_{m[c[0]]['signal']}_{m[c[0]]['cond']}", m[c[0]]["seed"]))
    js = [dict(source=s_, signal=g, seed=sd) for s_ in ("tf", "cdf", "ff") for g in ("chrom", "bg_chrom", "green") for sd in seeds(dry)]
    last = {"tf": "ff", "cdf": "ff", "ff": "fr"}
    def jtag(s): return f"s4j3_{s['source']}_{s['signal']}_{s['seed']}" + ("_dry" if dry else "")
    jm = {jtag(s): s for s in js}
    _run("S4 J3 transfer", [(jtag(s), [str(HERE / "s4_j3.py"), "--spec", json.dumps(s)] + (["--dry"] if dry else [])) for s in js], dry, par=3,
          done=lambda c: (not dry) and N.run_done("S4J3", f"{jm[c[0]]['source']}_to_{last[jm[c[0]]['source']]}", f"resnet1d_{jm[c[0]]['signal']}", jm[c[0]]["seed"]))
    if not dry: P.decision("S4: H3 not re-run under matched sampling; marked SUPERSEDED in PAPER_NUMBERS. G3 per method under matched sampling = R1 FF++ runs (chrom, bg_chrom, ff_chrom, green, rppg x plain/shuf/bands) + S4G bg_green; P1 full-frame CHROM for FS/FF++ = R1 ff_chrom rows + S4P1 ff_green.")
    _boot("S4 bootstrap", ["S4G", "S4K1", "S4P1", "S4J3"], SD / "s4_bootstrap.csv", dry)


def stage_S5(dry):
    import night_lib as N
    sfx = "_dry" if dry else ""
    _run("S5 matched FF++ models", [S._cmd(f"s5_models_{g}", "s5.py", ["models", "--signal", g], dry) for g in ("chrom", "bg_chrom", "rppg")], dry,
          done=lambda c: (not dry) and all((N.MODELS_DIR / f"S5_ff_{c[0].split('s5_models_')[1].removesuffix('_dry')}_s{sd}{sfx}.pt").exists() for sd in seeds(dry)))
    _run("S5 injection eval", [S._cmd("s5_eval", "s5.py", ["eval"], dry)], dry, par=1)
