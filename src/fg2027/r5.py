#!/usr/bin/env python3
"""
r5.py — R5: identity-level uncertainty for the headline results.
For each headline group (plain-condition models of C1, D7, H1, P1, R1, R2; E2 / E1 / S0 cells re-created in N1, N3 and
R3E; P2 own test), two 95% bootstrap CIs of the seed-mean overall AUC (mean over methods), 1,000 replicates each:
  video   resample videos within method × class (reals shared across methods) — the CI used throughout the paper
  cluster resample test identities (r_eval.cluster_of: Celeb-DF celebrity id; FF++ first video id of the stem) with all their
          videos, the same draw for every method
→ R/r5_cluster_bootstrap.csv (with n identities / clusters and the CI width ratio)
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import fglib as L
import r3
import r_eval as E

RD = L.FG / "R"


def headline(model, exp):
    if exp in ("C1", "D7", "H1"): return "_band" not in model and "_shuf" not in model and "_notch" not in model
    if exp in ("P1", "R1", "R2"): return model.endswith("_plain")
    return True


def one(item):
    exp, proto, model, src = item
    try:
        g = r3.load(src)
        if not g: return None
        o, _ = E.metrics(g)
        r = dict(experiment=exp, protocol=proto, model=model, auc_mean=o["auc_mean"], auc_sd=o["auc_sd"], n_methods=o["n_methods"], n_seeds=o["n_seeds"])
        r.update(E.video_boot(g, B=1000 if not DRY else 30)); r.update(E.cluster_boot(g, B=1000 if not DRY else 30))
        r["width_ratio_cluster_over_video"] = (r["cluster_ci_hi"] - r["cluster_ci_lo"]) / max(r["video_ci_hi"] - r["video_ci_lo"], 1e-9)
        return r
    except Exception as e:
        return dict(experiment=exp, protocol=proto, model=model, error=f"{type(e).__name__}: {e}")


DRY = False


def main():
    global DRY
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); DRY = a.dry
    import multiprocessing as mp
    gs = [g for g in r3.groups() if headline(g[2], g[0])]
    if a.dry: gs = gs[:4]
    with mp.get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(one, gs, chunksize=1) if r]
    d = pd.DataFrame(res)
    L.write_csv_atomic(RD / f"r5_cluster_bootstrap{'_dry' if a.dry else ''}.csv", d)
    print(len(d), "groups"); print(d.drop(columns=[c for c in d.columns if c in ("error",)], errors="ignore").round(3).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
