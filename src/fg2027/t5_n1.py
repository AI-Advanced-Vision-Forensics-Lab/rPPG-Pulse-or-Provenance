#!/usr/bin/env python3
"""
t5_n1.py — T5 N1: 95% bootstrap CIs for every matched-cache cell from the SAVED per-video predictions (n_runone .preds.csv),
for E2 (random_split, lomo_loose, lomo_loose_clean, lomo_strict; LOMO = one group per held-out method), S0 / E1 (iddisj_* , gfeval*,
xdata*) and N3 (iddisj_strict, fixed 30 epochs). Per cell (experiment × protocol × model): mean over methods of the per-method AUC,
seed mean ± sd, 1,000-resample video-level CI (r_eval.video_boot: resample videos within method × class, reals shared) and the
identity-cluster CI (r_eval.cluster_boot), plus imbalance metrics (r_eval.metrics). Reads T/root/raw → T/t5_n1_bootstrap.csv
"""

import sys
from multiprocessing import Pool

sys.dont_write_bytecode = True
import pandas as pd

import fglib as L
import r_eval as E

RAW = L.FG / "T" / "root" / "raw"


def cell(args):
    exp, proto, model = args
    d = RAW / exp / proto / model
    try:
        g = E.load_dir(d, lomo=proto.startswith("lomo"))
        if not g: return None
        o = E.metrics(g)[0]
        r = dict(experiment=exp, protocol=proto, model=model, auc_mean=o["auc_mean"], auc_sd=o["auc_sd"], prauc_fake=o["prauc_fake_mean"],
                 prauc_real=o["prauc_real_mean"], eer=o["eer_mean"], n_methods=o["n_methods"], n_seeds=o["n_seeds"], n_real=o["n_real"], n_fake_total=o["n_fake_total"])
        r.update(E.video_boot(g, B=1000)); r.update(E.cluster_boot(g, B=1000))
        return r
    except Exception as e:
        return dict(experiment=exp, protocol=proto, model=model, error=f"{type(e).__name__}: {e}")


def main():
    jobs = [(e.name, p.name, m.name) for e in sorted(RAW.glob("*")) if e.is_dir() for p in sorted(e.glob("*")) for m in sorted(p.glob("*"))
            if list(m.glob("s*.preds.csv"))]
    with Pool(4) as pool: rows = [r for r in pool.map(cell, jobs) if r]
    d = pd.DataFrame(rows); L.write_csv_atomic(L.FG / "T" / "t5_n1_bootstrap.csv", d)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
