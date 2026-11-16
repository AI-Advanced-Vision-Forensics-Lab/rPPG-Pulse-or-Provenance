#!/usr/bin/env python3
"""
v4b_boot.py — Table VI GF-eval rows (matched feature cache, E1 GF-eval protocol, 10 seeds) assembled from one setup:
  rPPG+DCT  bootstrapped here from V/root/raw/V4/<protocol>/rppg_dct (r_eval.metrics + r_eval.video_boot, B = 1,000, RandomState 2027)
  CLIP-only, CLIP+rPPG+DCT  the rows of T/t5_n1_bootstrap.csv (experiment E1) — computed with the identical function, seed and inputs
            (T/root/raw/E1/<protocol>/<model>), so recomputing them reproduces the same numbers.
Usage: v4b_boot.py one <protocol>  (writes V/v4_rppg_dct_<protocol>.json) | v4b_boot.py table  → V/v4_gfeval_table6.csv
"""
import json, sys
sys.dont_write_bytecode = True
import pandas as pd
import fglib as L
import r_eval as E

V = L.FG / "V"
if sys.argv[1] == "one":
    p = sys.argv[2]; d = V / "root" / "raw" / "V4" / p / "rppg_dct"; g = E.load_dir(d); mt = E.metrics(g)[0]; ci = E.video_boot(g, B=1000)
    r = dict(protocol=p, model="rppg_dct", auc_mean=mt["auc_mean"], auc_sd=mt["auc_sd"], ci_lo=ci["video_ci_lo"], ci_hi=ci["video_ci_hi"], n_methods=mt["n_methods"],
             n_seeds=mt["n_seeds"], n_test_real=mt["n_real"], n_test_fake=mt["n_fake_total"], source=str(d.relative_to(L.FG)))
    (V / f"v4_rppg_dct_{p}.json").write_text(json.dumps(r, indent=1)); print(r)
else:
    n = pd.read_csv(L.FG / "T" / "t5_n1_bootstrap.csv"); rows = []
    for p in ("gfeval", "gfeval_clean"):
        for m in ("clip_only", "clip_rppg_dct"):
            x = n[(n.experiment == "E1") & (n.protocol == p) & (n.model == m)].iloc[0]
            rows.append(dict(protocol=p, model=m, auc_mean=x.auc_mean, auc_sd=x.auc_sd, ci_lo=x.video_ci_lo, ci_hi=x.video_ci_hi, n_methods=x.n_methods,
                             n_seeds=x.n_seeds, n_test_real=x.n_real, n_test_fake=x.n_fake_total, source=f"T/t5_n1_bootstrap.csv (E1 {p} {m})"))
        rows.append(json.loads((V / f"v4_rppg_dct_{p}.json").read_text()))
    D = pd.DataFrame(rows); L.write_csv_atomic(V / "v4_gfeval_table6.csv", D); print(D.round(4).to_string(index=False))
