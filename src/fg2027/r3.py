#!/usr/bin/env python3
"""
r3.py — R3 imbalance metrics (and the group list shared with R5).

Groups with saved per-video predictions: C/raw/{C1, D7, H1, P1, R1, R2}; raw/N1 (E2 random split; E1/S0 identity-disjoint
strict, re-created with predictions); raw/N3 (identity-disjoint strict, fixed epochs); raw/R3E (E1 GF-eval clip_only and
clip_rppg_dct, 10 seeds, and E2 LOMO strict for the three models, 5 seeds × 22 held-out methods — re-created here with
predictions by n_runone.py, run_one.py unchanged, checked against the stored AUCs); P2 own-test predictions (P/p2).
E2 LOMO loose / loose-clean: no predictions were saved and they were not re-created (660 runs); reported as not computable.
check    re-created R3E runs vs stored E1/E2 per-method AUCs → R/r3_recreate_check.csv
metrics  r_eval.metrics + r_eval.balanced per group (4 processes) → R/r3_metrics.csv (one row per group)
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import fglib as L
import r_eval as E

FG = L.FG
RD = FG / "R"


def groups():
    out = []
    for exp in ("C1", "D7", "H1", "P1", "R1", "R2"):
        for d in sorted((FG / "C" / "raw" / exp).glob("*/*")):
            if d.is_dir(): out.append((exp, d.parent.name, d.name, d))
    for exp, protos in (("N1", ("random_split", "iddisj_strict")), ("N3", ("iddisj_strict",)), ("R3E", ("gfeval", "lomo_strict"))):
        for p in protos:
            for d in sorted((FG / "raw" / exp / p).glob("*")):
                if d.is_dir(): out.append((exp, p, d.name, d))
    for fam in ("tf", "cdf"):
        for mo in ("chrom", "bg_chrom", "green", "clip_only"):
            out.append(("P2", f"{fam}_own_test", mo, ("p2", fam, mo)))
    return out


def load(src):
    if isinstance(src, tuple):
        _, fam, mo = src; per = {}
        for f in sorted((FG / "P" / "p2").glob(f"{fam}_{mo}_s*.csv")):
            if f.name.endswith("_dry.csv"): continue
            d = pd.read_csv(f); d = d[d.set == "own_test"]; per[f"s{f.stem.rsplit('_s', 1)[1]}"] = d
        if not per: return None
        g = {}
        any_ = next(iter(per.values()))
        for m in sorted(set(any_[any_.label == 1].method)):
            P = None
            for s, d in per.items():
                x = d[(d.method == m) | (d.label == 0)][["key", "label", "prob"]].drop_duplicates("key").rename(columns={"prob": s})
                P = x if P is None else P.merge(x, on=["key", "label"])
            g[m] = P
        return g
    return E.load_dir(src)


def one(item):
    exp, proto, model, src = item
    try:
        g = load(src)
        if not g: return None
        o, _ = E.metrics(g); o.update(E.balanced(g))
        return dict(experiment=exp, protocol=proto, model=model, **o)
    except Exception as e:
        return dict(experiment=exp, protocol=proto, model=model, error=f"{type(e).__name__}: {e}")


def cmd_metrics(a):
    import multiprocessing as mp
    gs = groups()
    if a.dry: gs = gs[:6]
    with mp.get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(one, gs, chunksize=4) if r]
    d = pd.DataFrame(res)
    L.write_csv_atomic(RD / f"r3_metrics{'_dry' if a.dry else ''}.csv", d)
    print(len(d), "groups"); print(d[["experiment", "protocol", "model", "auc_mean", "prauc_fake_mean", "prauc_real_mean", "eer_mean", "f1_mean", "bal_auc_mean"]].head(12).round(3).to_string(index=False))


def cmd_check(a):
    rows = []
    for proto, src in (("gfeval", "E1"), ("lomo_strict", "E2")):
        for d in sorted((FG / "raw" / "R3E" / proto).glob("*")):
            for f in sorted(d.glob("s*.csv")):
                if f.name.count(".") > 1: continue
                s = FG / "raw" / src / proto / d.name / f.name
                if not s.exists(): continue
                n, o = pd.read_csv(f), pd.read_csv(s)
                m = n.merge(o[["method", "auc"]], on="method", suffixes=("_new", "_stored"))
                rows.append(dict(protocol=proto, model=d.name, run=f.stem, n=len(m), max_abs_diff=float((m.auc_new - m.auc_stored).abs().max())))
    c = pd.DataFrame(rows)
    L.write_csv_atomic(RD / "r3_recreate_check.csv", c)
    print(c.groupby(["protocol", "model"]).max_abs_diff.max().to_string() if len(c) else "nothing to check")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); RD.mkdir(parents=True, exist_ok=True)
    {"metrics": cmd_metrics, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
