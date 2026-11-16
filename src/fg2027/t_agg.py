#!/usr/bin/env python3
"""t_agg.py — aggregate matched-cache runs (run via t_root.py, so inputs/outputs are T/root/): <exp>_results.csv / <exp>_counts.csv
as pipeline.aggregate does, but excluding n_runone's per-video .preds.csv files (pipeline.aggregate would sweep them in), and E4
via pipeline.e4_aggregate (e4_drop_one.csv / e4_weights.csv).   Usage: t_root.py t_agg.py EXP [EXP …] [--e4]"""
import sys
sys.dont_write_bytecode = True
import pandas as pd
import fglib as L
import pipeline as P

if __name__ == "__main__":
    for exp in [a for a in sys.argv[1:] if not a.startswith("--")]:
        d = P.RAW / exp
        res = sorted(p for p in d.rglob("s*.csv") if not p.name.endswith((".counts.csv", ".preds.csv", ".valpreds.csv")))
        cnt = sorted(d.rglob("s*.counts.csv"))
        if res: L.write_csv_atomic(P.FG / f"{exp}_results.csv", pd.concat([pd.read_csv(p) for p in res]))
        if cnt: L.write_csv_atomic(P.FG / f"{exp}_counts.csv", pd.concat([pd.read_csv(p) for p in cnt]))
        print("aggregated", exp, len(res), "runs")
    if "--e4" in sys.argv:
        print("E4", P.e4_aggregate())
