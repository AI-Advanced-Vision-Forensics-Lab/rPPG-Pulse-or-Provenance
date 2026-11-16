#!/usr/bin/env python3
"""
u10.py — U10: paired 95% bootstrap CIs for the O1 overlap-removal effects on the matched cache (T5 O1 runs, saved per-video
predictions, T/root/C/raw/O1). For each protocol (gfeval, indata) and model (clip_only, xception_only, rppg_dct):
  same-label removed − size-matched random removal  (O1 same vs rand_same)
  cross-label removed − size-matched random removal (O1 cross vs rand_cross)
Statistic: seed-mean of the mean-over-methods AUC (each method's test fakes vs all test reals), difference A − B.
Bootstrap: 1,000 resamples of test VIDEOS — fakes resampled within method, reals resampled once and shared across methods — with
the SAME resampled videos used for both conditions (both conditions are scored on the identical official test set); RandomState(2027).
→ U/u10_o1_paired.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fglib as L
import r_eval as E

RAW = L.FG / "T" / "root" / "C" / "raw" / "O1"; UD = L.FG / "U"


def stat(g, rk, fk):
    """seed-mean of mean-over-methods AUC on resampled reals rk and fakes fk[method] (arrays of keys, with repeats)."""
    vals = []
    for s in E.seeds_of(next(iter(g.values()))):
        per = []
        for m, P in g.items():
            p = P.set_index("key")[s]
            y = np.r_[np.zeros(len(rk)), np.ones(len(fk[m]))]; sc = np.r_[p.loc[rk].values, p.loc[fk[m]].values]
            per.append(roc_auc_score(y, sc))
        vals.append(np.mean(per))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    B = 50 if a.dry else 1000; out = []
    for proto in ("gfeval", "indata"):
        for model in ("clip_only", "xception_only", "rppg_dct"):
            for cond, ctrl in (("same", "rand_same"), ("cross", "rand_cross")):
                GA = E.load_dir(RAW / f"{proto}_{cond}" / model); GB = E.load_dir(RAW / f"{proto}_{ctrl}" / model)
                if not GA or not GB: continue
                ms = sorted(set(GA) & set(GB)); GA = {m: GA[m] for m in ms}; GB = {m: GB[m] for m in ms}
                reals = sorted(set.intersection(*[set(P.key[P.label == 0]) for P in list(GA.values()) + list(GB.values())]))
                fakes = {m: sorted(set(GA[m].key[GA[m].label == 1]) & set(GB[m].key[GB[m].label == 1])) for m in ms}
                rk0 = np.array(reals); fk0 = {m: np.array(v) for m, v in fakes.items()}
                a_, b_ = stat(GA, rk0, fk0), stat(GB, rk0, fk0)
                rs = np.random.RandomState(2027); diffs = []
                for _ in range(B):
                    rk = rk0[rs.randint(0, len(rk0), len(rk0))]; fk = {m: v[rs.randint(0, len(v), len(v))] for m, v in fk0.items()}
                    diffs.append(stat(GA, rk, fk) - stat(GB, rk, fk))
                out.append(dict(protocol=proto, model=model, removal=cond, control=ctrl, auc_removed=a_, auc_random=b_, diff=a_ - b_,
                                diff_ci_lo=np.percentile(diffs, 2.5), diff_ci_hi=np.percentile(diffs, 97.5), n_methods=len(ms), n_real=len(reals),
                                n_fake=int(sum(len(v) for v in fakes.values())), n_seeds=len(E.seeds_of(next(iter(GA.values()))))))
                print(out[-1], flush=True)
    d = pd.DataFrame(out); UD.mkdir(parents=True, exist_ok=True); L.write_csv_atomic(UD / f"u10_o1_paired{'_dry' if a.dry else ''}.csv", d)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
