#!/usr/bin/env python3
"""
r2_p2.py — R2 part 2: the P2 source test for POS traces (matched sampling, one window = frames 0–159 per video).
Families (as P2): tf = trained on the TF C2 sample (native, identity split, train identities); cdf = trained on Celeb-DF++ all
categories (TF native + FS/FR F2, strict split; Celeb-real de-duplicated by key). Models: POS from face, background, full frame;
1D ResNet, fixed 30 epochs, 5 seeds. Threshold = EER of the model's own test set (test identities). Scored without retraining:
Celeb-real test videos, YouTube-real (all 300, no identity label), FF++ real (official test split).
Run → R/r2_p2/<family>_<signal>_s<seed>.csv ; aggregate → R/r2_p2_summary.csv
(fraction of each real set called fake; AUC Celeb-real test vs other real set, seed mean ± sd, 1,000-resample CI)
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import fglib as L
import night_lib as N
import r_lib as R

OD = R.RD / "r2_p2"


def arr(rows):
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
            np.array([r[3] for r in rows]), np.stack([r[4] for r in rows]).astype(np.float32))


def cmd_run(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    fam, sig, sd = spec["family"], spec["signal"], spec["seed"]
    nat = R.rows("native", sig, "plain")
    if fam == "tf":
        src = nat
    else:
        fs = R.rows("f_native", sig, "plain"); seen = {r[0] for r in nat if r[1] == "real"}
        src = nat + [r for r in fs if not (r[1] == "real" and r[0] in seen)]
    k, kd, me, sp, X = arr(src)
    tr, te = sp == "train", sp == "test"
    m = N.train_resnet(X[tr], (kd[tr] == "fake").astype(np.float32), sd, epochs=1 if a.dry else 30)
    own = N.video_table(k[te], kd[te], me[te], N.predict_resnet(m, X[te])).assign(set="own_test")
    out = [own, own[own.kind == "real"].assign(set="Celeb-real-test")]
    yt = R.rows("yt_native", sig, "plain", vs=R.video_set("yt_native", need_rf=False))
    ff = [r for r in R.rows("g_native", sig, "plain") if r[1] == "real" and r[3] == "test"]
    for name, rr in (("YouTube-real", yt), ("FF++-real", ff)):
        if not rr: continue
        kk, _, _, _, XX = arr(rr)
        out.append(pd.DataFrame(dict(key=kk, prob=N.predict_resnet(m, XX), kind="real", method=name, label=0, set=name)))
    d = pd.concat(out, ignore_index=True)
    OD.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(OD / f"{fam}_{sig}_s{sd}{'_dry' if a.dry else ''}.csv", d)
    print("OK", spec, d.groupby("set").size().to_dict())


def cmd_aggregate(a):
    rows, aucs = [], {}
    for f in sorted(OD.glob("*_s*.csv")):
        if f.name.endswith("_dry.csv"): continue
        fam, rest = f.stem.split("_", 1); sig, sd = rest.rsplit("_s", 1)
        d = pd.read_csv(f); own = d[d.set == "own_test"]; thr = N.eer_threshold(own.label.values, own.prob.values)
        r = dict(family=fam, signal=sig, seed=int(sd), own_test_auc=roc_auc_score(own.label, own.prob))
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            x = d[d.set == s]; r[f"frac_fake_{s}"] = float((x.prob >= thr).mean()) if len(x) else np.nan; r[f"n_{s}"] = len(x)
        rows.append(r)
        for other in ("YouTube-real", "FF++-real"):
            x = pd.concat([d[d.set == "Celeb-real-test"].assign(y=0), d[d.set == other].assign(y=1)])
            if x.y.nunique() == 2: aucs.setdefault((fam, sig, other), []).append(x.set_index("key")[["y", "prob"]])
    S = pd.DataFrame(rows)
    out = []
    for (fam, sig), g in S.groupby(["family", "signal"]):
        res = dict(family=fam, signal=sig, n_seeds=len(g), own_test_auc=g.own_test_auc.mean())
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            res[f"frac_fake_{s}"] = g[f"frac_fake_{s}"].mean(); res[f"frac_fake_{s}_sd"] = g[f"frac_fake_{s}"].std(ddof=0); res[f"n_{s}"] = int(g[f"n_{s}"].iloc[0])
        for other in ("YouTube-real", "FF++-real"):
            per = aucs.get((fam, sig, other), [])
            if not per: continue
            base = per[0][["y"]]; P_ = np.stack([p.loc[base.index, "prob"].values for p in per]); yv = base.y.values
            pts = [roc_auc_score(yv, P_[i]) for i in range(len(P_))]
            rs = np.random.RandomState(2027); i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]; bs = []
            for _ in range(1000):
                ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]); bs.append(np.mean([roc_auc_score(yv[ix], P_[i][ix]) for i in range(len(P_))]))
            res[f"auc_celeb_vs_{other}"] = float(np.mean(pts)); res[f"auc_celeb_vs_{other}_sd"] = float(np.std(pts))
            res[f"auc_celeb_vs_{other}_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        out.append(res)
    O = pd.DataFrame(out)
    L.write_csv_atomic(R.RD / "r2_p2_summary.csv", O); L.write_csv_atomic(R.RD / "r2_p2_per_seed.csv", S)
    print(O.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
