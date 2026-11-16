#!/usr/bin/env python3
"""
j5.py — J5: training-free score. Per 160-frame window, fraction of (DC-excluded) power in [4, 12) Hz as D7 bandhigh12 (upper edge capped at
Nyquist) of the face CHROM and background CHROM traces; per-video mean; AUC with higher = fake. Also the C3c smoothness
scalar (mean |x[t+1]−x[t]| of the z-scored face CHROM window), higher = fake as in C3c.
No training is involved, so ALL videos of each sample are scored (not only test identities).
fs: fps30/res_norm 30; fps25/res25/fps25_crf* 25; otherwise the file's fps.
Per (set, category): per-method AUC (method fakes vs all reals of the set) and overall (mean over methods), 95% bootstrap CI
(1,000 video resamples stratified by class and method, reals shared).
Usage: j5.py SET[:CATEGORY] ...  (e.g. native fps25 res_norm res25 f_native:FS f_native:FR g_native)  → J/j5_<tag>.csv
"""

import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import c_stats as CS
import fglib as L
import night_lib as N

J = L.FG / "J"


def meta(set_name):
    if set_name == "f_native":
        s = pd.read_csv(L.FG / "F" / "f_sample.csv"); return {k: (m, c) for k, m, c in zip(s.key, s.method, s.category)}
    if set_name == "g_native":
        s = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}); return {k: (m, "FF") for k, m in zip(s.key, s.method)}
    s = pd.read_csv(C.CX / "c2b_sample.csv"); return {k: (m, "TF") for k, m in zip(s.key, s.method)}


def video_scores(set_name, category=None, dry=False):
    mt = meta(set_name)
    rows = []
    files = sorted((C.CX / "extract" / set_name).glob("*.npz"))
    for p in files:
        z = np.load(p)
        if str(z["status"]) != "ok" or len(z["windows"]) == 0: continue
        key, kind = str(z["key"]), str(z["kind"])
        if key not in mt: continue
        method, cat = mt[key]
        if category and kind == "fake" and cat != category: continue
        fs = N.fs_of(set_name, float(z["fps"]))
        hi = min(12.0, fs / 2)
        r = dict(key=key, method=method if kind == "fake" else "real", label=int(kind == "fake"))
        for sig in ("chrom", "bg_chrom"):
            r[f"{sig}_4_12"] = float(np.mean([N.band_fraction(x.astype(np.float64), fs, 4.0, hi) for x in z[sig]]))
        r["smoothness"] = float(np.mean([np.abs(np.diff((x - x.mean()) / (x.std() + 1e-6))).mean() for x in z["chrom"]]))
        rows.append(r)
    return pd.DataFrame(rows)


def score(v, set_tag, B):
    out = []
    rs = np.random.RandomState(2027); reps = [CS.boot_idx(v, rs) for _ in range(B)]
    for f in ("chrom_4_12", "bg_chrom_4_12", "smoothness"):
        pm = CS.per_method_auc(v, f)
        bs = pd.DataFrame([CS.per_method_auc(v.iloc[ix].reset_index(drop=True), f) for ix in reps])
        for m in list(pm) + ["overall"]:
            point = np.nanmean(list(pm.values())) if m == "overall" else pm[m]
            dist = bs.mean(1) if m == "overall" else bs[m]
            out.append(dict(set=set_tag, feature=f, method=m, auc=point, ci_lo=float(np.nanpercentile(dist, 2.5)),
                            ci_hi=float(np.nanpercentile(dist, 97.5)),
                            n_fake=int((v.label == 1).sum() if m == "overall" else (v.method == m).sum()), n_real=int((v.label == 0).sum())))
    return out


def main(args, dry):
    J.mkdir(parents=True, exist_ok=True)
    out = []
    for a in args:
        s, cat = (a.split(":") + [None])[:2]
        v = video_scores(s, cat, dry)
        if dry: v = pd.concat([v[v.label == 0].head(20), v[v.label == 1].groupby("method").head(5)]).reset_index(drop=True)
        if v.empty or v.label.nunique() < 2: print("skip", a); continue
        out += score(v, a, 50 if dry else 1000)
    tag = "_".join(x.replace(":", "-") for x in args) + ("_dry" if dry else "")
    d = pd.DataFrame(out)
    L.write_csv_atomic(J / f"j5_{tag}.csv", d)
    print(d[d.method == "overall"].round(3).to_string(index=False))


if __name__ == "__main__":
    main([x for x in sys.argv[1:] if x != "--dry"], "--dry" in sys.argv)
