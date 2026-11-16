#!/usr/bin/env python3
"""
c_stats.py — C3c/C3d single-feature AUCs and C5 bootstrap confidence intervals.

--scalars SET   (C3c, C3d) per-window scalars, averaged per video, test identities only:
     smoothness   mean |x[t+1]-x[t]| of the z-scored CHROM window
     hf_power     fraction of CHROM power (DC excluded) above 4 Hz, frequency axis from the video's
                  fps (native: the file's fps; fps30 variant: 30) and 160 samples
     R/G/B_mean   mean over the window of the per-frame face-crop mean
     R/G/B_tstd   temporal std of the per-frame face-crop mean
     R/G/B_sstd   within-crop (spatial) pixel std, averaged over frames
   AUC with fake = positive (AUC < 0.5 means lower values on fakes; |AUC-0.5| is the separation);
   per method (method fakes vs all test reals) and overall (mean of the 7 methods), plus a 95%
   bootstrap CI (1,000 video-level resamples, stratified by class and method; reals resampled once
   per replicate and shared across methods).
--bootstrap     (C5) the same bootstrap for every trained C run: per replicate, each seed's per-method
   AUC on the resampled videos, averaged over seeds; overall = mean over methods.
Outputs: results/fg2027/C/c3_scalars_<set>.csv, C/c5_bootstrap.csv
"""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import c_lib as C
import fglib as L

B = 1000
SUFFIX = ""
RAW = "raw"
EXPS = []
OUT = None


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def boot_idx(vid, rng):
    """vid: DataFrame with method, label. Returns resampled positional indices (reals shared)."""
    idx = []
    for _, g in vid.groupby(["method", "label"]):
        pos = g.index.values
        idx.append(rng.choice(pos, size=len(pos), replace=True))
    return np.concatenate(idx)


def methods_in(v):
    return sorted(set(v.loc[v.label == 1, "method"]), key=lambda x: L.ALL_METHODS.index(x) if x in L.ALL_METHODS else 99)


def per_method_auc(v, score_col):
    reals = v[v.label == 0]
    out = {}
    for m in methods_in(v):
        f = v[v.method == m]
        t = pd.concat([f, reals])
        out[m] = auc(t.label.values, t[score_col].values)
    return out


def scalars(set_name):
    d = C.CX / "extract" / set_name
    rows = []
    for p in sorted(d.glob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok" or len(z["windows"]) == 0: continue
        key, kind = str(z["key"]), str(z["kind"])
        method = key.split("__")[0] if kind == "fake" else "Celeb-real"
        stem = key.split("__")[1] if kind == "fake" else key
        if stem.split("_")[0] not in L.TEST_IDS: continue
        fps = 30.0 if set_name == "fps30" else float(z["fps"])
        freqs = np.fft.rfftfreq(160, d=1.0 / fps)
        sm, hf = [], []
        for x in z["chrom"]:
            x = (x - x.mean()) / (x.std() + 1e-6)
            sm.append(np.abs(np.diff(x)).mean())
            pw = np.abs(np.fft.rfft(x)) ** 2
            pw[0] = 0
            hf.append(pw[freqs > 4.0].sum() / max(pw.sum(), 1e-12))
        r = dict(key=key, method=method, label=int(kind == "fake"), smoothness=float(np.mean(sm)), hf_power=float(np.mean(hf)))
        for nm in ("rgb_mean", "rgb_tstd", "rgb_sstd"):
            a = z[nm].mean(0)
            for c, ch in enumerate("RGB"):
                r[f"{ch}_{nm.split('_')[1]}"] = float(a[c])
        rows.append(r)
    v = pd.DataFrame(rows)
    feats = [c for c in v.columns if c not in ("key", "method", "label")]
    rng = np.random.RandomState(2027)
    reps = [boot_idx(v, rng) for _ in range(B)]
    out = []
    for f in feats:
        pm = per_method_auc(v, f)
        bs = []
        for ix in reps:
            vb = v.iloc[ix].reset_index(drop=True)
            bs.append(per_method_auc(vb, f))
        bsd = pd.DataFrame(bs)
        for m in methods_in(v) + ["overall"]:
            point = np.nanmean(list(pm.values())) if m == "overall" else pm[m]
            dist = bsd.mean(1) if m == "overall" else bsd[m]
            out.append(dict(set=set_name, feature=f, method=m, auc=point, ci_lo=float(np.nanpercentile(dist, 2.5)),
                            ci_hi=float(np.nanpercentile(dist, 97.5)), separation=abs(point - 0.5),
                            n_fake=int((v.label == 1).sum() if m == "overall" else (v.method == m).sum()),
                            n_real=int((v.label == 0).sum())))
    L.write_csv_atomic(C.CX / f"c3_scalars_{set_name}{SUFFIX}.csv", pd.DataFrame(out))
    print(pd.DataFrame(out).query("method=='overall'")[["feature", "auc", "ci_lo", "ci_hi"]].round(4).to_string(index=False))


def _boot_group(item):
    """One (experiment, protocol, model) group; own RandomState(2027) → result independent of order / process."""
    gdir, files, raw = item
    exp, protocol, model = gdir.relative_to(raw).parts
    preds = {f.name.split(".")[0]: pd.read_csv(f) for f in sorted(files)}
    base = next(iter(preds.values()))[["key", "method", "label"]]
    P = np.stack([pr.set_index("key").loc[base.key, "prob"].values for pr in preds.values()])   # seeds x videos
    v = base.copy()
    pt = {}
    for i in range(len(P)):
        v["p"] = P[i]; pt[i] = per_method_auc(v, "p")
    point = pd.DataFrame(pt).T.mean()
    rng = np.random.RandomState(2027)
    bs = []
    for _ in range(B):
        ix = boot_idx(base, rng)
        vb = base.iloc[ix].reset_index(drop=True)
        per_seed = []
        for i in range(len(P)):
            vb["p"] = P[i][ix]; per_seed.append(per_method_auc(vb, "p"))
        bs.append(pd.DataFrame(per_seed).mean())
    bsd = pd.DataFrame(bs)
    seed_overall = pd.DataFrame(pt).T.mean(1)
    out = []
    for m in methods_in(base) + ["overall"]:
        dist = bsd.mean(1) if m == "overall" else bsd[m]
        out.append(dict(experiment=exp, protocol=protocol, model=model, method=m, n_seeds=len(P),
                        auc_mean=float(point.mean() if m == "overall" else point[m]),
                        seed_std=float(seed_overall.std(ddof=0) if m == "overall" else pd.DataFrame(pt).T[m].std(ddof=0)),
                        ci_lo=float(np.nanpercentile(dist, 2.5)), ci_hi=float(np.nanpercentile(dist, 97.5)),
                        n_test_fake=int((base.label == 1).sum() if m == "overall" else (base.method == m).sum()),
                        n_test_real=int((base.label == 0).sum()), source=str(gdir.relative_to(L.DATA))))
    print(f"bootstrap {exp}/{protocol}/{model}: done", flush=True)
    return out


def bootstrap(procs=4):
    """Groups are independent (each seeds its own RNG), so they run in up to `procs` processes; rows are written in the
    same sorted group order as the serial version → identical output."""
    raw = C.CX / RAW
    groups = {}
    for p in raw.rglob("s*.preds.csv"):
        if EXPS and p.relative_to(raw).parts[0] not in EXPS:
            continue
        groups.setdefault(p.parent, []).append(p)
    items = [(g, f, raw) for g, f in sorted(groups.items())]
    if procs > 1 and len(items) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(procs, len(items))) as pool:
            res = pool.map(_boot_group, items, chunksize=1)
    else:
        res = [_boot_group(it) for it in items]
    out = [r for rows in res for r in rows]
    L.write_csv_atomic(OUT or C.CX / f"c5_bootstrap{SUFFIX}.csv", pd.DataFrame(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scalars"); ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--exps", nargs="*", default=[], help="only these experiments (e.g. D3 D5)")
    ap.add_argument("--out", help="output CSV (default C/c5_bootstrap.csv)")
    a = ap.parse_args()
    global B, SUFFIX, RAW, EXPS, OUT
    EXPS = a.exps
    from pathlib import Path as _P
    OUT = _P(a.out) if a.out else None
    if a.dry: B, SUFFIX, RAW = 20, "_dry", "raw_dry"
    if a.scalars: scalars(a.scalars)
    if a.bootstrap: bootstrap()


if __name__ == "__main__":
    main()
