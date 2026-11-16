#!/usr/bin/env python3
"""
u7.py — U7 (no training): descriptive matched-sampling results.
  (a) averaged power spectra of window-0 traces (frames 0–159), real vs fake, face / background / full-frame CHROM, per category:
      TF = R1 TF fps25 matched set (25 fps); FR, FS = R1 F2 matched sets (native fps); FF++ = R1 FF++ matched set (native fps).
      Per video: z-scored trace, |rFFT|², DC removed, normalised to sum 1, interpolated onto 0.1–12.5 Hz (0.1 Hz steps; points above a
      video's Nyquist left empty); mean ± 95% bootstrap band over videos (1,000 resamples) → U/u7_spectra.csv (figure fig_M8_spectra
      drawn by t_figs.py, 0.7–4 Hz shaded)
  (b) per-method AUC table, all 22 Celeb-DF++ methods and the 5 FF++ methods: face / bg / full-frame CHROM and RhythmFormer, plain,
      from the R1 bootstrap (5 seeds, 95% CI). TF methods from R1 TF fps25 (EchoMimic is 24 fps and not in fps25: from R1 TF native,
      marked); FS / FR from R1 F2; FF++ from R1 FF++ → U/u7_per_method.csv
  (c) 4–12 Hz power fraction (capped at each video's Nyquist; DC excluded) per class and category, face / bg / full-frame CHROM,
      per-video mean with 1,000-resample CI → U/u7_high_band.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_train as T
import fglib as L
import r_lib as R

UD = L.FG / "U"; GRID = np.round(np.arange(0.1, 12.5001, 0.1), 2)
CATS = [("TF", "fps25", None), ("FR", "f_native", "FR"), ("FS", "f_native", "FS"), ("FF++", "g_native", None)]
SIGS = [("chrom", "face CHROM"), ("bg_chrom", "background CHROM"), ("ff_chrom", "full-frame CHROM")]


def videos(set_name, cat):
    vs = R.video_set(set_name, 160)
    for k, (p, kind, method, stem, split, c) in vs.items():
        if cat and kind == "fake" and c != cat: continue
        yield k, kind, method, p


def cmd_all(a):
    UD.mkdir(parents=True, exist_ok=True); B = 100 if a.dry else 1000; spec, hb = [], []
    for cat, st, sub in CATS:
        vids = list(videos(st, sub))
        if a.dry: vids = vids[:40] + [v for v in vids if v[1] == "real"][:40]
        for sig, lab in SIGS:
            S = {"real": [], "fake": []}; H = {"real": [], "fake": []}
            for k, kind, method, p in vids:
                z = np.load(p); fs = 25.0 if st == "fps25" else float(z["fps"])
                x = T.zscore(R.trace(z, sig, fs, 160).astype(np.float64))
                P = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / fs); P[0] = 0; P = P / max(P.sum(), 1e-20)
                s = np.interp(GRID, f, P, right=np.nan); S[kind].append(s)
                H[kind].append(P[(f >= 4) & (f <= min(12.0, fs / 2))].sum())
            rs = np.random.RandomState(2027)
            for kind in ("real", "fake"):
                M = np.array(S[kind]); n = len(M)
                if not n: continue
                bs = np.array([np.nanmean(M[rs.randint(0, n, n)], 0) for _ in range(B)])
                for g, mu, lo, hi in zip(GRID, np.nanmean(M, 0), np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)):
                    spec.append(dict(category=cat, signal=lab, cls=kind, freq=g, mean=mu, ci_lo=lo, ci_hi=hi, n=n))
                h = np.array(H[kind]); hbs = [h[rs.randint(0, len(h), len(h))].mean() for _ in range(B)]
                hb.append(dict(category=cat, signal=lab, cls=kind, high_4_12_fraction=h.mean(), ci_lo=np.percentile(hbs, 2.5), ci_hi=np.percentile(hbs, 97.5), n=len(h)))
    sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(UD / f"u7_spectra{sfx}.csv", pd.DataFrame(spec)); L.write_csv_atomic(UD / f"u7_high_band{sfx}.csv", pd.DataFrame(hb))
    # (b) per-method table from the R1 bootstrap
    b = pd.read_csv(L.FG / "R" / "r1_bootstrap.csv"); rows = []
    src = [("tf_fps25", "TF", None), ("tf_native", "TF", "EchoMimic"), ("fs_native", "FS", None), ("fr_native", "FR", None), ("ff_native", "FF++", None)]
    for proto, cat, only in src:
        x = b[(b.protocol == proto) & (b.method != "overall")]
        if only: x = x[x.method == only]
        for m, g in x.groupby("method"):
            r = dict(category=cat, method=m, source=f"R1 {proto}" + (" (EchoMimic is 24 fps: not in fps25)" if only else ""))
            for sig, lab in [("chrom", "face_chrom"), ("bg_chrom", "bg_chrom"), ("ff_chrom", "ff_chrom"), ("rppg", "rhythmformer")]:
                y = g[g.model == f"resnet1d_{sig}_plain"]
                if len(y):
                    y = y.iloc[0]; r[f"{lab}_auc"] = y.auc_mean; r[f"{lab}_sd"] = y.seed_std; r[f"{lab}_ci"] = f"[{y.ci_lo:.3f}, {y.ci_hi:.3f}]"
                    r["n_test_fake"] = int(y.n_test_fake); r["n_test_real"] = int(y.n_test_real)
            rows.append(r)
    have = {r["method"] for r in rows}
    for c_, m in L.METHOD_ORDER:                      # e.g. HyperReenact: every video < 160 frames → no matched result
        if m not in have: rows.append(dict(category=c_, method=m, source="no matched result: every video of this method has < 160 frames"))
    PM = pd.DataFrame(rows)
    order = [m for _, m in L.METHOD_ORDER] + L.FF_METHODS
    PM = PM.assign(o=PM.method.map({m: i for i, m in enumerate(order)})).sort_values(["o"]).drop(columns="o")
    L.write_csv_atomic(UD / f"u7_per_method{sfx}.csv", PM)
    print(PM.round(3).to_string(index=False)); print(pd.DataFrame(hb).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); cmd_all(ap.parse_args())


if __name__ == "__main__":
    main()
