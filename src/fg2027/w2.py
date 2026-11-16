#!/usr/bin/env python3
"""
w2.py — W (second round): near-Nyquist follow-ups. Inference only on the saved T2_fps25_chrom_s<seed> models (matched TF fps25 test
set, 98 real / 384 fake videos, frames 0–159); outputs under results/fg2027/W/. No training.
  real   (items 1–2) unmodified test set and REAL traces with band-limited noise added at the fakes' mean power fraction for that band
         (t2.cmd_j1a's "real_noise_100pct" method: night_lib.add_band_noise, RandomState(2027), target = mean fake band fraction):
         bands 12–12.5 Hz and 4–12.5 Hz (hi = 12.51 so the 12.5 Hz Nyquist bin is included, as w.py nyq), plus 4–12 Hz as a check
         against T/t2_j1a_results.csv; z-score, unmodified models, EER threshold of the unmodified test set (per seed); reals called
         fake = prob >= thr (Table III real_as_fake); AUC with the class-stratified CI of the seed mean (as w.py band) and a
         1,000-resample CI of the seed-mean real-flip rate over real videos → W/w4_real_noise.csv (+ _video_preds)
  self   (item 3) T6 versions (window 0, face CHROM, native clip fps ≈ 30 — Nyquist ≈ 15 Hz; no 25 fps extraction exists): power
         share (t6.cmd_power method: rFFT power, DC removed) in 12–12.5 Hz, in the top 0.5 Hz below Nyquist (fs/2 − 0.5 to fs/2,
         Nyquist bin included) and in 4–12 Hz (Fig. 4's high band), per version with 1,000-resample CIs, and the paired
         reenactment − source difference on clips present in both → W/w5_self_highband.csv; the same shares for the TF fps25 test
         set (reals vs fakes) for reference → W/w5_tf_fps25_highband.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import night_lib as N

WD = L.FG / "W"; FS = 25.0
BANDS = {"real_noise_12_12.5Hz": (12.0, 12.51), "real_noise_4_12.5Hz": (4.0, 12.51), "real_noise_4_12Hz (check vs Table III)": (4.0, 12.0)}


def cmd_real(a):
    from j1 import fast_auc
    import t2
    L.set_determinism(); torch.set_num_threads(2)
    k_, kd_, md_, sp, Xa = t2.raw_rows("chrom"); te = sp == "test"; k, kd, md, X = k_[te], kd_[te], md_[te], Xa[te]; rl = kd == "real"
    V, meta = {"none": np.stack([N.zs(x) for x in X])}, {"none": {}}
    for c, (lo, hi) in BANDS.items():
        ff = float(np.mean([N.band_fraction(x, FS, lo, hi) for x in X[~rl]])); rng = np.random.RandomState(2027); X2 = X.copy()
        for i in np.where(rl)[0]: X2[i] = N.add_band_noise(X[i], FS, lo, hi, ff, rng)
        V[c] = np.stack([N.zs(x) for x in X2])
        meta[c] = dict(fake_band_frac=ff, real_band_frac_before=float(np.mean([N.band_fraction(x, FS, lo, hi) for x in X[rl]])),
                       real_band_frac_after=float(np.mean([N.band_fraction(x, FS, lo, hi) for x in X2[rl]])))
    B = 100 if a.dry else 1000; vids = []
    for sd in (L.SEEDS_5[:1] if a.dry else L.SEEDS_5):
        m = t2.load(f"T2_fps25_chrom_s{sd}" + ("_dry" if a.dry else ""))
        base = N.video_table(k, kd, md, N.predict_resnet(m, V["none"])); thr = N.eer_threshold(base.label, base.prob)
        for c, Xc in V.items(): vids.append(N.video_table(k, kd, md, N.predict_resnet(m, Xc)).assign(seed=sd, condition=c, thr=thr))
    Vd = pd.concat(vids, ignore_index=True); out = []
    for c, g in Vd.groupby("condition", sort=False):
        aucs = [fast_auc(gs.label, gs.prob) for _, gs in g.groupby("seed")]
        piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index(); lab = piv.label.values; Pm = piv.drop(columns=["key", "label"]).values
        rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
        bs = [np.mean([fast_auc(lab[ix], Pm[ix, j]) for j in range(Pm.shape[1])]) for ix in (np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]) for _ in range(B))]
        fl = g[g.label == 0].assign(f=lambda x: (x.prob >= x.thr).astype(float)).pivot_table(index="key", columns="seed", values="f").values
        rs2 = np.random.RandomState(2027); fb = [fl[rs2.randint(0, len(fl), len(fl))].mean() for _ in range(B)]
        ffl = g[g.label == 1].assign(f=lambda x: (x.prob < x.thr).astype(float)).groupby("seed").f.mean().mean()
        out.append(dict(condition=c, auc_pooled=float(np.mean(aucs)), auc_sd=float(np.std(aucs)), auc_ci_lo=np.percentile(bs, 2.5), auc_ci_hi=np.percentile(bs, 97.5),
                        reals_called_fake=float(fl.mean()), flip_ci_lo=np.percentile(fb, 2.5), flip_ci_hi=np.percentile(fb, 97.5), fakes_called_real=float(ffl),
                        eer_threshold_mean=float(g.groupby("seed").thr.first().mean()), n_real=int((lab == 0).sum()), n_fake=int((lab == 1).sum()), n_seeds=Pm.shape[1], **meta[c]))
    D = pd.DataFrame(out); WD.mkdir(parents=True, exist_ok=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(WD / f"w4_real_noise{sfx}.csv", D); L.write_csv_atomic(WD / f"w4_real_noise_video_preds{sfx}.csv", Vd)
    print(D.round(4).to_string(index=False))


def shares(x, fs):
    x = np.asarray(x, np.float64); P = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / fs); P[0] = 0; tot = max(P.sum(), 1e-20)
    return dict(share_12_12p5=P[(f >= 12) & (f <= 12.5)].sum() / tot, share_top05_below_nyq=P[f >= fs / 2 - 0.5].sum() / tot, share_4_12=P[(f >= 4) & (f <= 12)].sum() / tot)


def ci(v, B, seed=2027):
    rs = np.random.RandomState(seed); v = np.asarray(v)
    return tuple(np.percentile([v[rs.randint(0, len(v), len(v))].mean() for _ in range(B)], [2.5, 97.5]))


def cmd_self(a):
    import r_lib as R
    import t2
    import t6
    B = 100 if a.dry else 1000; per = {}
    for v in t6.VERS:
        rows = {}
        for p in sorted((t6.Q2 / "extract" / v).glob("*.npz")):
            z = np.load(p)
            if str(z["status"]) != "ok": continue
            fs = float(z["fps"]); rows[str(z["key"])] = dict(fs=fs, **shares(R.trace(z, "chrom", fs, 160), fs))
        per[v] = pd.DataFrame.from_dict(rows, orient="index")
    out = []
    for v, d in per.items():
        r = dict(row="version", version=v, n=len(d), fps_median=float(d.fs.median()), fps_min=float(d.fs.min()), fps_max=float(d.fs.max()))
        for s in ("share_12_12p5", "share_top05_below_nyq", "share_4_12"):
            lo, hi = ci(d[s], B); r.update({s: d[s].mean(), f"{s}_ci_lo": lo, f"{s}_ci_hi": hi})
        out.append(r)
    for pr, (rv, fv) in t6.PAIRS.items():
        ks = sorted(set(per[rv].index) & set(per[fv].index)); r = dict(row="paired diff (reenactment - source)", version=f"{pr}: {fv} - {rv}", n=len(ks))
        for s in ("share_12_12p5", "share_top05_below_nyq", "share_4_12"):
            dd = per[fv].loc[ks, s].values - per[rv].loc[ks, s].values; lo, hi = ci(dd, B)
            r.update({s: dd.mean(), f"{s}_ci_lo": lo, f"{s}_ci_hi": hi, f"{s}_frac_reenact_higher": float((dd > 0).mean())})
        out.append(r)
    D = pd.DataFrame(out); WD.mkdir(parents=True, exist_ok=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(WD / f"w5_self_highband{sfx}.csv", D); print(D.round(4).to_string(index=False))
    k_, kd_, md_, sp, Xa = t2.raw_rows("chrom"); te = sp == "test"; out = []
    for kind in ("real", "fake"):
        d = pd.DataFrame([shares(x, FS) for x in Xa[te][kd_[te] == kind]]); r = dict(set="TF fps25 matched test", kind=kind, n=len(d), fps=FS)
        for s in d.columns:
            lo, hi = ci(d[s], B); r.update({s: d[s].mean(), f"{s}_ci_lo": lo, f"{s}_ci_hi": hi})
        out.append(r)
    T = pd.DataFrame(out); L.write_csv_atomic(WD / f"w5_tf_fps25_highband{sfx}.csv", T); print(T.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    {"real": cmd_real, "self": cmd_self}[a.cmd](a)


if __name__ == "__main__":
    main()
