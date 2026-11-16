#!/usr/bin/env python3
"""
w.py — W: Table III follow-ups on the matched TF fps25 face-CHROM setup (T2: models T2_fps25_chrom_s<seed> = R1 matched models, test =
R1 matched fps25 test windows, frames 0–159; 98 real / 384 fake videos). Outputs under results/fg2027/W/. No training.
  lp     (item 1) from the SAVED Table III predictions (T/t2_j1a_video_preds.csv, signal chrom): per condition none / fake low-pass 4, 6,
         8 Hz — mean fake and real score, fraction of fakes at/above the EER threshold of the unmodified test set (= called fake), pooled
         AUC; and from the same raw test traces (t2.raw_rows) after the same filter (night_lib.lowpass, zero rFFT bins f >= fc): 4–12 Hz and
         0.7–4 Hz power share (night_lib.band_fraction) and the smoothness score of Section IV.C (mean |first difference| of the z-scored
         trace, c_stats.scalars), fakes after filter vs reals, with the AUC of smoothness (fake vs real) and 1,000-resample CIs
         → W/w1_lowpass_explained.csv
  band   (item 3) remove one band from FAKE test traces only (zero rFFT bins lo <= f < hi, f > 0, mean kept — the night_lib.lowpass /
         band_mask convention), z-score, score with the unmodified models; flip = fake called real at the EER threshold of the
         unmodified test set (Table III's fake_as_real); pooled AUC with the class-stratified bootstrap CI of the seed mean (as T2) and
         a 1,000-resample CI of the seed-mean flip rate over fake videos → W/w3_fake_band_removal.csv
  nyq    (item 1 check) same as band with bands reaching the 12.5 Hz Nyquist limit (rfft bins 12–12.5 Hz are kept by "4–12 Hz" removal
         but zeroed by the 4 / 6 / 8 Hz low-pass) → W/w3b_nyquist_check.csv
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


def smooth(x):
    z = (x - x.mean()) / (x.std() + 1e-6)
    return float(np.abs(np.diff(z)).mean())


def boot_mean(v, B=1000, seed=2027):
    rs = np.random.RandomState(seed); v = np.asarray(v)
    return np.percentile([v[rs.randint(0, len(v), len(v))].mean() for _ in range(B)], [2.5, 97.5])


def cmd_lp(a):
    from j1 import fast_auc
    import t2
    P = pd.read_csv(L.FG / "T" / "t2_j1a_video_preds.csv"); P = P[P.signal == "chrom"]
    k, kd, md, sp, X = t2.raw_rows("chrom"); te = sp == "test"; X, kd = X[te], kd[te]
    reals = X[kd == "real"]; fakes = X[kd == "fake"]
    rs_feat = dict(share_4_12=[N.band_fraction(x, FS, 4, 12) for x in reals], share_card=[N.band_fraction(x, FS, 0.7, 4) for x in reals],
                   smooth=[smooth(x) for x in reals])
    out = []
    for cond, fc in (("none", None), ("fake_lowpass_8Hz", 8), ("fake_lowpass_6Hz", 6), ("fake_lowpass_4Hz", 4)):
        g = P[P.condition == cond]
        ps = pd.DataFrame([dict(auc=fast_auc(gs.label, gs.prob), fake_mean=gs[gs.label == 1].prob.mean(), real_mean=gs[gs.label == 0].prob.mean(),
                                fake_called_fake=float((gs[gs.label == 1].prob >= gs.thr.iloc[0]).mean()), thr=gs.thr.iloc[0]) for _, gs in g.groupby("seed")])
        F = fakes if fc is None else np.stack([N.lowpass(x, FS, fc) for x in fakes])
        ff = dict(share_4_12=[N.band_fraction(x, FS, 4, 12) for x in F], share_card=[N.band_fraction(x, FS, 0.7, 4) for x in F], smooth=[smooth(x) for x in F])
        sm_auc = fast_auc(np.r_[np.ones(len(F)), np.zeros(len(reals))], np.r_[ff["smooth"], rs_feat["smooth"]])
        row = dict(condition=cond, auc_pooled=ps.auc.mean(), auc_sd=ps.auc.std(ddof=0), mean_fake_score=ps.fake_mean.mean(), mean_real_score=ps.real_mean.mean(),
                   eer_threshold_mean=ps.thr.mean(), frac_fakes_at_or_above_thr=ps.fake_called_fake.mean(), frac_fakes_called_real=1 - ps.fake_called_fake.mean(),
                   n_fake_windows=len(F), n_real_windows=len(reals),
                   smoothness_auc_fake_vs_real=sm_auc, smoothness_fake_median=float(np.median(ff["smooth"])), smoothness_real_median=float(np.median(rs_feat["smooth"])),
                   frac_fakes_smoother_than_median_real=float(np.mean(np.array(ff["smooth"]) < np.median(rs_feat["smooth"]))))
        for nm in ("share_4_12", "share_card", "smooth"):
            lo, hi = boot_mean(ff[nm]); row[f"fake_{nm}"] = float(np.mean(ff[nm])); row[f"fake_{nm}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
            lo, hi = boot_mean(rs_feat[nm]); row[f"real_{nm}"] = float(np.mean(rs_feat[nm])); row[f"real_{nm}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        out.append(row)
    D = pd.DataFrame(out); WD.mkdir(parents=True, exist_ok=True); L.write_csv_atomic(WD / "w1_lowpass_explained.csv", D)
    print(D.round(4).T.to_string())


def remove_band(x, fs, lo, hi):
    f = np.fft.rfftfreq(len(x), 1.0 / fs); X = np.fft.rfft(x - x.mean()); X[(f >= lo) & (f < hi) & (f > 0)] = 0
    return (np.fft.irfft(X, n=len(x)) + x.mean()).astype(np.float32)


NYQ = {"none": None, "remove_12_12.5Hz (near Nyquist only)": (12.0, 12.51), "remove_8_12.5Hz": (8.0, 12.51), "remove_4_12.5Hz (4 Hz to Nyquist)": (4.0, 12.51)}


def cmd_band(a, conds_override=None, out_name="w3_fake_band_removal"):
    from j1 import fast_auc
    import t2
    L.set_determinism(); torch.set_num_threads(2)
    k_, kd_, md_, sp, Xa = t2.raw_rows("chrom"); te = sp == "test"; k, kd, md, X = k_[te], kd_[te], md_[te], Xa[te]; fk = kd == "fake"
    conds = conds_override or {"none": None, "remove_4_12Hz (width 8.0)": (4.0, 12.0), "remove_0.7_4Hz (width 3.3)": (0.7, 4.0),
             "control: remove_0_4Hz, all sub-4 Hz (width 4.0, widest band outside 4-12 Hz)": (0.0, 4.0),
             "control: remove_0_0.7Hz (width 0.7)": (0.0, 0.7)}
    V = {}
    for c, b in conds.items():
        X2 = X.copy()
        if b: X2[fk] = np.stack([remove_band(x, FS, *b) for x in X[fk]])
        V[c] = np.stack([N.zs(x) for x in X2])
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
        fl = g[g.label == 1].assign(f=lambda x: (x.prob < x.thr).astype(float)).pivot_table(index="key", columns="seed", values="f").values
        rs2 = np.random.RandomState(2027); fb = [fl[rs2.randint(0, len(fl), len(fl))].mean() for _ in range(B)]
        out.append(dict(condition=c, auc_pooled=float(np.mean(aucs)), auc_sd=float(np.std(aucs)), auc_ci_lo=np.percentile(bs, 2.5), auc_ci_hi=np.percentile(bs, 97.5),
                        fakes_called_real=float(fl.mean()), flip_ci_lo=np.percentile(fb, 2.5), flip_ci_hi=np.percentile(fb, 97.5),
                        n_real=int((lab == 0).sum()), n_fake=int((lab == 1).sum()), n_seeds=Pm.shape[1]))
    D = pd.DataFrame(out); WD.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(WD / f"{out_name}{'_dry' if a.dry else ''}.csv", D); L.write_csv_atomic(WD / f"{out_name}_video_preds{'_dry' if a.dry else ''}.csv", Vd)
    print(D.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    {"lp": cmd_lp, "band": cmd_band, "nyq": lambda a_: cmd_band(a_, NYQ, "w3b_nyquist_check")}[a.cmd](a)


if __name__ == "__main__":
    main()
