#!/usr/bin/env python3
"""
u1.py — U1: R8 band-removal control. Does removing the cardiac band from REAL test traces flip more reals to "fake" than
removing an equal-width band outside it?  Unmodified matched-sampling models (one window per video, frames 0–159):
  fps25   T2_fps25_<sig>_s<seed>   (TF fps25, R1 matched rows; identical to the R1 runs)
  FF++    S5_ff_<sig>_s<seed>      (FF++ official split, R1 matched rows; identical to the R1 runs)
  signals face CHROM, background CHROM, RhythmFormer; 5 seeds.
Removal (real test traces only; fakes unchanged): zero-phase rFFT, the bins with lo <= f < hi zeroed (DC kept), as R8:
  card  0.7–4 Hz (width 3.3)    ctrl1  4.5–7.8 Hz (width 3.3)    ctrl2  7.8–11.1 Hz (width 3.3)    low  >0–0.7 Hz
Per-video fs: 25 for fps25, the file fps for FF++. A band above a video's Nyquist removes nothing; comparisons of card vs ctrl1 /
ctrl2 are therefore also reported on the reals whose Nyquist exceeds 11.1 Hz ("all bands present").
Metrics (EER threshold of the UNMODIFIED test set, per model): fraction of reals flipped real→fake, mean per-method AUC; 1,000-resample
bootstrap CIs (resampling real videos for the flip fraction, class-stratified videos for AUC; seed means); paired bootstrap of
flip(card) − flip(ctrl) over the same resampled reals.
→ U/u1_results.csv, U/u1_card_vs_control.csv, U/u1_video_preds.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import night_lib as N

UD = L.FG / "U"
BANDS = {"card": (0.7, 4.0), "ctrl1": (4.5, 7.8), "ctrl2": (7.8, 11.1), "low": (0.0, 0.7)}
SIGS = ("chrom", "bg_chrom", "rppg")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def remove(x, fs, lo, hi):
    f = np.fft.rfftfreq(len(x), 1.0 / fs); X = np.fft.rfft(x - x.mean())
    X[(f >= lo) & (f < hi) & (f > 0)] = 0
    return (np.fft.irfft(X, n=len(x)) + x.mean()).astype(np.float32)


def load_set(set_name, sig):
    if set_name == "fps25":
        import t2
        k, kd, me, sp, X = t2.raw_rows(sig); fs = np.full(len(k), 25.0); tmpl = "T2_fps25_{sig}_s{sd}"
    else:
        import s5
        k, kd, me, sp, X, fs = s5.raw_rows(sig); tmpl = "S5_ff_{sig}_s{sd}"
    te = sp == "test"
    return k[te], kd[te], me[te], X[te], fs[te], tmpl


def boot_flip(F, rs, B):
    """F: (n_seeds, n_reals) 0/1 flip matrix → CI of the seed-mean flip fraction (resample reals)."""
    n = F.shape[1]; return np.percentile([F[:, rs.randint(0, n, n)].mean() for _ in range(B)], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    from j1 import fast_auc
    import r8
    L.set_determinism(); torch.set_num_threads(2); UD.mkdir(parents=True, exist_ok=True)
    B = 100 if a.dry else 1000; vids, res, comp = [], [], []
    for set_name in ("fps25", "g_native"):
        for sig in SIGS:
            k, kd, md, X, fs, tmpl = load_set(set_name, sig)
            rl = kd == "real"; full = rl & (fs / 2 > 11.1)
            V = {"none": X.copy()}
            for b, (lo, hi) in BANDS.items():
                X2 = X.copy(); X2[rl] = np.stack([remove(X[i], fs[i], lo, hi) for i in np.where(rl)[0]]); V[b] = X2
            Vz = {c: np.stack([N.zs(x) for x in Xc]) for c, Xc in V.items()}
            P = {}
            for sd in seeds(a.dry):
                m = r8.N_load(tmpl.format(sig=sig, sd=sd) + ("_dry" if a.dry else ""))
                for c, Xc in Vz.items(): P[(sd, c)] = N.video_table(k, kd, md, N.predict_resnet(m, Xc))
                thr = N.eer_threshold(P[(sd, "none")].label, P[(sd, "none")].prob)
                for c in Vz: P[(sd, c)] = P[(sd, c)].assign(thr=thr)
            base = {sd: P[(sd, "none")].set_index("key") for sd in seeds(a.dry)}
            realkeys = sorted(set(k[rl])); fullkeys = sorted(set(k[full]))
            def flips(c, keys):
                return np.stack([((P[(sd, c)].set_index("key").loc[keys].prob >= base[sd].thr.iloc[0]) & (base[sd].loc[keys].prob < base[sd].thr.iloc[0])).values.astype(float)
                                 for sd in seeds(a.dry)])
            for c in Vz:
                for sd in seeds(a.dry): vids.append(P[(sd, c)].assign(set=set_name, signal=sig, seed=sd, condition=c))
                aucs = [np.nanmean(list(N.per_method_auc(P[(sd, c)]).values())) for sd in seeds(a.dry)]
                piv = pd.concat([P[(sd, c)].set_index("key").prob.rename(sd) for sd in seeds(a.dry)], axis=1)
                lab = P[(seeds(a.dry)[0], c)].set_index("key").label.loc[piv.index].values; Pm = piv.values
                rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
                bs = [np.mean([fast_auc(lab[ix], Pm[ix, j]) for j in range(Pm.shape[1])])
                      for ix in (np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]) for _ in range(B))]
                row = dict(set=set_name, signal=sig, condition=c, band=str(BANDS.get(c, "")), auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs)),
                           auc_pooled_ci_lo=np.percentile(bs, 2.5), auc_pooled_ci_hi=np.percentile(bs, 97.5), n_real=len(realkeys), n_fake=int((kd == "fake").sum()),
                           n_real_all_bands_present=len(fullkeys))
                for tag, keys in (("", realkeys), ("_all_bands_present", fullkeys)):
                    if not keys: continue
                    F = flips(c, keys); lo, hi = boot_flip(F, np.random.RandomState(2027), B)
                    row[f"reals_flipped{tag}"] = F.mean(); row[f"reals_flipped{tag}_ci_lo"] = lo; row[f"reals_flipped{tag}_ci_hi"] = hi
                res.append(row)
            for tag, keys in (("all reals", realkeys), ("reals with all bands below Nyquist", fullkeys)):
                if not keys: continue
                Fc = flips("card", keys)
                for ctrl in ("ctrl1", "ctrl2", "low"):
                    Fo = flips(ctrl, keys); n = Fc.shape[1]; rs = np.random.RandomState(2027)
                    d = [(Fc[:, ix].mean() - Fo[:, ix].mean()) for ix in (rs.randint(0, n, n) for _ in range(B))]
                    comp.append(dict(set=set_name, signal=sig, reals=tag, n_real=n, control=ctrl, flip_card=Fc.mean(), flip_control=Fo.mean(),
                                     diff=Fc.mean() - Fo.mean(), diff_ci_lo=np.percentile(d, 2.5), diff_ci_hi=np.percentile(d, 97.5),
                                     card_flips_more=bool(np.percentile(d, 2.5) > 0), card_flips_less=bool(np.percentile(d, 97.5) < 0)))
    sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(UD / f"u1_video_preds{sfx}.csv", pd.concat(vids, ignore_index=True))
    R_ = pd.DataFrame(res); C_ = pd.DataFrame(comp)
    L.write_csv_atomic(UD / f"u1_results{sfx}.csv", R_); L.write_csv_atomic(UD / f"u1_card_vs_control{sfx}.csv", C_)
    print(R_[["set", "signal", "condition", "auc_mean", "reals_flipped", "reals_flipped_ci_lo", "reals_flipped_ci_hi", "n_real", "n_real_all_bands_present"]].round(3).to_string(index=False))
    print(C_.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
