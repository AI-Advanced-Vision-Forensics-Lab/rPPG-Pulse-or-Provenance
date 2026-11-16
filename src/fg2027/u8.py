#!/usr/bin/env python3
"""
u8.py — U8: R8 fake pulse injection rerun on MATCHED-SAMPLING models (one window per video = frames 0–159, both classes).
R8's TF fps25 arm used the multi-window D7 models scored on every test window; its FF++ arm used multi-window G3-equivalent models
(S5 already reran FF++ on matched models — repeated here with the same code as a check). Models (unmodified, 5 seeds):
  fps25   T2_fps25_<sig>_s<seed>   (identical to the R1 matched runs)     test = R1 matched fps25 window-0 test videos
  FF++    S5_ff_<sig>_s<seed>      (identical to the R1 matched runs)     test = R1 matched FF++ window-0 test videos
  signals face CHROM, background CHROM, RhythmFormer
Interventions exactly as R8 / S5: fakes + A·sin(2π f t + φ), f ~ U(1.0, 1.7) Hz, φ ~ U(0, 2π) (RandomState 2027), A² / 2 = level ×
mean 0.7–4 Hz power of the real test traces (r8.card_power), level 0.5 / 1 / 2; reals unchanged. EER threshold of the unmodified
test set; AUC (mean per method, and pooled with a 1,000-resample CI); fraction of fakes flipped fake→real; fraction of fakes called
real. → U/u8_results.csv (+ U/u8_video_preds.csv)
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import night_lib as N
import r8

UD = L.FG / "U"
SIGS = ("chrom", "bg_chrom", "rppg")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def load_set(set_name, sig):
    if set_name == "fps25":
        import t2
        k, kd, me, sp, X = t2.raw_rows(sig); fs = np.full(len(k), 25.0); tmpl = "T2_fps25_{sig}_s{sd}"
    else:
        import s5
        k, kd, me, sp, X, fs = s5.raw_rows(sig); tmpl = "S5_ff_{sig}_s{sd}"
    te = sp == "test"
    return k[te], kd[te], me[te], X[te], fs[te], tmpl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    from j1 import fast_auc
    L.set_determinism(); torch.set_num_threads(2); UD.mkdir(parents=True, exist_ok=True); B = 100 if a.dry else 1000
    vids, res = [], []
    for set_name in ("fps25", "g_native"):
        for sig in SIGS:
            k, kd, md, X, fs, tmpl = load_set(set_name, sig)
            pr = float(np.mean([r8.card_power(X[i], fs[i]) for i in np.where(kd == "real")[0]])); A1 = np.sqrt(2 * pr)
            rng = np.random.RandomState(2027); fr, ph = rng.uniform(1.0, 1.7, len(X)), rng.uniform(0, 2 * np.pi, len(X)); t = np.arange(X.shape[1])
            sinus = np.stack([np.sin(2 * np.pi * fr[i] * t / fs[i] + ph[i]) for i in range(len(X))]).astype(np.float32); fk = kd == "fake"
            V = {"none": X.copy()}
            for lev in (0.5, 1.0, 2.0):
                X2 = X.copy(); X2[fk] += (A1 * np.sqrt(lev)) * sinus[fk]; V[f"fake_inject_x{lev:g}"] = X2
            Vz = {c: np.stack([N.zs(x) for x in Xc]) for c, Xc in V.items()}
            for sd in seeds(a.dry):
                m = r8.N_load(tmpl.format(sig=sig, sd=sd) + ("_dry" if a.dry else ""))
                base = N.video_table(k, kd, md, N.predict_resnet(m, Vz["none"])); thr = N.eer_threshold(base.label, base.prob)
                for c, Xc in Vz.items():
                    v = N.video_table(k, kd, md, N.predict_resnet(m, Xc))
                    vids.append(v.assign(set=set_name, signal=sig, seed=sd, condition=c, thr=thr, base_prob=v.key.map(dict(zip(base.key, base.prob)))))
    Vd = pd.concat(vids, ignore_index=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(UD / f"u8_video_preds{sfx}.csv", Vd)
    for (s, sig, c), g in Vd.groupby(["set", "signal", "condition"], sort=False):
        ps = []
        for sd, gs in g.groupby("seed"):
            dec, bdec = gs.prob >= gs.thr, gs.base_prob >= gs.thr; f = gs.label == 1
            ps.append(dict(auc=np.nanmean(list(N.per_method_auc(gs).values())), auc_pooled=fast_auc(gs.label, gs.prob),
                           fake_as_real=float((~dec[f]).mean()), fakes_flipped_to_real=float((~dec[f] & bdec[f]).mean())))
        ps = pd.DataFrame(ps)
        piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index(); lab = piv.label.values; P = piv.drop(columns=["key", "label"]).values
        rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
        bs = [np.mean([fast_auc(lab[ix], P[ix, j]) for j in range(P.shape[1])]) for ix in (np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]) for _ in range(B))]
        # CI of the fakes-flipped fraction: resample fake videos (seed mean)
        fl = g[g.label == 1].assign(fl=lambda x: ((x.prob < x.thr) & (x.base_prob >= x.thr)).astype(float)).pivot_table(index="key", columns="seed", values="fl").values
        rs2 = np.random.RandomState(2027); fb = [fl[rs2.randint(0, len(fl), len(fl))].mean() for _ in range(B)]
        res.append(dict(set=s, signal=sig, condition=c, auc_mean=ps.auc.mean(), auc_sd=ps.auc.std(ddof=0), auc_pooled=ps.auc_pooled.mean(),
                        ci_lo_pooled=np.percentile(bs, 2.5), ci_hi_pooled=np.percentile(bs, 97.5), fake_as_real=ps.fake_as_real.mean(),
                        fakes_flipped_to_real=ps.fakes_flipped_to_real.mean(), fakes_flipped_ci_lo=np.percentile(fb, 2.5), fakes_flipped_ci_hi=np.percentile(fb, 97.5),
                        n_real=int((lab == 0).sum()), n_fake=int((lab == 1).sum())))
    O = pd.DataFrame(res); L.write_csv_atomic(UD / f"u8_results{sfx}.csv", O)
    print(O.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
