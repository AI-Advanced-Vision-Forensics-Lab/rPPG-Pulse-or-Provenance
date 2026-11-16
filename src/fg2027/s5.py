#!/usr/bin/env python3
"""
s5.py — S5: R8's FF++ arm rebuilt on MATCHED-SAMPLING models (one window per video = frames 0–159, both classes).
  models  FF++ face CHROM / background CHROM / RhythmFormer ResNets × 5 seeds trained exactly as R1 (r_lib rows, per-window
          z-score, fixed 30 epochs, official split), verified against the stored R1 runs (C/raw/R1/ff_native/resnet1d_<sig>_plain),
          saved as models/S5_ff_<sig>_s<seed>.pt
  eval    R8 interventions on the matched FF++ test windows (raw traces = r_lib traces before the z-score; band edges at each
          video's own fps): fake_inject_x{0.5,1,2} (sinusoid 1.0–1.7 Hz, random phase, power matched ×level to the mean 0.7–4 Hz
          power of the real test traces), real_remove_card, both; metrics and RNG (2027) exactly as r8.cmd_eval.
Outputs: S/s5_model_verification.csv, S/s5_video_preds.csv, S/s5_results.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_train as T
import fglib as L
import night_lib as N
import r8
import r_lib as R

SD = L.FG / "S"
SIGS = ("chrom", "bg_chrom", "rppg")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def raw_rows(sig):
    vs = R.video_set("g_native", 160)
    orig = T.zscore
    try:
        T.zscore = lambda x: np.asarray(x, np.float32)
        rr = R.rows("g_native", sig, "plain", vs=vs)
    finally:
        T.zscore = orig
    fps = {k: float(np.load(v[0])["fps"]) for k, v in vs.items()}
    return (np.array([r[0] for r in rr]), np.array([r[1] for r in rr]), np.array([r[2] for r in rr]), np.array([r[3] for r in rr]),
            np.stack([r[4] for r in rr]).astype(np.float32), np.array([fps[r[0]] for r in rr]))


def cmd_models(a):
    L.set_determinism(); torch.set_num_threads(2); ver = []
    for sig in ([a.signal] if a.signal else SIGS):
        k, kd, me, sp, Xr, _ = raw_rows(sig)
        X = np.stack([N.zs(x) for x in Xr]); y = (kd == "fake").astype(np.float32); tr, te = sp == "train", sp == "test"
        for sd in seeds(a.dry):
            m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
            v = N.video_table(k[te], kd[te], me[te], N.predict_resnet(m, X[te]))
            new = float(np.nanmean(list(N.per_method_auc(v).values())))
            st = L.FG / "C" / "raw" / "R1" / "ff_native" / f"resnet1d_{sig}_plain" / f"s{sd}.csv"
            old = float(pd.read_csv(st).auc.mean()) if st.exists() and not a.dry else np.nan
            N.save_model(m, f"S5_ff_{sig}_s{sd}" + ("_dry" if a.dry else ""))
            ver.append(dict(model=f"S5_ff_{sig}_s{sd}", retrained_auc=new, stored_R1_auc=old, abs_diff=abs(new - old)))
    out = pd.DataFrame(ver)
    L.write_csv_atomic(SD / f"s5_model_verification_{a.signal or 'all'}{'_dry' if a.dry else ''}.csv", out); print(out.to_string(index=False))


def cmd_eval(a):
    from j1 import fast_auc
    L.set_determinism(); torch.set_num_threads(2); vids, info = [], []
    for sig in SIGS:
        k_, kd_, md_, sp, Xa, fsa = raw_rows(sig)
        te = sp == "test"; k, kd, md, X, fs = k_[te], kd_[te], md_[te], Xa[te], fsa[te]
        pr = float(np.mean([r8.card_power(X[i], fs[i]) for i in np.where(kd == "real")[0]]))
        pf = float(np.mean([r8.card_power(X[i], fs[i]) for i in np.where(kd == "fake")[0]]))
        A1 = np.sqrt(2 * pr); rng = np.random.RandomState(2027)
        fr, ph = rng.uniform(1.0, 1.7, len(X)), rng.uniform(0, 2 * np.pi, len(X)); t = np.arange(X.shape[1])
        sinus = np.stack([np.sin(2 * np.pi * fr[i] * t / fs[i] + ph[i]) for i in range(len(X))]).astype(np.float32)
        fk, rl = kd == "fake", kd == "real"; V = {"none": X.copy()}
        for lev in (0.5, 1.0, 2.0):
            X2 = X.copy(); X2[fk] += (A1 * np.sqrt(lev)) * sinus[fk]; V[f"fake_inject_x{lev:g}"] = X2
        X2 = X.copy(); X2[rl] = np.stack([r8.remove_card(X[i], fs[i]) for i in np.where(rl)[0]]); V["real_remove_card"] = X2
        X3 = V["fake_inject_x1"].copy(); X3[rl] = X2[rl]; V["both"] = X3
        info.append(dict(set="g_native (matched)", signal=sig, n_test_videos_real=int(rl.sum()), n_test_videos_fake=int(fk.sum()),
                         real_card_power=pr, fake_card_power=pf, amplitude_x1=A1))
        Vz = {c: np.stack([N.zs(x) for x in Xc]) for c, Xc in V.items()}
        for sd in seeds(a.dry):
            m = r8.N_load(f"S5_ff_{sig}_s{sd}" + ("_dry" if a.dry else ""))
            base = N.video_table(k, kd, md, N.predict_resnet(m, Vz["none"])); thr = N.eer_threshold(base.label, base.prob)
            for c, Xc in Vz.items():
                v = N.video_table(k, kd, md, N.predict_resnet(m, Xc))
                vids.append(v.assign(set="g_native (matched)", signal=sig, seed=sd, condition=c, thr=thr, base_prob=v.key.map(dict(zip(base.key, base.prob)))))
    Vd = pd.concat(vids, ignore_index=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(SD / f"s5_video_preds{sfx}.csv", Vd)
    res = []
    for (s, sig, c), g in Vd.groupby(["set", "signal", "condition"], sort=False):
        ps = []
        for sd, gs in g.groupby("seed"):
            pm = N.per_method_auc(gs); dec, bdec = gs.prob >= gs.thr, gs.base_prob >= gs.thr; r, f = gs.label == 0, gs.label == 1
            ps.append(dict(auc=np.nanmean(list(pm.values())), auc_pooled=fast_auc(gs.label, gs.prob), real_as_fake=float(dec[r].mean()),
                           fake_as_real=float((~dec[f]).mean()), flipped_real=float((dec[r] != bdec[r]).mean()), flipped_fake=float((dec[f] != bdec[f]).mean())))
        ps = pd.DataFrame(ps)
        piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index()
        lab = piv.label.values; P = piv.drop(columns=["key", "label"]).values
        rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]; bs = []
        for _ in range(100 if a.dry else 1000):
            ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]); bs.append(np.mean([fast_auc(lab[ix], P[ix, j]) for j in range(P.shape[1])]))
        res.append(dict(set=s, signal=sig, condition=c, auc_mean=ps.auc.mean(), auc_sd=ps.auc.std(ddof=0), auc_pooled=ps.auc_pooled.mean(),
                        ci_lo_pooled=np.percentile(bs, 2.5), ci_hi_pooled=np.percentile(bs, 97.5),
                        **{x: ps[x].mean() for x in ("real_as_fake", "fake_as_real", "flipped_real", "flipped_fake")},
                        n_real=int((lab == 0).sum()), n_fake=int((lab == 1).sum())))
    out = pd.DataFrame(res).merge(pd.DataFrame(info), on=["set", "signal"], how="left")
    L.write_csv_atomic(SD / f"s5_results{sfx}.csv", out)
    print(out[["signal", "condition", "auc_mean", "ci_lo_pooled", "ci_hi_pooled", "flipped_real", "flipped_fake", "n_real", "n_fake"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--signal"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); SD.mkdir(parents=True, exist_ok=True)
    {"models": cmd_models, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
