#!/usr/bin/env python3
"""
r8.py — R8 synthetic pulse injection / removal with UNMODIFIED trained models.
  models  FF++ (g_native) face CHROM, background CHROM, RhythmFormer ResNets × 5 seeds retrained with the exact G3 code
          (night_lib.train_resnet = c_train ResNet branch, fixed 30 epochs, official split); verified against the stored G3 run
          (C/raw/G3/ff_official_native/resnet1d_<sig>/s<seed>.csv) and saved as models/R8_ff_<sig>_s<seed>.pt.
          TF fps25 uses the saved D7 models (models/D7_fps25_<sig>_s<seed>.pt, verified in J1: j1_model_verification.csv).
  eval    On the TEST windows (stretched videos — fewer than 160 frames, m1.stretched — dropped), raw traces (night_lib.load_raw):
            fake_inject_x{0.5,1,2}  fake traces + A·sin(2π f t + φ), f ~ U(1.0, 1.7) Hz, φ ~ U(0, 2π) per window, A chosen so the
                                    sinusoid's power A²/2 equals (×level) the mean 0.7–4 Hz power of the REAL test traces of that
                                    set and signal (rFFT power, Parseval-normalised to per-sample variance); level 1 is the
                                    pre-specified condition, 0.5 and 2 are sensitivity checks
            real_remove_card        real traces with the 0.7–4 Hz rFFT bins zeroed (x − c_train.band(x, 'bandcard') + mean)
            both                    fake_inject_x1 and real_remove_card together
          then per-window z-score (as in training) → unmodified model → video mean probability.
          Metrics per set/signal/seed/condition: mean per-method AUC (fakes of one method vs all reals), pooled AUC; at the EER
          threshold of the UNMODIFIED test set: fraction of reals called fake, fraction of fakes called real, and the fraction of
          each class whose decision FLIPPED relative to the unmodified input; 1,000-resample class-stratified bootstrap CI of the
          seed-mean pooled AUC.  Seeded RNG (2027) → identical sinusoids for every model.
Outputs: R/r8_model_verification.csv, R/r8_video_preds.csv, R/r8_results.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import c_train as T
import fglib as L
import night_lib as N

RD = L.FG / "R"
SIGS = ("chrom", "bg_chrom", "rppg")
SETS = {"fps25": "D7_fps25_{sig}_s{sd}", "g_native": "R8_ff_{sig}_s{sd}"}


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def arrays(set_name, sig):
    rows = N.load_raw(set_name, sig)
    keys = np.array([r[0] for r in rows]); kinds = np.array([r[1] for r in rows]); meth = np.array([r[2] for r in rows])
    sp = np.array([r[3] for r in rows]); X = np.stack([r[5] for r in rows]).astype(np.float32)
    return keys, kinds, meth, sp, X


def cmd_models(a):
    L.set_determinism(); torch.set_num_threads(2)
    ver = []
    sigs = [a.signal] if a.signal else SIGS
    for sig in sigs:
        keys, kinds, meth, sp, Xr = arrays("g_native", sig)
        X = np.stack([N.zs(x) for x in Xr]); y = (kinds == "fake").astype(np.float32)
        tr, te = sp == "train", sp == "test"
        for sd in seeds(a.dry):
            name = f"R8_ff_{sig}_s{sd}" + ("_dry" if a.dry else "")
            m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
            v = N.video_table(keys[te], kinds[te], meth[te], N.predict_resnet(m, X[te]))
            new = float(np.nanmean(list(N.per_method_auc(v).values())))
            st = C.CX / "raw" / "G3" / "ff_official_native" / f"resnet1d_{sig}" / f"s{sd}.csv"
            old = float(pd.read_csv(st).auc.mean()) if st.exists() and not a.dry else np.nan
            N.save_model(m, name)
            ver.append(dict(model=name, retrained_auc=new, stored_G3_auc=old, abs_diff=abs(new - old)))
            print(ver[-1], flush=True)
    out = pd.DataFrame(ver)
    f = RD / f"r8_model_verification_{'_'.join(sigs)}{'_dry' if a.dry else ''}.csv"
    L.write_csv_atomic(f, out); print(out.to_string(index=False))


def fps_map(set_name):
    if set_name == "fps25": return None
    return {str(np.load(p)["key"]): float(np.load(p)["fps"]) for p in (C.CX / "extract" / set_name).glob("*.npz")}


def card_power(x, fs):
    """Per-sample variance carried by 0.7–4 Hz (Parseval on the one-sided rFFT)."""
    n = len(x); X = np.fft.rfft(x - x.mean()); f = np.fft.rfftfreq(n, 1.0 / fs)
    w = np.full(len(X), 2.0); w[0] = 1.0
    if n % 2 == 0: w[-1] = 1.0
    msk = (f >= 0.7) & (f < 4.0)
    return float((w[msk] * np.abs(X[msk]) ** 2).sum() / n ** 2)


def remove_card(x, fs):
    return (x - T.band(x, fs, "bandcard") + x.mean()).astype(np.float32)


def cmd_eval(a):
    import m1
    L.set_determinism(); torch.set_num_threads(2)
    vids = []; info = []
    for set_name, tmpl in SETS.items():
        drop = m1.stretched(set_name); fm = fps_map(set_name)
        for sig in SIGS:
            keys, kinds, meth, sp, Xr = arrays(set_name, sig)
            te = (sp == "test") & ~np.isin(keys, list(drop))
            k, kd, md, X = keys[te], kinds[te], meth[te], Xr[te]
            fs = np.array([25.0 if fm is None else fm[x] for x in k])
            pr = float(np.mean([card_power(X[i], fs[i]) for i in np.where(kd == "real")[0]]))
            pf = float(np.mean([card_power(X[i], fs[i]) for i in np.where(kd == "fake")[0]]))
            A1 = np.sqrt(2 * pr)
            rng = np.random.RandomState(2027)
            fr, ph = rng.uniform(1.0, 1.7, len(X)), rng.uniform(0, 2 * np.pi, len(X))
            t = np.arange(X.shape[1])
            sinus = np.stack([np.sin(2 * np.pi * fr[i] * t / fs[i] + ph[i]) for i in range(len(X))]).astype(np.float32)
            fk, rl = kd == "fake", kd == "real"
            V = {"none": X.copy()}
            for lev in (0.5, 1.0, 2.0):
                X2 = X.copy(); X2[fk] += (A1 * np.sqrt(lev)) * sinus[fk]; V[f"fake_inject_x{lev:g}"] = X2
            X2 = X.copy(); X2[rl] = np.stack([remove_card(X[i], fs[i]) for i in np.where(rl)[0]]); V["real_remove_card"] = X2
            X3 = V["fake_inject_x1"].copy(); X3[rl] = X2[rl]; V["both"] = X3
            info.append(dict(set=set_name, signal=sig, n_test_windows=int(len(X)), n_test_videos_real=len(set(k[rl])), n_test_videos_fake=len(set(k[fk])),
                             stretched_videos_dropped=int(len(drop)), real_card_power=pr, fake_card_power=pf, amplitude_x1=A1,
                             fake_card_power_after_x1=float(np.mean([card_power(V["fake_inject_x1"][i], fs[i]) for i in np.where(fk)[0]]))))
            Vz = {c: np.stack([N.zs(x) for x in Xc]) for c, Xc in V.items()}
            for sd in seeds(a.dry):
                m = N_load(tmpl.format(sig=sig, sd=sd) + ("_dry" if a.dry else ""))
                base = N.video_table(k, kd, md, N.predict_resnet(m, Vz["none"]))
                thr = N.eer_threshold(base.label, base.prob)
                for c, Xc in Vz.items():
                    v = N.video_table(k, kd, md, N.predict_resnet(m, Xc))
                    vids.append(v.assign(set=set_name, signal=sig, seed=sd, condition=c, thr=thr, base_prob=v.key.map(dict(zip(base.key, base.prob)))))
    Vd = pd.concat(vids, ignore_index=True)
    sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(RD / f"r8_video_preds{sfx}.csv", Vd)
    from j1 import fast_auc
    res = []
    for (s, sig, c), g in Vd.groupby(["set", "signal", "condition"], sort=False):
        ps = []
        for sd, gs in g.groupby("seed"):
            pm = N.per_method_auc(gs)
            dec, bdec = gs.prob >= gs.thr, gs.base_prob >= gs.thr
            r, f = gs.label == 0, gs.label == 1
            ps.append(dict(auc=np.nanmean(list(pm.values())), auc_pooled=fast_auc(gs.label, gs.prob), real_as_fake=float(dec[r].mean()),
                           fake_as_real=float((~dec[f]).mean()), flipped_real=float((dec[r] != bdec[r]).mean()), flipped_fake=float((dec[f] != bdec[f]).mean()),
                           real_to_fake=float((dec[r] & ~bdec[r]).mean()), fake_to_real=float((~dec[f] & bdec[f]).mean())))
        ps = pd.DataFrame(ps)
        piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index()
        lab = piv.label.values; P = piv.drop(columns=["key", "label"]).values
        rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]; bs = []
        for _ in range(100 if a.dry else 1000):
            ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))])
            bs.append(np.mean([fast_auc(lab[ix], P[ix, j]) for j in range(P.shape[1])]))
        res.append(dict(set=s, signal=sig, condition=c, auc_mean=ps.auc.mean(), auc_sd=ps.auc.std(ddof=0), auc_pooled=ps.auc_pooled.mean(),
                        ci_lo_pooled=np.percentile(bs, 2.5), ci_hi_pooled=np.percentile(bs, 97.5), **{x: ps[x].mean() for x in
                        ("real_as_fake", "fake_as_real", "flipped_real", "flipped_fake", "real_to_fake", "fake_to_real")},
                        n_real=int((lab == 0).sum()), n_fake=int((lab == 1).sum())))
    out = pd.DataFrame(res).merge(pd.DataFrame(info), on=["set", "signal"], how="left")
    L.write_csv_atomic(RD / f"r8_results{sfx}.csv", out)
    print(out[["set", "signal", "condition", "auc_mean", "auc_pooled", "ci_lo_pooled", "ci_hi_pooled", "flipped_real", "flipped_fake", "n_real", "n_fake"]].round(3).to_string(index=False))


def cmd_windiag(a):
    """R1 follow-up (FF++): is the G3 -> R1 drop due to WHICH real windows are tested (position) or to the training composition?
    Models: (i) G3-equivalent (R8_ff_*: trained on all real windows + fake window 0); (ii) retrained here on real window 0 only
    (+ fake window 0; same code, fixed 30 epochs); (iii) retrained on ONE RANDOM window per real training video (RandomState(2027),
    fixed across seeds) + fake window 0 — the same real training count as (ii), so (ii) vs (iii) isolates window POSITION and
    (iii) vs (i) isolates training SIZE (all windows vs one per video). Each scored on test reals' window 0 only vs all their windows.
    → R/r8_ff_window_diag.csv"""
    L.set_determinism(); torch.set_num_threads(2)
    out = []
    for sig in SIGS:
        rows = N.load_raw("g_native", sig)
        keys = np.array([r[0] for r in rows]); kinds = np.array([r[1] for r in rows]); meth = np.array([r[2] for r in rows])
        sp = np.array([r[3] for r in rows]); kw = np.array([r[4] for r in rows]); X = np.stack([N.zs(r[5]) for r in rows]).astype(np.float32)
        y = (kinds == "fake").astype(np.float32)
        te_all, te_w0 = sp == "test", (sp == "test") & (kw == 0)
        tr_w0 = (sp == "train") & (kw == 0)
        rs = np.random.RandomState(2027); tr_rand = (sp == "train") & (kinds == "fake")          # fakes: window 0 only anyway
        for key in sorted(set(keys[(sp == "train") & (kinds == "real")])):
            ix = np.where((keys == key) & (sp == "train"))[0]; tr_rand[ix[rs.randint(len(ix))]] = True
        assert int((tr_rand & (kinds == "real")).sum()) == int((tr_w0 & (kinds == "real")).sum())
        ntr = {"G3-equivalent (all real windows)": int((sp == "train").sum()), "real window 0 only": int(tr_w0.sum()),
               "real random window (1 per video)": int(tr_rand.sum())}
        for sd in seeds(a.dry):
            models = {"G3-equivalent (all real windows)": N_load(f"R8_ff_{sig}_s{sd}" + ("_dry" if a.dry else "")),
                      "real window 0 only": N.train_resnet(X[tr_w0], y[tr_w0], sd, epochs=1 if a.dry else 30),
                      "real random window (1 per video)": N.train_resnet(X[tr_rand], y[tr_rand], sd, epochs=1 if a.dry else 30)}
            for mname, m in models.items():
                for tname, msk in (("test reals: all windows", te_all), ("test reals: window 0 only", te_w0)):
                    v = N.video_table(keys[msk], kinds[msk], meth[msk], N.predict_resnet(m, X[msk]))
                    out.append(dict(signal=sig, seed=sd, train=mname, test=tname, auc=float(np.nanmean(list(N.per_method_auc(v).values()))),
                                    n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()),
                                    n_train_windows=ntr[mname], n_train_real_windows=ntr[mname] - int(((sp == "train") & (kinds == "fake")).sum())))
    d = pd.DataFrame(out)
    s_ = d.groupby(["signal", "train", "test"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", lambda x: x.std(ddof=0)), n_real=("n_real", "first"),
                                                     n_fake=("n_fake", "first"), n_train_windows=("n_train_windows", "first"),
                                                     n_train_real_windows=("n_train_real_windows", "first")).reset_index()
    g = s_.set_index(["signal", "train", "test"]).auc_mean; eff = []
    for sig in SIGS:
        for tst in ("test reals: all windows", "test reals: window 0 only"):
            try:
                A, W0, RW = g[(sig, "G3-equivalent (all real windows)", tst)], g[(sig, "real window 0 only", tst)], g[(sig, "real random window (1 per video)", tst)]
                eff.append(dict(signal=sig, test=tst, all_windows=A, random_window=RW, window0=W0,
                                position_effect_window0_minus_random=W0 - RW, size_effect_random_minus_all=RW - A))
            except KeyError: pass
    L.write_csv_atomic(RD / f"r8_ff_window_effects{'_dry' if a.dry else ''}.csv", pd.DataFrame(eff))
    L.write_csv_atomic(RD / f"r8_ff_window_diag{'_dry' if a.dry else ''}.csv", s_)
    print(s_.round(3).to_string(index=False))


def N_load(name):
    m = T.Waveform1DResNet(dropout=0.5).to(L.DEVICE)
    m.load_state_dict(torch.load(N.MODELS_DIR / f"{name}.pt", map_location=L.DEVICE)); m.eval(); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--signal"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); RD.mkdir(parents=True, exist_ok=True)
    {"models": cmd_models, "eval": cmd_eval, "windiag": cmd_windiag}[a.cmd](a)


if __name__ == "__main__":
    main()
