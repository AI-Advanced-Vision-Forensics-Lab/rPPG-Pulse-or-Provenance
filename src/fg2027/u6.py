#!/usr/bin/env python3
"""
u6.py — U6: C3d, D3 and J6 under MATCHED sampling (one window per video = frames 0–159, videos < 160 frames excluded), fps25 variant.
  c3d     C3c/C3d single-feature AUCs (c_stats.scalars code: smoothness, 4+ Hz power fraction of the z-scored face CHROM window,
          per-channel mean / temporal std / spatial std of the face crop) on the fps25 C extraction, test identities only:
            matched     window 0 only, videos with >= 160 frames
            reference   all windows (the original C3d procedure, applied to fps25; the original C3d ran on native / fps30)
          → U/u6_c3_scalars_fps25.csv
  j6eval  J6(a): the matched fps25 models (T2_fps25_<sig>_s<seed>, = R1) applied unchanged to window 0 of fps25 (reference),
          fps25_crf35 and fps25_crf40 test videos → C/raw/U6J6/t2model_on_<set>/resnet1d_<sig>/s<seed>.*
  j6train J6(b): retrained on window 0 of the CRF variant (C2 identity split, fixed 30 epochs) → C/raw/U6J6/tf_<set>_matched/…
Window-0 traces come from the C extraction (window index 0; identical to the R1 traces, verified 0.0 in R1); a video enters a set
only if status ok, n_read >= 160 and a RhythmFormer window-0 waveform exists, so every signal uses the same videos.
D3 notches run through r_train.py (r_lib cond notchkf / notchctl on the R1 fps25 rows) as experiment U6D3.
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import c_train as T
import fglib as L
import night_lib as N
import r_lib as R

UD = L.FG / "U"
SIGS = ("green", "chrom", "bg_green", "bg_chrom", "rppg")


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def w0_rows(set_name, sig):
    mt = R.meta("fps25"); out = []
    for p in sorted((C.CX / "extract" / set_name).glob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok" or int(z["n_read"]) < 160: continue
        w = z["windows"].tolist()
        if 0 not in w or len(z["rppg"]) == 0: continue
        key = str(z["key"])
        if key not in mt: continue
        kind, method, stem, split, cat = mt[key]; i = w.index(0)
        out.append((key, kind, method if kind == "fake" else "Celeb-real", split, T.zscore(z[sig][i].astype(np.float32))))
    return out


def arr(rr):
    return (np.array([r[0] for r in rr]), np.array([r[1] for r in rr]), np.array([r[2] for r in rr]), np.array([r[3] for r in rr]),
            np.stack([r[4] for r in rr]).astype(np.float32))


def cmd_c3d(a):
    import c_stats as CS
    rows = []
    for variant in ("matched (window 0)", "reference (all windows)"):
        for p in sorted((C.CX / "extract" / "fps25").glob("*.npz")):
            z = np.load(p)
            if str(z["status"]) != "ok" or len(z["windows"]) == 0: continue
            key, kind = str(z["key"]), str(z["kind"])
            stem = key.split("__")[1] if kind == "fake" else key
            if stem.split("_")[0] not in L.TEST_IDS: continue
            w = z["windows"].tolist()
            if variant.startswith("matched"):
                if int(z["n_read"]) < 160 or 0 not in w: continue
                idx = [w.index(0)]
            else:
                idx = list(range(len(w)))
            freqs = np.fft.rfftfreq(160, d=1.0 / 25.0); sm, hf = [], []
            for i in idx:
                x = z["chrom"][i]; x = (x - x.mean()) / (x.std() + 1e-6)
                sm.append(np.abs(np.diff(x)).mean()); pw = np.abs(np.fft.rfft(x)) ** 2; pw[0] = 0
                hf.append(pw[freqs > 4.0].sum() / max(pw.sum(), 1e-12))
            r = dict(variant=variant, key=key, method=key.split("__")[0] if kind == "fake" else "Celeb-real", label=int(kind == "fake"),
                     smoothness=float(np.mean(sm)), hf_power=float(np.mean(hf)))
            for nm in ("rgb_mean", "rgb_tstd", "rgb_sstd"):
                aa = z[nm][idx].mean(0)
                for c, ch in enumerate("RGB"): r[f"{ch}_{nm.split('_')[1]}"] = float(aa[c])
            rows.append(r)
    D = pd.DataFrame(rows); out = []
    for variant, v in D.groupby("variant"):
        v = v.drop(columns="variant").reset_index(drop=True); feats = [c for c in v.columns if c not in ("key", "method", "label")]
        rng = np.random.RandomState(2027); reps = [CS.boot_idx(v, rng) for _ in range(100 if a.dry else 1000)]
        for f in feats:
            pm = CS.per_method_auc(v, f); bsd = pd.DataFrame([CS.per_method_auc(v.iloc[ix].reset_index(drop=True), f) for ix in reps])
            for m in CS.methods_in(v) + ["overall"]:
                point = np.nanmean(list(pm.values())) if m == "overall" else pm[m]; dist = bsd.mean(1) if m == "overall" else bsd[m]
                out.append(dict(set="fps25", variant=variant, feature=f, method=m, auc=point, ci_lo=float(np.nanpercentile(dist, 2.5)),
                                ci_hi=float(np.nanpercentile(dist, 97.5)), separation=abs(point - 0.5),
                                n_fake=int((v.label == 1).sum() if m == "overall" else (v.method == m).sum()), n_real=int((v.label == 0).sum())))
    O = pd.DataFrame(out); UD.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(UD / f"u6_c3_scalars_fps25{'_dry' if a.dry else ''}.csv", O)
    print(O[O.method == "overall"].pivot_table(index="feature", columns="variant", values="auc").round(3).to_string())


def cmd_j6eval(a):
    L.set_determinism(); torch.set_num_threads(2)
    for set_name in ("fps25", "fps25_crf35", "fps25_crf40"):
        for sig in SIGS:
            k, kd, me, sp, X = arr(w0_rows(set_name, sig)); te = sp == "test"
            for sd in seeds(a.dry):
                m = T.Waveform1DResNet(dropout=0.5).to(L.DEVICE)
                m.load_state_dict(torch.load(N.MODELS_DIR / f"T2_fps25_{sig}_s{sd}{'_dry' if a.dry else ''}.pt", map_location=L.DEVICE)); m.eval()
                v = N.video_table(k[te], kd[te], me[te], N.predict_resnet(m, X[te]))
                extra = dict(set=set_name, signal=sig, source_model=f"T2_fps25_{sig}_s{sd} (matched fps25 model, unmodified)", window="0 (frames 0-159)",
                             n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()))
                N.write_run("U6J6", f"t2model_on_{set_name}", f"resnet1d_{sig}", sd, v, extra=extra, category="TF", dry=a.dry)
    print("j6eval done")


def cmd_j6train(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    k, kd, me, sp, X = arr(w0_rows(spec["set"], spec["signal"])); y = (kd == "fake").astype(np.float32); tr, te = sp == "train", sp == "test"
    m = N.train_resnet(X[tr], y[tr], spec["seed"], epochs=1 if a.dry else 30)
    v = N.video_table(k[te], kd[te], me[te], N.predict_resnet(m, X[te]))
    extra = dict(set=spec["set"], signal=spec["signal"], window="0 (frames 0-159)", n_train_videos=int(tr.sum()),
                 n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()))
    aucs = N.write_run("U6J6", f"tf_{spec['set']}_matched", f"resnet1d_{spec['signal']}", spec["seed"], v, extra=extra, category="TF", dry=a.dry)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"c3d": cmd_c3d, "j6eval": cmd_j6eval, "j6train": cmd_j6train}[a.cmd](a)


if __name__ == "__main__":
    main()
