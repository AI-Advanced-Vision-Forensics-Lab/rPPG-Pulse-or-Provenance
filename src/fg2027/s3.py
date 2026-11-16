#!/usr/bin/env python3
"""
s3.py — S3: real-vs-real controls (J2 / K2) under matched temporal sampling: ONE window per video (frames 0–159) on both sides,
videos < 160 frames excluded, the same videos for every model (trace extraction ok, RhythmFormer window 0, window-0 CLIP feature).
  a  Celeb-real random 50/50 labels (RandomState 2027, as J2a), identity split
  b  Celeb-real (0) vs YouTube-real (1): Celeb-real by identity; YouTube-real split randomly by video in the Celeb-real
     train/val/test proportions (RandomState 2027) — as J2b
  c  Celeb-real (0) vs FF++ real (1): FF++ reals keep the official split — as J2c
Models: face CHROM, background CHROM, face green, RhythmFormer (1D ResNet, fixed 30 epochs) and clip_only (window-0 CLIP,
early stopping on the validation split, as K2). 5 seeds.  run → C/raw/S3/negctl_<c>/<model>/s<seed>.*
perm: 20 random-label draws (label RandomState 1..20, model seed 42) for clip_only and the face-CHROM ResNet (as k2_perm)
      → S/s3_label_permutations.csv
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import c_train as T
import fglib as L
import night_lib as N
import r_lib as R

SD = L.FG / "S"; CL = SD / "clip"
POS = {"a": "Celeb-real_randomlabel", "b": "YouTube-real", "c": "FF++-real"}


def vs_of(set_name):
    vs = R.video_set(set_name, 160, need_rf=True)
    return {k: v for k, v in vs.items() if (CL / set_name / f"{k}.npy").exists() and v[1] == "real"}


def build(control, sig, label_seed=2027):
    """→ keys, X (traces or CLIP), y, split, grp; one row per video."""
    use_clip = sig == "clip"; s_ = "chrom" if use_clip else sig
    def rows(set_name):
        rr = R.rows(set_name, s_, "plain", vs=vs_of(set_name))
        X = (np.stack([np.load(CL / set_name / f"{r[0]}.npy").astype(np.float32).reshape(-1) for r in rr]) if use_clip
             else np.stack([r[4] for r in rr]).astype(np.float32))
        return [r[0] for r in rr], X
    ck, Xc = rows("native"); csplit = {k: T.split_of(k.split("_")[0]) for k in ck}
    lab, split, grp = {}, {}, {}
    if control == "a":
        perm = np.random.RandomState(label_seed).permutation(len(ck))
        for j, i in enumerate(perm): lab[ck[i]] = int(j < len(ck) // 2)
        for k in ck: split[k] = csplit[k]; grp[k] = POS["a"] if lab[k] else "Celeb-real_randomlabel_A"
        keys, X = ck, Xc
    else:
        for k in ck: lab[k], split[k], grp[k] = 0, csplit[k], "Celeb-real"
        ok, Xo = rows("yt_native" if control == "b" else "g_native")
        if control == "b":
            fr = pd.Series(list(csplit.values())).value_counts(normalize=True)
            perm = np.random.RandomState(2027).permutation(len(ok))
            n_tr = int(round(fr.get("train", 0) * len(ok))); n_va = int(round(fr.get("val", 0) * len(ok)))
            for j, i in enumerate(perm): split[ok[i]] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
        else:
            g = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}); gs = dict(zip(g.key, g.split))
            for k in ok: split[k] = gs[k]
        for k in ok: lab[k], grp[k] = 1, POS[control]
        keys, X = ck + ok, np.concatenate([Xc, Xo])
    keys = np.array(keys)
    return keys, X, np.array([lab[k] for k in keys], np.float32), np.array([split[k] for k in keys]), grp


def fit_predict(sig, X, y, sp, sd, dry, keys):
    tr, va, te = sp == "train", sp == "val", sp == "test"
    if sig == "clip":
        z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
        mk = lambda m: dict(W=z160[m], D=z64[m], C=X[m], L=y[m], S=keys[m].tolist())
        L.seed_all(sd); m = L.MODELS["clip_only"]().to(L.DEVICE)
        m, _ = L.train_early_stop(m, mk(tr), mk(va), sd, n_epochs=1 if dry else 30)
        return torch.sigmoid(L.predict(m, mk(te))).cpu().numpy()
    m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if dry else 30)
    return N.predict_resnet(m, X[te])


def cmd_run(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    ctl, sig, sd = spec["control"], spec["signal"], spec["seed"]
    keys, X, y, sp, grp = build(ctl, sig)
    te = sp == "test"
    p = fit_predict(sig, X, y, sp, sd, a.dry, keys)
    v = N.video_table(keys[te], np.where(y[te] == 1, "fake", "real"), np.array([grp[k] for k in keys[te]]), p)
    extra = dict(control=ctl, signal=sig, positive_class=POS[ctl], sampling="one window per video (frames 0-159) on both sides; videos < 160 frames excluded",
                 n_train_videos=int((sp == "train").sum()), n_test_videos=int(len(v)), n_test_pos=int((v.label == 1).sum()), n_test_neg=int((v.label == 0).sum()))
    name = "clip_only" if sig == "clip" else f"resnet1d_{sig}"
    aucs = N.write_run("S3", f"negctl_{ctl}", name, sd, v, extra=extra, category="negctl", dry=a.dry)
    print("OK", spec, aucs)


def cmd_perm(a):
    torch.set_num_threads(2); L.set_determinism(); out = []
    for draw in range(1, 4 if a.dry else 21):
        r = dict(label_draw=draw)
        for sig, col in (("clip", "clip_only_auc"), ("chrom", "resnet_chrom_auc")):
            keys, X, y, sp, _ = build("a", sig, label_seed=draw); te = sp == "test"
            p = fit_predict(sig, X, y, sp, 42, a.dry, keys)
            r[col] = float(roc_auc_score(y[te], p)); r["n_test"] = int(te.sum()); r["n_test_pos"] = int(y[te].sum())
        out.append(r); print(r, flush=True)
    d = pd.DataFrame(out)
    L.write_csv_atomic(SD / f"s3_label_permutations{'_dry' if a.dry else ''}.csv", d)
    print(d.describe().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); SD.mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "perm": cmd_perm}[a.cmd](a)


if __name__ == "__main__":
    main()
