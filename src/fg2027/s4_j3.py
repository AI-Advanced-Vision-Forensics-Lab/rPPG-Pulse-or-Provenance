#!/usr/bin/env python3
"""
s4_j3.py — S4: J3 cross-dataset transfer under matched temporal sampling (one window per video = frames 0–159, videos < 160
frames excluded; R1 matched sets, identical videos for every signal). Design otherwise as J3:
  source tf   train = TF native, train split                         → target FF++ (official test split)
  source cdf  train = TF native + F2 (FS/FR), train split, Celeb-real de-duplicated → target FF++
  source ff   train = FF++ official train split                      → targets TF (native), FS, FR (f_native) test identities,
                                                                       each with the Celeb-real test videos as negatives
Signals face CHROM, background CHROM, face green; 1D ResNet, fixed 30 epochs, 5 seeds. Output C/raw/S4J3/<src>_to_<tgt>/…
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

import fglib as L
import night_lib as N
import r_lib as R

TARGETS = {"tf": ["ff"], "cdf": ["ff"], "ff": ["tf", "fs", "fr"]}
_C = {}


def rows(set_name, sig):
    if (set_name, sig) not in _C: _C[(set_name, sig)] = R.rows(set_name, sig, "plain")
    return _C[(set_name, sig)]


def source(src, sig):
    if src == "tf": return [r for r in rows("native", sig) if r[3] == "train"]
    if src == "ff": return [r for r in rows("g_native", sig) if r[3] == "train"]
    a = [r for r in rows("native", sig) if r[3] == "train"]; seen = {r[0] for r in a if r[1] == "real"}
    return a + [r for r in rows("f_native", sig) if r[3] == "train" and not (r[1] == "real" and r[0] in seen)]


def target(tgt, sig):
    if tgt == "ff": return [r for r in rows("g_native", sig) if r[3] == "test"]
    if tgt == "tf": return [r for r in rows("native", sig) if r[3] == "test"]
    cat = tgt.upper()
    return [r for r in rows("f_native", sig) if r[3] == "test" and (r[1] == "real" or L.CAT_OF.get(r[2]) == cat)]


def arr(rr):
    return np.array([r[0] for r in rr]), np.array([r[1] for r in rr]), np.array([r[2] for r in rr]), np.stack([r[4] for r in rr]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); spec = json.loads(a.spec)
    torch.set_num_threads(2); L.set_determinism()
    src, sig, sd = spec["source"], spec["signal"], spec["seed"]
    k, kd, me, X = arr(source(src, sig))
    m = N.train_resnet(X, (kd == "fake").astype(np.float32), sd, epochs=1 if a.dry else 30)
    for tgt in TARGETS[src]:
        tk, tkd, tme, TX = arr(target(tgt, sig))
        v = N.video_table(tk, tkd, tme, N.predict_resnet(m, TX))
        extra = dict(source=src, target=tgt, signal=sig, n_train_videos=int(len(k)), n_test_videos=int(len(v)),
                     n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()),
                     sampling="one window per video (frames 0-159), videos < 160 frames excluded", classifier="PulseGuard 1D ResNet, fixed 30 epochs")
        aucs = N.write_run("S4J3", f"{src}_to_{tgt}", f"resnet1d_{sig}", sd, v, extra=extra, category=tgt.upper(), dry=a.dry)
        print("OK", spec, tgt, round(float(np.nanmean(list(aucs.values()))), 3))


if __name__ == "__main__":
    main()
