#!/usr/bin/env python3
"""
j3.py — J3: cross-dataset transfer of the 1D ResNet (face CHROM, background CHROM, face green; native variants).

  source tf      train = TF C2 sample (set native), train split            → targets: FF++ (official test split)
  source cdf     train = Celeb-DF++ all categories, strict split: TF (native) + FS + FR (f_native), train split;
                 Celeb-real windows de-duplicated by key                    → targets: FF++ (official test split)
  source ff      train = FF++ G sample, official train split               → targets: Celeb-DF++ test identities:
                 TF (native), FS and FR (f_native), each with the Celeb-real test videos as negatives
Windows/z-scoring exactly as c_train.load_windows (FF++ keeps G3's stored-RhythmFormer window filter).
Classifier: PulseGuard 1D ResNet, fixed 30 epochs (no target data used for anything). One model per (source, signal, seed);
each target written as its own run: C/raw/J3/<source>_to_<target>/resnet1d_<signal>/s<seed>.*
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

import c_train as T
import fglib as L
import night_lib as N

TARGETS = {"tf": ["ff"], "cdf": ["ff"], "ff": ["tf", "fs", "fr"]}


def rows_of(set_name, signal, cache={}):
    k = (set_name, signal)
    if k not in cache: cache[k] = T.load_windows(set_name, signal)
    return cache[k]


def source_rows(src, signal):
    if src == "tf": return [r for r in rows_of("native", signal) if r[3] == "train"]
    if src == "ff": return [r for r in rows_of("g_native", signal) if r[3] == "train"]
    a = [r for r in rows_of("native", signal) if r[3] == "train"]
    seen = {r[0] for r in a if r[1] == "real"}
    b = [r for r in rows_of("f_native", signal) if r[3] == "train" and not (r[1] == "real" and r[0] in seen)]
    return a + b


def target_rows(tgt, signal):
    if tgt == "ff": return [r for r in rows_of("g_native", signal) if r[3] == "test"]
    if tgt == "tf": return [r for r in rows_of("native", signal) if r[3] == "test"]
    cat = tgt.upper()
    return [r for r in rows_of("f_native", signal) if r[3] == "test" and (r[1] == "real" or L.CAT_OF.get(r[2]) == cat)]


def arr(rows):
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
            np.stack([r[5] for r in rows]).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); spec = json.loads(a.spec)
    torch.set_num_threads(2); L.set_determinism()
    src, sig, sd = spec["source"], spec["signal"], spec["seed"]
    k, kd, me, X = arr(source_rows(src, sig))
    if a.dry:
        rs = np.random.RandomState(0); ix = rs.choice(len(X), min(len(X), 3000), replace=False); k, kd, me, X = k[ix], kd[ix], me[ix], X[ix]
    m = N.train_resnet(X, (kd == "fake").astype(np.float32), sd, epochs=1 if a.dry else 30)
    for tgt in TARGETS[src]:
        tk, tkd, tme, TX = arr(target_rows(tgt, sig))
        v = N.video_table(tk, tkd, tme, N.predict_resnet(m, TX))
        extra = dict(source=src, target=tgt, signal=sig, n_train_windows=int(len(X)), n_train_videos=int(len(set(k))),
                     n_test_videos=int(len(v)), classifier="PulseGuard 1D ResNet, fixed 30 epochs", design=__doc__.split("Windows/")[0].strip())
        aucs = N.write_run("J3", f"{src}_to_{tgt}", f"resnet1d_{sig}", sd, v, extra=extra, category=tgt.upper(), dry=a.dry)
        print("OK", spec, tgt, round(float(np.nanmean(list(aucs.values()))), 3))


if __name__ == "__main__":
    main()
