#!/usr/bin/env python3
"""
q1_train.py — Q1 analyses 1 and 2.

train  1D ResNet (PulseGuard, per-window z-score, fixed 30 epochs = night_lib.train_resnet) separating each real clip from its
       own LivePortrait self-reenactment: comparison a (real_full vs a), a2 (real_full vs a2), b (real_crop vs b);
       signals: face CHROM, face green, background CHROM, full-frame CHROM, RhythmFormer; conditions: plain, shuffled
       (c_lib.shuffle_perm), bands low <0.7 / cardiac 0.7–4 / high 4–12 Hz (c_train.band; all clips are 300 native frames, so
       every window is unstretched). Identity-disjoint split (TEST/VAL identity lists; a clip and its reenactment share a split).
       Test = video-level AUC (reenacted = positive). → C/raw/Q1/self_<mode>/resnet1d_<signal>_<cond>/s<seed>.*
power  per-window power fraction (DC excluded) in low / cardiac / high (4–12 Hz) per version and signal, per-video mean,
       class mean with 1,000-resample CI → Q/q1_band_power.csv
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

Q = L.FG / "Q"
PAIRS = {"a": ("real_full", "a"), "a2": ("real_full", "a2"), "b": ("real_crop", "b")}
SIGS = ["chrom", "green", "bg_chrom", "ff_chrom", "rppg"]


def rows(mode, sig, cond):
    sp = pd.read_csv(Q / "q1_sample.csv").set_index("key").split.to_dict()
    out = []
    for v in PAIRS[mode]:
        for p in sorted((Q / "extract" / v).glob("*.npz")):
            z = np.load(p)
            if str(z["status"]) != "ok": continue
            key = str(z["key"]); fs = float(z["fps"])
            for i, k in enumerate(z["windows"].tolist()):
                x = z[sig][i].astype(np.float32)
                if cond == "shuf": x = x[C.shuffle_perm(key, k)]
                elif cond.startswith("band"): x = T.band(x, fs, cond)
                out.append((f"{v}__{key}", "fake" if v == PAIRS[mode][1] else "real", v, sp[key], T.zscore(x)))
    return out


def cmd_train(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    r = rows(spec["mode"], spec["signal"], spec["cond"])
    keys = np.array([x[0] for x in r]); kinds = np.array([x[1] for x in r]); meth = np.array([x[2] for x in r]); sp = np.array([x[3] for x in r])
    X = np.stack([x[4] for x in r]).astype(np.float32); y = (kinds == "fake").astype(np.float32)
    tr, te = sp == "train", sp == "test"
    m = N.train_resnet(X[tr], y[tr], spec["seed"], epochs=1 if a.dry else 30)
    v = N.video_table(keys[te], kinds[te], meth[te], N.predict_resnet(m, X[te]))
    extra = dict(mode=spec["mode"], signal=spec["signal"], cond=spec["cond"], n_train_windows=int(tr.sum()), n_test_videos=int(len(v)),
                 classifier="PulseGuard 1D ResNet, fixed 30 epochs", design=__doc__.split("power  ")[0].strip())
    aucs = N.write_run("Q1", f"self_{spec['mode']}", f"resnet1d_{spec['signal']}_{spec['cond']}", spec["seed"], v, extra=extra, category="Q", dry=a.dry)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4))


def cmd_power(a):
    out = []
    for v in ("real_full", "a", "a2", "real_crop", "b"):
        for sig in SIGS:
            vids = []
            for p in sorted((Q / "extract" / v).glob("*.npz")):
                z = np.load(p)
                if str(z["status"]) != "ok": continue
                fs = float(z["fps"]); fr = {b: [] for b in ("low", "cardiac", "high")}
                for x in z[sig]:
                    fr["low"].append(N.band_fraction(x, fs, 0.0, 0.7)); fr["cardiac"].append(N.band_fraction(x, fs, 0.7, 4.0))
                    fr["high"].append(N.band_fraction(x, fs, 4.0, 12.0))
                vids.append({b: np.mean(vv) for b, vv in fr.items()})
            if not vids: continue
            V = pd.DataFrame(vids)
            for b in ("low", "cardiac", "high"):
                x = V[b].values; rs = np.random.RandomState(2027); bs = [rs.choice(x, len(x)).mean() for _ in range(1000)]
                out.append(dict(version=v, signal=sig, band=b, n_videos=len(x), power_fraction=float(x.mean()),
                                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    o = pd.DataFrame(out)
    L.write_csv_atomic(Q / f"q1_band_power{'_dry' if a.dry else ''}.csv", o)
    print(o[o.band == "high"].pivot_table(index="signal", columns="version", values="power_fraction").round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"train": cmd_train, "power": cmd_power}[a.cmd](a)


if __name__ == "__main__":
    main()
