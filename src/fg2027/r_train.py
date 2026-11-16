#!/usr/bin/env python3
"""
r_train.py — R1 / R2 / R6 classifier runs on matched temporal sampling (r_lib: one window per video, frames 0..L-1,
videos with < L native frames excluded, identical video set for every signal).
spec {experiment, set: native|fps25|f_native:FS|f_native:FR|g_native, signal, cond, seed[, L]}
Splits: TF = C2 identity split (c2b split column), F2 = its strict split, FF++ = official split. PulseGuard 1D ResNet,
per-window z-score, fixed 30 epochs (night_lib.train_resnet = c_train). Validation identities are not used (except R6, which
also writes the validation-video predictions for length selection: <base>.valpreds.csv).
Outputs: C/raw/<experiment>/<protocol>[_L<len>]/resnet1d_<signal>_<cond>/s<seed>.*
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

PROTO = {"native": "tf_native", "fps25": "tf_fps25", "f_native:FS": "fs_native", "f_native:FR": "fr_native", "g_native": "ff_native",
         "res_norm": "tf_res_norm", "res25": "tf_res25"}                          # T3 (D5 / H1 under matched sampling)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); spec = json.loads(a.spec)
    torch.set_num_threads(2); L.set_determinism()
    Lw = int(spec.get("L", 160))
    if "L" in spec:      # R6: per-length set = videos >= L frames with every signal available at L (incl. RhythmFormer at L)
        vs = R.video_set(spec["set"].split(":")[0], Lw, need_rf=False, need_rf6=True)
        if spec.get("common_lens"):   # one common video set across the comparable lengths: every listed length available
            for l_ in spec["common_lens"]:
                keep = set(R.video_set(spec["set"].split(":")[0], l_, need_rf=False, need_rf6=True)); vs = {k: v for k, v in vs.items() if k in keep}
    else:
        vs = R.video_set(spec["set"].split(":")[0], Lw, need_rf=spec.get("need_rf", True))
    r = R.rows(spec["set"], spec["signal"], spec["cond"], Lw=Lw, vs=vs)
    keys = np.array([x[0] for x in r]); kinds = np.array([x[1] for x in r]); meth = np.array([x[2] for x in r]); sp = np.array([x[3] for x in r])
    X = np.stack([x[4] for x in r]).astype(np.float32); y = (kinds == "fake").astype(np.float32)
    tr, va, te = sp == "train", sp == "val", sp == "test"
    m = N.train_resnet(X[tr], y[tr], spec["seed"], epochs=1 if a.dry else 30)
    proto = PROTO[spec["set"]] + (f"_L{Lw}" if "L" in spec else "") + (f"_common{max(spec['common_lens'])}" if spec.get("common_lens") else "")
    v = N.video_table(keys[te], kinds[te], meth[te], N.predict_resnet(m, X[te]))
    cat = spec["set"].split(":")[1] if ":" in spec["set"] else ("FF" if spec["set"] == "g_native" else "TF")
    extra = dict(common_lens=spec.get("common_lens"), set=spec["set"], signal=spec["signal"], cond=spec["cond"], window_frames=Lw, n_train_videos=int(tr.sum()), n_test_videos=int(len(v)),
                 n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()),
                 sampling="one window per video (frames 0..L-1), videos with < L native frames excluded, same videos for all signals",
                 classifier="PulseGuard 1D ResNet, fixed 30 epochs; validation identities unused for training")
    aucs = N.write_run(spec["experiment"], proto, f"resnet1d_{spec['signal']}_{spec['cond']}", spec["seed"], v, extra=extra, category=cat, dry=a.dry)
    if spec.get("valpreds"):
        vv = N.video_table(keys[va], kinds[va], meth[va], N.predict_resnet(m, X[va]))
        base = L.FG / "C" / ("raw_dry" if a.dry else "raw") / spec["experiment"] / proto / f"resnet1d_{spec['signal']}_{spec['cond']}" / f"s{spec['seed']}"
        L.write_csv_atomic(str(base) + ".valpreds.csv", vv)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4), "train", int(tr.sum()), "test", len(v))


if __name__ == "__main__":
    main()
