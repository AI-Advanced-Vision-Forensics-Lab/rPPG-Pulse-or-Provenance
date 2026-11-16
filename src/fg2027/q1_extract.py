#!/usr/bin/env python3
"""
q1_extract.py — Q1 traces with the EXISTING C pipeline (c_lib.extract_video, RhythmFormer on): face green / CHROM (one face box
per video), background green / CHROM (C3a region), RhythmFormer waveform; plus full-frame green / CHROM (mean over the whole
frame, cv2.mean) on the same windows. Every version is extracted with kind="real" so all versions get the same window plan
(160-frame windows at stride 60 → 3 windows per 300-frame clip; no stretching).
Output: results/fg2027/Q/extract/<version>/<key>.npz (C format + ff_green, ff_chrom)
Usage: q1_extract.py --shard i --nshards n [--dry]
"""

import argparse
import sys
import traceback

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L

Q = L.FG / "Q"
VERSIONS = ["real_full", "a", "a2", "real_crop", "b"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import torch
    L.set_determinism(); torch.set_num_threads(2)
    s = pd.read_csv(Q / "q1_sample.csv")
    if a.dry: s = s.head(2)
    jobs = [(v, r.key) for r in s.itertuples() for v in VERSIONS][a.shard::a.nshards]
    for v, k in jobs:
        src = Q / "common" / v / f"{k}.mp4"; out = Q / "extract" / v / f"{k}.npz"
        if out.exists() or not src.exists(): continue
        try:
            d = C.extract_video(str(src), "real", k, with_rf=True)
            frames, _ = C.read_frames(str(src))
            ffm = np.array([cv2.mean(f)[:3] for f in frames], np.float64)
            fg, fc = [], []
            for kk in d["windows"]:
                st = C.window_plan("real", len(frames))[kk]
                w = ffm[st:st + C.N_FRAMES]
                fg.append(w[:, 1].astype(np.float32)); fc.append(C.chrom_signal(w.astype(np.float32)))
            d["ff_green"], d["ff_chrom"] = fg, fc
            d.update(key=k, kind="fake" if v in ("a", "a2", "b") else "real")
            C.save_npz(out, d)
        except Exception:
            print("ERR", v, k, traceback.format_exc().splitlines()[-1], flush=True)
    print("extract done", a.shard)


if __name__ == "__main__":
    main()
