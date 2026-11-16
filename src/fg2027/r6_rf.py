#!/usr/bin/env python3
"""
r6_rf.py — R6(c): RhythmFormer waveforms for windows of 80, 128, 160, 240 and 320 frames, each starting at frame 0, for the
TF fps25 and FF++ samples. Same code as the C pipeline (c_lib.rf_waveform: BlazeFace box on the window's first frames,
128×128 crops, clip z-score, UBFC_cross RhythmFormer); a length is computed only when the video has at least that many
native frames (no stretching). RhythmFormer accepts all five lengths without retraining (checked), but its checkpoint was
trained on 160-frame chunks at 30 fps (UBFC-rPPG_PURE_RHYTHMFORMER.yaml CHUNK_LENGTH: 160, FS: 30).
Output: results/fg2027/R/r6_rf/<set>/<key>.npz with rppg_L<len> arrays.   Usage: r6_rf.py --set fps25|g_native --shard i --nshards n [--dry]
"""

import argparse
import sys
import traceback

sys.dont_write_bytecode = True
import numpy as np

import c_lib as C
import fglib as L
import r_extract as RX

LENS = (80, 128, 160, 240, 320)
OD = L.FG / "R" / "r6_rf"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import torch
    L.set_determinism(); torch.set_num_threads(2)
    js = RX.jobs(a.set)
    if a.dry: js = js[:4] + [j for j in js if j[1] == "real"][:3]
    js = js[a.shard::a.nshards]
    od = OD / a.set; od.mkdir(parents=True, exist_ok=True)
    for key, kind, path in js:
        o = od / f"{key}.npz"
        if o.exists(): continue
        try:
            frames, fps = C.read_frames(path, max_frames=max(LENS)); n = len(frames); out = dict(n_read=np.int32(n), fps=np.float32(fps))
            for Lw in LENS:
                if n < Lw: continue
                try: out[f"rppg_L{Lw}"] = C.rf_waveform(frames[:Lw], "cuda")[0]
                except ValueError: pass
        except Exception as e:
            out = dict(n_read=np.int32(0), fps=np.float32(0), error=np.array(str(e)[:100]))
        tmp = o.with_name(o.name + ".tmp.npz"); np.savez(tmp, key=key, kind=kind, **out); tmp.replace(o)
    print("r6_rf done", a.set, a.shard)


if __name__ == "__main__":
    try: main()
    except Exception: traceback.print_exc(); sys.exit(1)
