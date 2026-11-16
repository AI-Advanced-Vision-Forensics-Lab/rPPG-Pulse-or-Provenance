#!/usr/bin/env python3
"""
r_extract.py — per-frame colour means for the review stages (R1, R2, R6), from the start of every video.

For each video of a sample: decode the first N frames (N = 160, or 320 for fps25 / g_native so R6 can use longer windows),
one BlazeFace box per video exactly as C (c_lib.detect_bbox on the first 160-frame window), the C3a background region of that
box (corner patch or everything outside the box), and the whole frame. Stored per frame (float64 means, as c_lib.rgb_means):
rgb_face, rgb_bg, rgb_ff (n × 3), plus n_read (frames decoded, capped at N), the file fps, bg_mode and status.
Traces (CHROM, green, POS) are computed from these arrays for any window starting at frame 0 (r_lib.py); with the same box
and frames, CHROM / green of frames 0–159 equal the stored C window-0 traces (checked in r_lib.check).
Sets: native, fps25, fps30-free list as C: native/fps25 = C2 sample (fps25 without EchoMimic); f_native = F2; g_native = G;
yt_native = the 300 YouTube-real videos. Output: results/fg2027/R/extract/<set>/<key>.npz
Usage: r_extract.py --set S --shard i --nshards n [--dry]
"""

import argparse
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L

RD = L.FG / "R"
NMAX = {"fps25": 320, "g_native": 320}


def jobs(set_name):
    if set_name == "f_native":
        s = pd.read_csv(L.FG / "F" / "f_sample.csv"); return [(r.key, r.kind, r.path) for r in s.itertuples()]
    if set_name == "g_native":
        s = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}); return [(r.key, r.kind, r.path) for r in s.itertuples()]
    if set_name == "yt_native":
        return [(p.stem, "real", str(p)) for p in sorted((C.CELEB / "YouTube-real").glob("*.mp4"))]
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    if set_name in ("fps25", "res25"): s = s[s.method != "EchoMimic"]          # res25 (T3) is built from fps25
    return [(r.key, r.kind, r.path if set_name == "native" else str(C.NORM_DIR / set_name / r.relpath)) for r in s.itertuples()]


def means(frames, box, outside=False):
    x1, y1, x2, y2 = box
    n_in = (y2 - y1) * (x2 - x1); out = np.zeros((len(frames), 3), np.float64)
    for i, f in enumerate(frames):
        inner = np.array(cv2.sumElems(f[y1:y2, x1:x2])[:3])
        if outside:
            out[i] = (np.array(cv2.sumElems(f)[:3]) - inner) / max(f.shape[0] * f.shape[1] - n_in, 1)
        else:
            out[i] = inner / max(n_in, 1)
    return out


def extract(path, n_max):
    frames, fps = C.read_frames(path, max_frames=n_max)
    n = len(frames)
    if n < C.MIN_FRAMES: return dict(status=f"too_short:{n}", n_read=n, fps=fps)
    win0 = C.select_window(frames, 0)
    box = C.detect_bbox(win0)
    if box is None: return dict(status="no_face", n_read=n, fps=fps)
    h, w = frames[0].shape[:2]
    mode, bb = C.background_region(box, h, w)
    return dict(status="ok", n_read=n, fps=fps, bg_mode=mode, box=np.array(box), rgb_face=means(frames, box),
                rgb_bg=means(frames, bb, outside=(mode == "outside_box")), rgb_ff=np.array([cv2.mean(f)[:3] for f in frames], np.float64))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    js = jobs(a.set)
    if a.dry: js = js[:6] + [j for j in js if j[1] == "real"][:4]
    js = js[a.shard::a.nshards]
    od = RD / "extract" / a.set; od.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); ok = bad = 0
    for i, (key, kind, path) in enumerate(js):
        o = od / f"{key}.npz"
        if o.exists(): continue
        if not os.path.exists(path): print("missing", path, flush=True); continue
        try:
            d = extract(path, NMAX.get(a.set, C.N_FRAMES))
        except Exception as e:
            d = dict(status=f"error:{type(e).__name__}:{str(e)[:80]}", n_read=0, fps=0.0)
        d.update(key=key, kind=kind)
        tmp = o.with_name(o.name + ".tmp.npz"); np.savez(tmp, **{k: np.asarray(v) for k, v in d.items()}); tmp.replace(o)
        ok += d["status"] == "ok"; bad += d["status"] != "ok"
        if (i + 1) % 200 == 0: print(f"[{a.set} {a.shard}] {i + 1}/{len(js)} ok={ok} bad={bad} {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"[{a.set} {a.shard}] DONE ok={ok} bad={bad} {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    try: main()
    except Exception: traceback.print_exc(); sys.exit(1)
