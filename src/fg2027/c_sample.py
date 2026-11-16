#!/usr/bin/env python3
"""
c_sample.py — C2b: build the TF sample and transcode the normalized variants.

Sample: every Celeb-real video (the TF source class; usability is decided at extraction)
        + 600 fakes per TF method, drawn per identity split in proportion to that method's
        train/val/test shares (RandomState 2027).
Variants (identical treatment of real and fake; audio dropped; native resolution kept, rounded
down to even width/height because yuv420p requires it):
  native            the original files (not copied)
  fps30             ffmpeg -vf fps=30 ... libx264 -preset medium -crf 23 -g 30 -pix_fmt yuv420p -an
                    (this already re-encodes, so it is also the 'fps30_reenc' fully normalized variant)
  reenc_native_fps  identical encoder settings, native frame rate kept
Encoder settings = the August exp5/exp5b settings (CRF 23, GOP 30, medium, yuv420p, no audio).

Usage: c_sample.py --select            -> results/fg2027/C/c2b_sample.csv
       c_sample.py --transcode VARIANT --shard i --nshards n [--dry]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L

N_PER_METHOD = 600
VF = {"fps30": "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2",
      "fps25": "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2",   # D7: 30→25 by dropping frames; no-op rate change for 25 fps fakes
      "reenc_native_fps": "scale=trunc(iw/2)*2:trunc(ih/2)*2"}
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", "-an",
       "-threads", "2"]


def select():
    v = C.tf_videos()
    rs = np.random.RandomState(2027)
    parts = [v[v.kind == "real"]]
    for m in C.TF_METHODS:
        g = v[v.method == m]
        frac = g.split.value_counts(normalize=True)
        n = {s: int(round(N_PER_METHOD * frac.get(s, 0))) for s in ("train", "val", "test")}
        n["train"] += N_PER_METHOD - sum(n.values())
        for s, k in n.items():
            gs = g[g.split == s]
            parts.append(gs.iloc[np.sort(rs.choice(len(gs), size=min(k, len(gs)), replace=False))])
    s = pd.concat(parts, ignore_index=True)
    s["relpath"] = np.where(s.kind == "real", "real/" + s.stem + ".mp4", "fake/" + s.method + "/" + s.stem + ".mp4")
    L.write_csv_atomic(C.CX / "c2b_sample.csv", s)
    print(s.groupby(["method", "split"]).size().unstack().to_string())


def transcode(variant, shard, nshards, dry):
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    if dry:
        s = C.dry_subset(s)
    if variant == "fps25":
        s = s[s.method != "EchoMimic"]                    # D7: EchoMimic is 24 fps, excluded
    s = s.iloc[shard::nshards]
    ff = C.ffmpeg_exe()
    n_ok = n_skip = n_fail = 0
    for r in s.itertuples():
        out = C.NORM_DIR / variant / r.relpath   # dry = same outputs for a 2-per-method subset
        if out.exists():
            n_skip += 1; continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.mp4")
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", r.path, "-vf", VF[variant]] + ENC + [str(tmp)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, out); n_ok += 1
        else:
            n_fail += 1
            print(f"FAIL {r.relpath}: {p.stderr[-300:]}", flush=True)
            if tmp.exists(): tmp.unlink()
    print(f"{variant} shard {shard}/{nshards}: ok {n_ok} skipped {n_skip} failed {n_fail}")
    return n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true"); ap.add_argument("--transcode")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    if a.transcode:
        sys.exit(1 if transcode(a.transcode, a.shard, a.nshards, a.dry) else 0)


if __name__ == "__main__":
    main()
