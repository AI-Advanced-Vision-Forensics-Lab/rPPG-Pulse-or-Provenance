#!/usr/bin/env python3
"""
d_transcode.py — new video sets for D4 / D5 (same fixed encode as C2b: libx264 CRF 23, GOP 30,
preset medium, yuv420p, no audio; -threads 1 to respect the 2-process cap while E2 runs).

  yt_fps30   YouTube-real, 30 fps + fixed encode (the C2b fps30 recipe)       → data/normalized_tf/yt_fps30/real/
  res_norm   C2b sample: per video ONE face box (BlazeFace, 1.5x square, the green/CHROM box rule,
             detected on the first 30 frames), every frame cropped to it, resized to 256x256
             (INTER_AREA), piped as raw RGB at the native fps, then fps=30 + fixed encode
                                                                               → data/normalized_tf/res_norm/{real,fake/<method>}/
Usage: d_transcode.py SET --shard i --nshards n [--dry]
"""

import argparse
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C

ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", "-an", "-threads", "1"]


def yt_list():
    return [(p.stem, str(p), f"real/{p.name}") for p in sorted((C.CELEB / "YouTube-real").glob("*.mp4"))]


def res_norm(src, tmp, out_fps=30):
    frames, fps = C.read_frames(src)
    win = C.select_window(frames, 0) or frames
    box = C.detect_bbox(win)
    if box is None:
        return "no_face"
    x1, y1, x2, y2 = box
    p = subprocess.Popen([C.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", "256x256", "-r", f"{fps:.6f}", "-i", "-", "-vf", f"fps={out_fps}"] + ENC + [str(tmp)],
                         stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        p.stdin.write(cv2.resize(f[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA).tobytes())
    p.stdin.close(); err = p.stderr.read().decode()[-300:]; p.wait()
    return "ok" if p.returncode == 0 else f"ffmpeg:{err}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("set")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.set == "yt_fps30":
        jobs = yt_list()
    else:
        s = pd.read_csv(C.CX / "c2b_sample.csv")
        if a.set == "res25" or a.set.startswith("fps25_crf"):
            s = s[s.method != "EchoMimic"]                # H1 / J6: EchoMimic (24 fps) excluded
        if a.dry: s = C.dry_subset(s)
        if a.set.startswith("fps25_crf"):                  # J6: re-encode the fps25 files at a higher CRF
            jobs = [(r.key, str(C.NORM_DIR / "fps25" / r.relpath), r.relpath) for r in s.itertuples()]
        else:
            jobs = [(r.key, r.path, r.relpath) for r in s.itertuples()]
    if a.dry: jobs = jobs[:14] if a.set == "res_norm" else jobs[:3]
    n_ok = n_fail = 0
    for key, src, rel in jobs[a.shard::a.nshards]:
        out = C.NORM_DIR / a.set / rel
        if out.exists(): continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.mp4")
        if a.set.startswith("fps25_crf"):
            crf = a.set.split("crf")[1]
            enc = ENC.copy(); enc[enc.index("-crf") + 1] = crf
            r = subprocess.run([C.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"] + enc + [str(tmp)], capture_output=True, text=True)
            st = "ok" if r.returncode == 0 else f"ffmpeg:{r.stderr[-300:]}"
        elif a.set == "res25":
            st = res_norm(src, tmp, out_fps=25)
        elif a.set == "yt_fps30":
            r = subprocess.run([C.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                                "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2"] + ENC + [str(tmp)], capture_output=True, text=True)
            st = "ok" if r.returncode == 0 else f"ffmpeg:{r.stderr[-300:]}"
        else:
            st = res_norm(src, tmp)
        if st == "ok" and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, out); n_ok += 1
        else:
            n_fail += 1; print(f"FAIL {key}: {st}", flush=True)
            if tmp.exists(): tmp.unlink()
    print(f"{a.set} shard {a.shard}: ok {n_ok} failed {n_fail}")


if __name__ == "__main__":
    main()
