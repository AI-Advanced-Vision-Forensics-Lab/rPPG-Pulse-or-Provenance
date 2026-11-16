#!/usr/bin/env python3
"""
q1_common.py — Q1: pass every video through one identical pipeline, then check metadata (C2a).

Versions (all 300 frames, from the same 200 Celeb-real clips):
  real_full  original Celeb-real video, first 300 frames          → full-frame set (compared with a, a2)
  a          LivePortrait, source = first frame, paste-back ON     → full-frame set
  a2         LivePortrait, video-to-video, paste-back ON           → full-frame set
  real_crop  real frames warped with LivePortrait's own source crop (q1_lp_realcrop.py) → crop set (compared with b)
  b          LivePortrait, paste-back OFF (512×512 generated crop)  → crop set
Common pipeline: decode (OpenCV) → resize to the set's common resolution (full-frame set 640×360, INTER_AREA; crop set 512×512)
→ re-encode with fixed settings: libx264 -preset medium -crf 23 -g 30 -pix_fmt yuv420p, no audio, at the source real's native
frame rate (the sample's fps). Output: results/fg2027/Q/common/<version>/<key>.mp4
meta: c_meta.probe on every common video; separability (C2a rule) for real_full vs a, real_full vs a2, real_crop vs b.
Usage: q1_common.py encode --shard i --nshards n [--dry] ; q1_common.py meta [--dry]
"""

import argparse
import subprocess
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import c_meta as CM
import fglib as L

Q = L.FG / "Q"
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", "-an"]
SIZE = {"real_full": (640, 360), "a": (640, 360), "a2": (640, 360), "real_crop": (512, 512), "b": (512, 512)}
PAIRS = {"a": ("real_full", "a"), "a2": ("real_full", "a2"), "b": ("real_crop", "b")}


def src_path(version, r):
    if version == "real_full": return r.path
    return str(Q / "gen" / version / f"{r.key}.mp4")


def encode(version, r):
    out = Q / "common" / version / f"{r.key}.mp4"
    if out.exists(): return "exists"
    sp = src_path(version, r)
    cap = cv2.VideoCapture(sp)
    if not cap.isOpened(): return "missing"
    w, h = SIZE[version]; out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_name(out.name + ".tmp.mp4")
    p = subprocess.Popen([C.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{r.fps}",
                          "-i", "-"] + ENC + ["-r", f"{r.fps}", str(tmp)], stdin=subprocess.PIPE)
    n = 0
    while n < 300:
        ok, f = cap.read()
        if not ok: break
        p.stdin.write(np.ascontiguousarray(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)).tobytes()); n += 1
    cap.release(); p.stdin.close(); p.wait()
    if p.returncode != 0 or n < 160: return f"fail n={n}"
    tmp.replace(out); return f"ok n={n}"


def cmd_encode(a):
    s = pd.read_csv(Q / "q1_sample.csv")
    if a.dry: s = s.head(3)
    s = s.iloc[a.shard::a.nshards]
    st = {}
    for r in s.itertuples():
        for v in SIZE:
            st[(r.key, v)] = encode(v, r)
    bad = {k: v for k, v in st.items() if not (v.startswith("ok") or v == "exists")}
    print(f"encode shard {a.shard}: {len(st) - len(bad)} ok, {len(bad)} not: {list(bad.items())[:5]}")


def cmd_meta(a):
    s = pd.read_csv(Q / "q1_sample.csv")
    if a.dry: s = s.head(3)
    rows = []
    for r in s.itertuples():
        for v in SIZE:
            p = Q / "common" / v / f"{r.key}.mp4"
            if p.exists(): rows.append(dict(key=r.key, version=v, **CM.probe(str(p))))
    d = pd.DataFrame(rows)
    sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(Q / f"q1_metadata{sfx}.csv", d)
    out = []
    for mode, (rv, fv) in PAIRS.items():
        x = d[d.version.isin([rv, fv])].assign(kind=lambda t: np.where(t.version == fv, "fake", "real"))
        if x.kind.nunique() < 2: continue
        sep = CM.separability(x).assign(comparison=f"{rv} vs {fv}")
        out.append(sep)
    o = pd.concat(out) if out else pd.DataFrame()
    L.write_csv_atomic(Q / f"q1_separability{sfx}.csv", o)
    if len(o): print(o[o.flag.fillna("") != ""][["comparison", "field", "flag"]].to_string(index=False) or "no separating field")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"encode": cmd_encode, "meta": cmd_meta}[a.cmd](a)


if __name__ == "__main__":
    main()
