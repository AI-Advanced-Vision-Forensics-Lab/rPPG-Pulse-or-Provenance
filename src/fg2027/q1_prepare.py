#!/usr/bin/env python3
"""
q1_prepare.py — Q1 sample and LivePortrait inputs.
Sample: 200 Celeb-real videos with >= 300 frames (so every clip has 300 native frames = three 160-frame windows at stride 60;
no stretching), chosen round-robin over identities (sorted ids, sorted videos; RandomState(2027) order within an identity)
so all identities — including the identity-disjoint TEST and VAL identities — are represented and balanced.
Per video: <key>_drv.mp4 = first 300 frames, libx264 CRF 10 (near-lossless driving input), <key>_src.png = frame 0.
Outputs: results/fg2027/Q/q1_sample.csv, Q/inputs/
"""

import subprocess
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import c_train as T
import fglib as L

Q = L.FG / "Q"
NFR = 300


def main():
    Q.mkdir(parents=True, exist_ok=True); (Q / "inputs").mkdir(exist_ok=True)
    rows = []
    for p in sorted((C.CELEB / "Celeb-real").glob("*.mp4")):
        cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        if n >= NFR: rows.append(dict(key=p.stem, identity=p.stem.split("_")[0], path=str(p), n_frames=n, fps=fps))
    d = pd.DataFrame(rows)
    rs = np.random.RandomState(2027)
    pools = {i: list(g.key.values[rs.permutation(len(g))]) for i, g in sorted(d.groupby("identity"), key=lambda kv: int(kv[0][2:]))}
    pick = []
    while len(pick) < 200 and any(pools.values()):
        for i in list(pools):
            if pools[i] and len(pick) < 200: pick.append(pools[i].pop(0))
    s = d[d.key.isin(pick)].copy()
    s["split"] = [T.split_of(i) for i in s.identity]
    L.write_csv_atomic(Q / "q1_sample.csv", s.sort_values("key"))
    ff = C.ffmpeg_exe()
    for r in s.itertuples():
        drv, src = Q / "inputs" / f"{r.key}_drv.mp4", Q / "inputs" / f"{r.key}_src.png"
        if not drv.exists():
            subprocess.run([ff, "-v", "error", "-y", "-i", r.path, "-frames:v", str(NFR), "-c:v", "libx264", "-crf", "10", "-preset", "medium",
                            "-pix_fmt", "yuv420p", "-an", str(drv) + ".tmp.mp4"], check=True)
            (Q / "inputs" / f"{r.key}_drv.mp4.tmp.mp4").replace(drv)
        if not src.exists():
            cap = cv2.VideoCapture(r.path); ok, f = cap.read(); cap.release(); cv2.imwrite(str(src), f)
    print(len(s), s.split.value_counts().to_dict(), s.identity.nunique(), "identities; per identity", s.groupby("identity").size().describe()[["min", "max"]].to_dict())


if __name__ == "__main__":
    main()
