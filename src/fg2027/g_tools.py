#!/usr/bin/env python3
"""
g_tools.py — G: FaceForensics++ (c23) extension.

Split: the official FF++ split (github.com/ondyari/FaceForensics dataset/splits/{train,val,test}.json, fetched into
results/fg2027/G/ff_official_splits/): a real video XXX belongs to the split of the pair containing XXX; a fake A_B to the
split of the pair (A, B).
  meta    G1: probe all 1,000 reals + 5 × 1,000 fakes; per-method separability vs reals → G/g1_*.csv
  sample  G2: all reals + 300 fakes per method, per split in proportion to the official split (RandomState 2027)
          → G/g_sample.csv (key, kind, method, stem, path, split)
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_meta as M
import fglib as L

G = L.FG / "G"
FF = L.DATA / "FaceForensics++"
FF_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]


def split_maps():
    sd = G / "ff_official_splits"
    pair_split, id_split = {}, {}
    for s in ("train", "val", "test"):
        for a, b in json.load(open(sd / f"{s}.json")):
            pair_split[f"{a}_{b}"] = pair_split[f"{b}_{a}"] = s
            id_split[a] = id_split[b] = s
    return pair_split, id_split


def videos():
    ps, ids = split_maps()
    rows = []
    for p in sorted((FF / "original_sequences" / "youtube" / "c23" / "videos").glob("*.mp4")):
        rows.append(dict(key=f"original__{p.stem}", kind="real", method="FF++-real", stem=p.stem, path=str(p), split=ids.get(p.stem)))
    for m in FF_METHODS:
        for p in sorted((FF / "manipulated_sequences" / m / "c23" / "videos").glob("*.mp4")):
            rows.append(dict(key=f"{m}__{p.stem}", kind="fake", method=m, stem=p.stem, path=str(p), split=ps.get(p.stem)))
    return pd.DataFrame(rows)


def meta(dry=False):
    G.mkdir(parents=True, exist_ok=True)
    v = videos()
    if dry: v = v.groupby("method").head(3)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(M.probe, v.path))
    df = v.join(pd.DataFrame(res).drop(columns="path"))
    sfx = "_dry" if dry else ""
    L.write_csv_atomic(G / f"g1_metadata{sfx}.csv", df)
    real = df[df.kind == "real"]
    long = []
    for m in FF_METHODS:
        s = M.separability(pd.concat([df[df.method == m], real], ignore_index=True))
        s.insert(0, "method", m); long.append(s)
    long = pd.concat(long, ignore_index=True)
    L.write_csv_atomic(G / f"g1_separability_by_method{sfx}.csv", long)
    mat = long.assign(cell=long.flag.replace("", "·").fillna("·")).pivot_table(index="method", columns="field", values="cell",
                                                                               aggfunc="first").reset_index()
    L.write_csv_atomic(G / f"g1_separability_matrix{sfx}.csv", mat)
    summ = df.groupby("method").agg(n=("key", "size"), codec=("codec", lambda x: "; ".join(f"{k}:{c}" for k, c in x.value_counts().head(3).items())),
                                    fps=("fps", lambda x: "; ".join(f"{k}:{c}" for k, c in x.value_counts().head(3).items())),
                                    width=("width", "median"), height=("height", "median"), stream_kbps=("stream_kbps", "median"),
                                    kf_interval=("kf_interval_mean", "median"), has_audio=("has_audio", "mean")).reset_index()
    L.write_csv_atomic(G / f"g1_summary{sfx}.csv", summ)
    print(mat.to_string(index=False)); print(summ.to_string(index=False))


def sample():
    G.mkdir(parents=True, exist_ok=True)
    v = videos()
    assert v.split.notna().all(), "video without official split"
    rs = np.random.RandomState(2027)
    parts = [v[v.kind == "real"]]
    for m in FF_METHODS:
        g = v[v.method == m]
        frac = g.split.value_counts(normalize=True)
        n = {s: int(round(300 * frac.get(s, 0))) for s in ("train", "val", "test")}
        n["train"] += 300 - sum(n.values())
        for s, k in n.items():
            gs = g[g.split == s]
            parts.append(gs.iloc[np.sort(rs.choice(len(gs), size=min(k, len(gs)), replace=False))])
    out = pd.concat(parts, ignore_index=True)
    L.write_csv_atomic(G / "g_sample.csv", out)
    print(out.groupby(["method", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    {"meta": lambda: meta("--dry" in sys.argv), "sample": sample}[sys.argv[1]]()
