#!/usr/bin/env python3
"""
f_tools.py — F1 metadata and F2 sample for the face-swap (8 incl. Celeb-DF-v2) and reenactment (7) methods.

  meta    F1: c_meta.probe() on every FS/FR video (8 threads); per-method separability vs Celeb-real for
          ALL 22 methods (TF rows reuse C/c2a_metadata_original.csv) → F/f1_metadata_fsfr.csv,
          F/f1_separability_by_method.csv (long), F/f1_separability_matrix.csv (method × field flag)
  sample  F2: all 590 Celeb-real + 600 fakes per FS/FR method from the STRICT split
          (data/dataset_split_iddisj22_strict.csv; excluded fakes are never drawn), only fakes with a stored
          Paper-1 RhythmFormer waveform and a raw video. Every strict-TEST fake is taken (55 per method,
          183 Celeb-DF-v2), the rest of the 600 is drawn from train/val in proportion (RandomState 2027).
          → F/f_sample.csv
"""

import sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import c_meta as M
import fglib as L

F = L.FG / "F"
FSFR = [m for c, m in L.METHOD_ORDER if c in ("FS", "FR")]


def fsfr_videos():
    rows = []
    for m in FSFR:
        d = C.CELEB / "Celeb-synthesis" / L.CAT_DIR[L.CAT_OF[m]] / m
        for p in sorted(d.glob("*.mp4")):
            rows.append(dict(key=f"{m}__{p.stem}", kind="fake", method=m, stem=p.stem, path=str(p)))
    return pd.DataFrame(rows)


def meta(dry=False):
    F.mkdir(parents=True, exist_ok=True)
    v = fsfr_videos()
    if dry: v = v.groupby("method").head(3)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(M.probe, v.path))
    df = v.join(pd.DataFrame(res).drop(columns="path"))
    L.write_csv_atomic(F / f"f1_metadata_fsfr{'_dry' if dry else ''}.csv", df)
    tf = pd.read_csv(C.CX / "c2a_metadata_original.csv")
    real = tf[tf.method == "Celeb-real"]
    allm = pd.concat([df, tf[(tf.kind == "fake")]], ignore_index=True)
    long = []
    for m in L.ALL_METHODS:
        g = allm[allm.method == m]
        if not len(g): continue
        s = M.separability(pd.concat([g, real], ignore_index=True))
        s.insert(0, "method", m); s.insert(1, "category", L.CAT_OF[m])
        long.append(s)
    long = pd.concat(long, ignore_index=True)
    L.write_csv_atomic(F / f"f1_separability_by_method{'_dry' if dry else ''}.csv", long)
    mat = long.assign(cell=long.flag.replace("", "·").fillna("·")).pivot_table(index=["category", "method"], columns="field",
                                                                               values="cell", aggfunc="first").reset_index()
    L.write_csv_atomic(F / f"f1_separability_matrix{'_dry' if dry else ''}.csv", mat)
    print(mat.to_string(index=False))


def sample():
    F.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(L.DATA / "dataset_split_iddisj22_strict.csv")
    sp = sp[(sp["class"] == "fake") & sp.method.isin(FSFR)].copy()
    sp["stem"] = sp.video_id.str.split("__").str[1]
    sp["path"] = [str(C.CELEB / "Celeb-synthesis" / L.CAT_DIR[L.CAT_OF[m]] / m / f"{s}.mp4") for m, s in zip(sp.method, sp.stem)]
    rf = C.DATA / "waveforms" / "CelebDF"
    sp["ok"] = [ (rf / L.CAT_DIR[L.CAT_OF[m]] / m / f"{s}.npy").exists() and __import__("os").path.exists(p)
                 for m, s, p in zip(sp.method, sp.stem, sp.path)]
    sp = sp[sp.ok]
    rs = np.random.RandomState(2027)
    parts = []
    for m in FSFR:
        g = sp[sp.method == m]
        te = g[g.split == "test"]
        rest = 600 - min(len(te), 600)
        tv = g[g.split.isin(["train", "val"])]
        frac = tv.split.value_counts(normalize=True)
        n_tr = int(round(rest * frac.get("train", 0))); n_va = rest - n_tr
        pick = [te.iloc[:600]]
        for s_, n in (("train", n_tr), ("val", n_va)):
            gs = tv[tv.split == s_]
            pick.append(gs.iloc[np.sort(rs.choice(len(gs), size=min(n, len(gs)), replace=False))])
        parts.append(pd.concat(pick))
    fk = pd.concat(parts)
    fk = pd.DataFrame(dict(key=fk.video_id, kind="fake", method=fk.method, stem=fk.stem, path=fk.path,
                           identity=fk.identities.str.split("|").str[0], split=fk.split, category=fk.method.map(L.CAT_OF)))
    re = C.tf_videos(); re = re[re.kind == "real"].drop(columns=[c for c in ("relpath",) if c in re])
    re["category"] = "real"
    out = pd.concat([re[["key", "kind", "method", "stem", "path", "identity", "split", "category"]], fk], ignore_index=True)
    L.write_csv_atomic(F / "f_sample.csv", out)
    print(out.groupby(["method", "split"]).size().unstack().fillna(0).astype(int).to_string())


if __name__ == "__main__":
    {"meta": lambda: meta("--dry" in sys.argv), "sample": sample}[sys.argv[1]]()
