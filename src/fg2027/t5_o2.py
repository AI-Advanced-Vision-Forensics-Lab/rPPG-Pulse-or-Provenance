#!/usr/bin/env python3
"""
t5_o2.py — T5: o2.py under MATCHED temporal sampling: identical except the CLIP features are the window-0 features of the T1
store (frames 0, 16, …, 144; T/feat/celeb/<video>.npz, status ok = >= 160 frames) instead of the whole-video Paper-2 store.
Run through t_root.py (outputs in T/root/O).

Original description (o2.py):
o2.py — O2: content-overlap evidence for the official Celeb-DF++ split (no training).

For every official-test fake whose source (TF) or base (FS/FR, idA_NNNN) real video is an official-TRAINING Celeb-real
video (L1 flags), CLIP ViT-L/14 cosine similarity (Paper-2 feature store, 10-frame mean embedding) between the test fake and
  (a) its own source / base training real
  (b) the mean over 20 random training Celeb-real videos of OTHER identities
  (c) the mean over 20 random training Celeb-real videos of the SAME identity but a different video (fewer if the identity
      has fewer; fakes with none are left out of (c))
Random draws: RandomState(2027 + row index). Per category (TF, FS, FR): distributions, AUC of (a) vs (b) and (a) vs (c)
(does the own source/base video look more similar than other videos?), with 1,000-resample bootstrap CIs.
Outputs: O/o2_similarities.csv, O/o2_summary.csv (figure fig_O2_content_overlap via night_figs/figures.py)
"""

import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fglib as L

OD = L.FG / "O"
TRUE = ("1.0", "True", "1")


def main(dry):
    FEAT = L.DATA / "results" / "fg2027" / "T" / "feat" / "celeb"
    ok_keys = {p.stem for p in FEAT.glob("*.npz") if str(np.load(p)["status"]) == "ok"}
    man = pd.DataFrame(index=sorted(ok_keys))                        # matched store: videos with a window-0 feature
    it = pd.read_csv(L.FG / "L" / "l1_items.csv", keep_default_na=False, dtype=str)
    it["vid"] = [s if k == "real" else f"{m}__{s}" for s, k, m in zip(it.stem, it.kind, it.method)]
    feats = {}
    def f(v):
        if v not in feats:
            x = np.load(FEAT / f"{v}.npz")["clip"].astype(np.float32).reshape(-1); feats[v] = x / np.linalg.norm(x)
        return feats[v]
    trr = it[(it.split == "train") & (it.method == "Celeb-real")]
    trr = trr[trr.vid.isin(man.index)]
    by_id = trr.groupby("ids").vid.apply(list).to_dict()
    allr = trr.vid.tolist(); rid = dict(zip(trr.vid, trr.ids))
    tf_ = it[(it.split == "test") & (it.kind == "fake") & (((it.category == "TF") & it.tf_source_overlap.isin(TRUE)) |
                                                          (it.category.isin(["FS", "FR"]) & it.base_overlap.isin(TRUE)))]
    tf_ = tf_[tf_.vid.isin(man.index) & tf_.base.isin(man.index)]
    if dry: tf_ = tf_.groupby("method").head(5)
    rows = []
    for i, r in enumerate(tf_.itertuples()):
        rs = np.random.RandomState(2027 + i)
        q = f(r.vid); own = r.base; idn = rid.get(own, r.base.split("_")[0])
        other = [v for v in allr if rid[v] != idn]
        same = [v for v in by_id.get(idn, []) if v != own]
        sb = np.mean([q @ f(v) for v in rs.choice(other, min(20, len(other)), replace=False)])
        sc = np.mean([q @ f(v) for v in rs.choice(same, min(20, len(same)), replace=False)]) if same else np.nan
        rows.append(dict(key=r.vid, category=r.category, method=r.method, base=own, sim_own=float(q @ f(own)), sim_other_identity=float(sb),
                         sim_same_identity_other_video=float(sc), n_same_identity=len(same)))
    d = pd.DataFrame(rows)
    OD.mkdir(parents=True, exist_ok=True)
    sfx = "_dry" if dry else ""
    L.write_csv_atomic(OD / f"o2_similarities{sfx}.csv", d)
    out = []
    for cat in ("TF", "FS", "FR", "all"):
        g = d if cat == "all" else d[d.category == cat]
        row = dict(category=cat, n=len(g))
        for col in ("sim_own", "sim_other_identity", "sim_same_identity_other_video"):
            x = g[col].dropna(); row[f"{col}_median"] = x.median(); row[f"{col}_q25"] = x.quantile(.25); row[f"{col}_q75"] = x.quantile(.75)
        for comp in ("sim_other_identity", "sim_same_identity_other_video"):
            gg = g[["sim_own", comp]].dropna()
            y = np.r_[np.ones(len(gg)), np.zeros(len(gg))]; s = np.r_[gg.sim_own.values, gg[comp].values]
            a = roc_auc_score(y, s); rs = np.random.RandomState(2027); n = len(gg); bs = []
            for _ in range(100 if dry else 1000):
                ix = rs.choice(n, n)
                bs.append(roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[gg.sim_own.values[ix], gg[comp].values[ix]]))
            row[f"auc_own_vs_{comp}"] = a; row[f"auc_own_vs_{comp}_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
            row[f"frac_own_higher_than_{comp}"] = float((gg.sim_own > gg[comp]).mean())
        out.append(row)
    O = pd.DataFrame(out)
    L.write_csv_atomic(OD / f"o2_summary{sfx}.csv", O)
    print(O.round(3).T.to_string())
    # figure: night_figs.o2 (combined figures + FIGURES.md via figures.py)

if __name__ == "__main__":
    main("--dry" in sys.argv)
