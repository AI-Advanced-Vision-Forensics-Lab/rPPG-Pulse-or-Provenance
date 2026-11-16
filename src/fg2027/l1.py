#!/usr/bin/env python3
"""
l1.py — L1: overlap audit of the official Celeb-DF++ split (no training).

Official split: data/Celeb-DF-v3/List_of_testing_videos.txt = test; every other video in the dataset folders = train.
Parsing (filenames):
  Celeb-real   idX_NNNN.mp4                    identities {idX}; base video idX_NNNN
  YouTube-real NNNNN.mp4                       no celebrity identity
  FS / FR      idA_idB_NNNN.mp4                identities {idA, idB}; pair {idA, idB} (unordered); base real video idA_NNNN
  TF           idX_NNNN_<anything>.mp4         identities {idX} (the VoxCeleb audio-speaker id in the name is a different
                                               namespace and is not counted); source real video idX_NNNN
Checks (for every official test item, real or fake):
  (a) identity overlap   any identity of the item appears in any official TRAINING item (real or fake)
  (b) TF source overlap  test TF fake whose source real video is a training item; training TF fake whose source real video
                         is a test item
  (c) FS/FR overlap      pair: test fake whose identity pair (either order) also appears among training fakes (any FS/FR
                         method); base: test fake whose base real video idA_NNNN is a training real
  real-side            test real that is the source (TF) / base (FS/FR) video of at least one training fake
Outputs: results/fg2027/L/l1_items.csv (one row per video, all flags), l1_summary.csv (counts and % per method / category)
"""

import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import fglib as L

ROOT = L.DATA / "Celeb-DF-v3"
OUT = L.FG / "L"
RE_PAIR = re.compile(r"^(id\d+)_(id\d+)_(\d{4})$")
RE_REAL = re.compile(r"^(id\d+)_(\d{4})$")
RE_TF = re.compile(r"^(id\d+)_(\d{4})_")


def inventory():
    test = set()
    for line in (ROOT / "List_of_testing_videos.txt").read_text().split("\n"):
        if line.strip(): test.add(line.split()[1].strip())
    rows = []
    for p in sorted(ROOT.rglob("*.mp4")):
        rel = str(p.relative_to(ROOT)); parts = rel.split("/"); stem = p.stem
        if parts[0] == "Celeb-real":
            m = RE_REAL.match(stem); cat, meth, kind = "real", "Celeb-real", "real"
            ids, base, pair = {m.group(1)}, stem, None
        elif parts[0] == "YouTube-real":
            cat, meth, kind, ids, base, pair = "real", "YouTube-real", "real", set(), None, None
        else:
            cat = {"FaceSwap": "FS", "FaceReenact": "FR", "TalkingFace": "TF"}[parts[1]]; meth, kind = parts[2], "fake"
            if cat == "TF":
                m = RE_TF.match(stem); ids, base, pair = {m.group(1)}, f"{m.group(1)}_{m.group(2)}", None
            else:
                m = RE_PAIR.match(stem)
                if m is None: raise ValueError(f"unparsed FS/FR name {rel}")
                ids, base, pair = {m.group(1), m.group(2)}, f"{m.group(1)}_{m.group(3)}", "|".join(sorted([m.group(1), m.group(2)]))
        rows.append(dict(path=rel, stem=stem, kind=kind, category=cat, method=meth, ids="|".join(sorted(ids)),
                         base=base or "", pair=pair or "", split="test" if rel in test else "train"))
    d = pd.DataFrame(rows)
    missing = test - set(d.path)
    return d, missing


def audit(d):
    tr, te = d[d.split == "train"], d[d.split == "test"]
    train_ids = set(i for s in tr.ids for i in s.split("|") if i)
    train_reals = set(tr[tr.method == "Celeb-real"].stem); test_reals = set(te[te.method == "Celeb-real"].stem)
    train_pairs = set(tr[(tr.kind == "fake") & (tr.category.isin(["FS", "FR"]))].pair)
    test_pairs = set(te[(te.kind == "fake") & (te.category.isin(["FS", "FR"]))].pair)
    tr_tf_src = set(tr[(tr.category == "TF")].base); tr_fsfr_base = set(tr[tr.category.isin(["FS", "FR"])].base)
    d = d.copy()
    d["id_overlap"] = [bool(set(s.split("|")) & train_ids) if s else np.nan for s in d.ids]
    d.loc[d.split == "train", "id_overlap"] = np.nan
    isTF, isFSFR = d.category == "TF", d.category.isin(["FS", "FR"])
    d["tf_source_overlap"] = np.where(isTF & (d.split == "test"), d.base.isin(train_reals),
                              np.where(isTF & (d.split == "train"), d.base.isin(test_reals), np.nan))
    d["pair_overlap"] = np.where(isFSFR & (d.split == "test"), d.pair.isin(train_pairs),
                         np.where(isFSFR & (d.split == "train"), d.pair.isin(test_pairs), np.nan))
    d["base_overlap"] = np.where(isFSFR & (d.split == "test"), d.base.isin(train_reals),
                         np.where(isFSFR & (d.split == "train"), d.base.isin(test_reals), np.nan))
    isCR = d.method == "Celeb-real"
    d["real_is_tf_source_of_other_split"] = np.where(isCR & (d.split == "test"), d.stem.isin(tr_tf_src),
                                            np.where(isCR & (d.split == "train"), d.stem.isin(set(te[te.category == "TF"].base)), np.nan))
    d["real_is_fsfr_base_of_other_split"] = np.where(isCR & (d.split == "test"), d.stem.isin(tr_fsfr_base),
                                            np.where(isCR & (d.split == "train"), d.stem.isin(set(te[te.category.isin(["FS", "FR"])].base)), np.nan))
    return d


def summarize(d):
    out = []
    flags = ["id_overlap", "tf_source_overlap", "pair_overlap", "base_overlap", "real_is_tf_source_of_other_split", "real_is_fsfr_base_of_other_split"]
    for split in ("test", "train"):
        s = d[d.split == split]
        for level, keys in (("method", ["category", "method"]), ("category", ["category"]), ("all", [])):
            groups = s.groupby(keys) if keys else [((), s)]
            for k, g in groups:
                k = k if isinstance(k, tuple) else (k,)
                row = dict(split=split, level=level, category=k[0] if keys else "all", method=k[1] if level == "method" else "", n_items=len(g))
                for f in flags:
                    x = pd.to_numeric(g[f], errors="coerce").dropna()
                    if split == "train" and f == "id_overlap": continue
                    if len(x): row[f + "_n"] = int(x.sum()); row[f + "_pct"] = round(100 * float(x.mean()), 2); row[f + "_of"] = len(x)
                out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, missing = inventory()
    d = audit(d)
    L.write_csv_atomic(OUT / "l1_items.csv", d)
    s = summarize(d)
    L.write_csv_atomic(OUT / "l1_summary.csv", s)
    print("items", len(d), "test", int((d.split == "test").sum()), "test-list entries not found on disk:", len(missing))
    cols = [c for c in s.columns if c.endswith("_pct") or c in ("split", "level", "category", "method", "n_items")]
    print(s[s.level != "method"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
