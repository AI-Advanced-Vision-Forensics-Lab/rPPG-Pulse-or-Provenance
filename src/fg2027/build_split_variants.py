#!/usr/bin/env python3
"""
build_split_variants.py — strict and appearance identity splits (FG 2027).

Same 41/9/9 identity partition and 9 test IDs as every existing split.
Face-swap / face-reenactment fakes are named idA_idB_NNNN (two celebrities);
talking-face fakes carry one celebrity (the idXXXXX VoxCeleb audio token is ignored).

  strict:     a fake is kept in split S only if ALL its celebrity IDs are in S;
              fakes spanning splits are excluded.
  appearance: face-swap fakes follow the strict rule; face-reenactment fakes are
              assigned by idA only (CLIP places 98.8% of FR fakes nearer idA).
  Reals:      unchanged (Celeb-real by identity, YouTube-real -> train).

Writes NEW files only (originals untouched):
  data/dataset_split_iddisj22_{strict,appearance}.csv   all 22 methods, video level
  data/dataset_split{,_full,_full59,_30fps}_{strict,appearance}.csv
  data/results/fg2027/split_variant_counts.csv
"""

import re
from pathlib import Path

import pandas as pd

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import rppg_paths as RP   # release: paths from configs/paths.json
DATA_ROOT = RP.DATA
SYN       = DATA_ROOT / "Celeb-DF-v3" / "Celeb-synthesis"
OUT_DIR   = DATA_ROOT / "results" / "fg2027"

TEST_IDS = {'id0', 'id4', 'id6', 'id11', 'id13', 'id16', 'id23', 'id27', 'id54'}
VAL_IDS  = {'id8', 'id12', 'id19', 'id22', 'id34', 'id42', 'id44', 'id52', 'id56'}
CELEB_IDS = {p.stem.split('_')[0] for p in (DATA_ROOT / "Celeb-DF-v3" / "Celeb-real").glob("*.mp4")}
assert len(CELEB_IDS) == 59

METHOD_CATEGORY = {p.name: c for c in ("FaceSwap", "FaceReenact", "TalkingFace")
                   for p in (SYN / c).iterdir()}
PROTOCOLS = ("strict", "appearance")
EXISTING  = ["dataset_split.csv", "dataset_split_full.csv",
             "dataset_split_full59.csv", "dataset_split_30fps.csv"]


def id_split(i):
    return 'test' if i in TEST_IDS else 'val' if i in VAL_IDS else 'train'


def celeb_ids(stem):
    """Celebrity IDs in a fake stem, in order (VoxCeleb idXXXXX tokens dropped)."""
    ids = [t for t in re.findall(r"id\d+", stem) if t in CELEB_IDS]
    assert ids and ids[0] == stem.split('_')[0], stem
    return ids


def assign(method, stem, protocol):
    """Split for a fake under a protocol, or None if excluded."""
    ids = celeb_ids(stem)
    if protocol == "appearance" and METHOD_CATEGORY[method] == "FaceReenact":
        return id_split(ids[0])
    splits = {id_split(i) for i in ids}
    return splits.pop() if len(splits) == 1 else None


def build_iddisj22():
    """Video-level split for the full 22-method Celeb-DF++ corpus."""
    rows = []
    for method, cat in METHOD_CATEGORY.items():
        for p in sorted((SYN / cat / method).glob("*.mp4")):
            rows.append(dict(video_id=f"{method}__{p.stem}", cls="fake", category=cat, method=method,
                             identities="|".join(celeb_ids(p.stem)), loose=id_split(p.stem.split('_')[0]),
                             **{pr: assign(method, p.stem, pr) for pr in PROTOCOLS}))
    for src in ("Celeb-real", "YouTube-real"):
        for p in sorted((DATA_ROOT / "Celeb-DF-v3" / src).glob("*.mp4")):
            ident = p.stem.split('_')[0] if p.stem.startswith('id') else ""
            sp = id_split(ident) if ident else "train"
            rows.append(dict(video_id=p.stem, cls="real", category=src, method="real",
                             identities=ident, loose=sp, **{pr: sp for pr in PROTOCOLS}))
    return pd.DataFrame(rows).rename(columns={"cls": "class"})


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full = build_iddisj22()

    counts = []
    for pr in PROTOCOLS:
        out = DATA_ROOT / f"dataset_split_iddisj22_{pr}.csv"
        assert not out.exists(), f"{out} exists — refusing to overwrite"
        kept = full[full[pr].notna()]
        kept[["video_id", "class", "category", "method", "identities", pr]] \
            .rename(columns={pr: "split"}).to_csv(out, index=False)
        print(f"  wrote {out.name}: {len(kept)} rows ({(full[pr].isna()).sum()} fakes excluded)")

        fk = full[full["class"] == "fake"]
        for (cat, m), g in fk.groupby(["category", "method"]):
            for sp in ("train", "val", "test"):
                n_loose = int((g.loose == sp).sum()); n_kept = int((g[pr] == sp).sum())
                counts.append(dict(protocol=pr, category=cat, method=m, split=sp,
                                   loose=n_loose, kept=n_kept,
                                   moved_in=int(((g[pr] == sp) & (g.loose != sp)).sum()),
                                   dropped=int(((g.loose == sp) & (g[pr] != sp)).sum())))

        # strict/appearance versions of the existing split CSVs
        for name in EXISTING:
            src = pd.read_csv(DATA_ROOT / name)
            out = DATA_ROOT / name.replace(".csv", f"_{pr}.csv")
            assert not out.exists(), f"{out} exists — refusing to overwrite"
            is_fake = src["class"] != "real"
            method = src.video_id.str.split("__").str[0]
            stem = src.video_id.str.split("__").str[1]
            new = [assign(m, s, pr) if f else sp
                   for f, m, s, sp in zip(is_fake, method, stem, src.split)]
            keep = pd.Series([n is not None for n in new], index=src.index)
            # kept rows must keep their original split (same partition, rule only drops)
            moved = sum(1 for n, sp, k in zip(new, src.split, keep) if k and n != sp)
            src[keep].to_csv(out, index=False)
            print(f"  wrote {out.name}: kept {int(keep.sum())}/{len(src)}  dropped {int((~keep).sum())}  "
                  f"split changed {moved}")

    pd.DataFrame(counts).to_csv(OUT_DIR / "split_variant_counts.csv", index=False)
    print(f"  wrote {OUT_DIR / 'split_variant_counts.csv'}")


if __name__ == "__main__":
    main()
