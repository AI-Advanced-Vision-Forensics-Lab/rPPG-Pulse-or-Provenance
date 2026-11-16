#!/usr/bin/env python3
"""
install_splits.py - write the split and sample lists in splits/ to the locations the pipeline reads, with absolute video paths
under data_root (configs/paths.json):

  <data_root>/dataset_split_iddisj22_strict.csv          Celeb-DF++ strict identity-disjoint split (kept videos only)
  <results_root>/C/c2b_sample.csv                        talking-face sample (C2b)
  <results_root>/F/f_sample.csv                          face-swap / face-reenactment sample (F2)
  <results_root>/G/g_sample.csv                          FaceForensics++ sample (G2, official split)
  <results_root>/G/ff_official_splits/{train,val,test}.json   official FF++ pairs
  <results_root>/Q/q1_sample.csv                         self-reenactment clips (Q1 / T6)
  <results_root>/L/l1_items.csv                          official Celeb-DF++ split items with overlap flags (Table VII)

Existing files are not overwritten unless --force is given. Use this instead of re-drawing the samples, so the exact videos
of the paper are used.

Usage: python scripts/install_splits.py [--force] [--check]
  --check  also verify that every listed video exists under data_root
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import rppg_paths as RP  # noqa: E402

SP = REPO / "splits"
CATEGORY = {"FS": "FaceSwap", "FR": "FaceReenact", "TF": "TalkingFace"}


def write(df_or_text, dst, force):
    if dst.exists() and not force:
        print(f"exists, kept: {dst}"); return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(df_or_text, pd.DataFrame): df_or_text.to_csv(dst, index=False)
    else: dst.write_text(df_or_text)
    print(f"wrote {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    s = pd.read_csv(SP / "celebdfpp_strict_identity_split.csv", dtype=str, keep_default_na=False)
    s = s[s.split != "excluded"]
    real = s.category == "real"
    out = pd.DataFrame(dict(video_id=s.video_id, **{"class": s.label},
                            category=s.category.map(CATEGORY).where(~real, s.method),
                            method=s.method.where(~real, "real"), identities=s.identities, split=s.split))
    write(out, RP.DATA / "dataset_split_iddisj22_strict.csv", a.force)

    for src, dst in (("c2b_tf_sample.csv", "C/c2b_sample.csv"), ("f2_fsfr_sample.csv", "F/f_sample.csv"),
                     ("g2_ff_sample.csv", "G/g_sample.csv"), ("q1_selfreenact_sample.csv", "Q/q1_sample.csv")):
        d = pd.read_csv(SP / "samples" / src, dtype=str, keep_default_na=False)          # strings: values are written back unchanged
        d["path"] = [str(RP.DATA / p) for p in d.path]
        if a.check:
            miss = [p for p in d.path if not Path(p).exists()]
            print(f"{src}: {len(d)} videos, {len(miss)} missing under data_root" + (f" (first: {miss[0]})" if miss else ""))
        write(d, RP.RESULTS / dst, a.force)

    pr = pd.read_csv(SP / "ff_official_pairs.csv", dtype=str).assign(order=lambda x: x.order.astype(int)).sort_values(["split", "order"])
    for k, g in pr.groupby("split"):
        write(json.dumps([[r.video_a, r.video_b] for r in g.itertuples()], indent=2), RP.RESULTS / "G" / "ff_official_splits" / f"{k}.json", a.force)

    write(pd.read_csv(SP / "celebdfpp_official" / "l1_items.csv", dtype=str, keep_default_na=False), RP.RESULTS / "L" / "l1_items.csv", a.force)


if __name__ == "__main__":
    main()
