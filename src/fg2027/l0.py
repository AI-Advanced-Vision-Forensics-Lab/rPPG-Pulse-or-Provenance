#!/usr/bin/env python3
"""
l0.py — L0: overlap audit of the earlier benchmarks' official splits (no training).

(a) Celeb-DF-v2. The original Celeb-DF-v2 List_of_testing_videos.txt is not on this machine; the test list used is the
    Celeb-DF-v2 portion of the Celeb-DF++ list (Celeb-real + YouTube-real + FaceSwap/Celeb-DF-v2 entries = 178 reals and 340
    fakes, the same counts as the original v2 list; identity with the original file could not be checked byte for byte).
    Universe = Celeb-real (590) + YouTube-real (300) + Celeb-DF-v2 fakes (5,639) on disk; train = universe minus test.
    Same statistics as L1: identity overlap, identity-pair overlap between test and training fakes (either order), test
    fakes whose base real video idA_NNNN is a training real (+ the real-side and training-side counts).
(b) FaceForensics++. Official split files (G/ff_official_splits/{train,val,test}.json, from github.com/ondyari/FaceForensics):
    lists of pairs [target, source]. Checks: a real source video id in more than one split; a manipulated pair (either order)
    in more than one split; within each split, whether both directions of a pair are present.
    Person identity is NOT determinable from the files: FF++ ships no identity labels (videos are YouTube ids 000–999), so
    the same person appearing in two different video ids cannot be detected without an extra face-matching step.
Outputs: results/fg2027/L/l0_celebdfv2_items.csv, l0_celebdfv2_summary.csv, l0_ff_summary.csv, l0_ff_items.csv
"""

import json
import sys

sys.dont_write_bytecode = True
import pandas as pd

import fglib as L
import l1

OUT = L.FG / "L"


def celebdfv2():
    d, missing = l1.inventory()
    d = d[(d.kind == "real") | (d.method == "Celeb-DF-v2")].copy()
    d = l1.audit(d)
    s = l1.summarize(d)
    return d, s, missing


def ff():
    sp = {k: json.loads((L.FG / "G" / "ff_official_splits" / f"{k}.json").read_text()) for k in ("train", "val", "test")}
    vid_split, pair_split, rows = {}, {}, []
    for k, pairs in sp.items():
        for a, b in pairs:
            for v in (a, b): vid_split.setdefault(v, set()).add(k)
            pair_split.setdefault(frozenset((a, b)), set()).add(k)
            rows.append(dict(split=k, target=a, source=b))
    items = pd.DataFrame(rows)
    out = []
    for k in ("train", "val", "test"):
        vids = {v for p in sp[k] for v in p}
        pairs = [frozenset(p) for p in sp[k]]
        out.append(dict(split=k, n_pairs=len(sp[k]), n_videos=len(vids),
                        videos_in_other_split=sum(len(vid_split[v]) > 1 for v in vids),
                        pct_videos_in_other_split=round(100 * sum(len(vid_split[v]) > 1 for v in vids) / max(len(vids), 1), 2),
                        pairs_in_other_split=sum(len(pair_split[p]) > 1 for p in set(pairs)),
                        pct_pairs_in_other_split=round(100 * sum(len(pair_split[p]) > 1 for p in set(pairs)) / max(len(set(pairs)), 1), 2),
                        pairs_listed_in_one_direction_only=sum(1 for a, b in sp[k] if [b, a] not in sp[k]),
                        videos_used_in_multiple_pairs_within_split=sum(1 for v in vids if sum(v in p for p in sp[k]) > 1),
                        person_identity="not determinable from the split files (no identity labels in FF++)"))
    allv = set(vid_split)
    out.append(dict(split="all", n_pairs=sum(len(v) for v in sp.values()), n_videos=len(allv),
                    videos_in_other_split=sum(len(s) > 1 for s in vid_split.values()),
                    pct_videos_in_other_split=round(100 * sum(len(s) > 1 for s in vid_split.values()) / len(allv), 2),
                    pairs_in_other_split=sum(len(s) > 1 for s in pair_split.values()),
                    pct_pairs_in_other_split=round(100 * sum(len(s) > 1 for s in pair_split.values()) / len(pair_split), 2),
                    person_identity="not determinable from the split files (no identity labels in FF++)"))
    return items, pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, s, missing = celebdfv2()
    L.write_csv_atomic(OUT / "l0_celebdfv2_items.csv", d); L.write_csv_atomic(OUT / "l0_celebdfv2_summary.csv", s)
    it, fs = ff()
    L.write_csv_atomic(OUT / "l0_ff_items.csv", it); L.write_csv_atomic(OUT / "l0_ff_summary.csv", fs)
    cols = [c for c in s.columns if c.endswith("_pct") or c.endswith("_n") or c in ("split", "level", "category", "method", "n_items")]
    print("Celeb-DF-v2: test", int((d.split == "test").sum()), "train", int((d.split == "train").sum()))
    print(s[s.level != "method"][cols].to_string(index=False))
    print(fs.drop(columns=["person_identity"]).to_string(index=False))


if __name__ == "__main__":
    main()
