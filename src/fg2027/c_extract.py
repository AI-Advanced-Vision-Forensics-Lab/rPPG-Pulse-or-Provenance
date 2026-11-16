#!/usr/bin/env python3
"""
c_extract.py — signal extraction worker for the C experiments (one shard of one video set).

Sets:
  full_native      all TF fakes + all Celeb-real, original files, green/CHROM/background/RGB stats
                   (no RhythmFormer: C1 uses the stored Paper-1 RhythmFormer waveforms)
  native | fps30 | reenc_native_fps
                   the C2b sample, with RhythmFormer + frame-shuffled RhythmFormer as well
Output: results/fg2027/C/extract/<set>/<key>.npz   (atomic; existing files are skipped)
Usage:  c_extract.py --set SET --shard i --nshards n [--dry]
"""

import argparse
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L


def jobs(set_name):
    if set_name == "full_native":
        v = C.tf_videos()
        return [(r.key, r.kind, r.path) for r in v.itertuples()], False
    if set_name in ("yt_native", "yt_fps30"):            # D4: YouTube-real (no RhythmFormer)
        yt = sorted((C.CELEB / "YouTube-real").glob("*.mp4"))
        if set_name == "yt_native":
            return [(p.stem, "real", str(p)) for p in yt], False
        return [(p.stem, "real", str(C.NORM_DIR / "yt_fps30" / "real" / p.name)) for p in yt], False
    if set_name in ("j1b_ctl", "j1b_mod"):                # J1b: 200-video intervention set (dry: _dry sample)
        f = L.FG / "J" / "j1b_sample.csv"
        fd = L.FG / "J" / "j1b_sample_dry.csv"
        s = pd.read_csv(f if f.exists() else fd)
        return [(r.key, r.kind, str(C.NORM_DIR / set_name / r.relpath)) for r in s.itertuples()], True
    if set_name == "g_native":                            # G2/G3: FF++ sample (official split), RF on for rppg_shuf
        g = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str})
        return [(r.key, r.kind, r.path) for r in g.itertuples()], True
    if set_name == "f_native":                            # F2/F3: FS/FR sample + Celeb-real (RF on for rppg_shuf)
        f = pd.read_csv(L.FG / "F" / "f_sample.csv")
        return [(r.key, r.kind, r.path) for r in f.itertuples()], True
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    if set_name == "res_norm":                            # D5: green/CHROM only
        return [(r.key, r.kind, str(C.NORM_DIR / "res_norm" / r.relpath)) for r in s.itertuples()], False
    if set_name == "native":
        return [(r.key, r.kind, r.path) for r in s.itertuples()], True
    if set_name in ("fps25", "res25") or set_name.startswith("fps25_crf"):   # D7/H1/J6: EchoMimic (24 fps) excluded
        s = s[s.method != "EchoMimic"]
    return [(r.key, r.kind, str(C.NORM_DIR / set_name / r.relpath)) for r in s.itertuples()], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import torch
    L.set_determinism(); torch.set_num_threads(2)
    js, with_rf = jobs(a.set)
    if a.dry:   # same 2-per-method subset as c_sample --dry; outputs are real (skipped later)
        if a.set.startswith("j1b_"):
            sub = [j[0] for j in js]                      # J1b dry sample is already tiny
        elif a.set.startswith("yt_"):
            sub = [j[0] for j in js[:3]]
        elif a.set == "f_native":
            sub = C.dry_subset(pd.read_csv(L.FG / "F" / "f_sample.csv")).key.tolist()
        elif a.set == "g_native":
            sub = C.dry_subset(pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str})).key.tolist()
        else:
            sub = C.dry_subset(pd.read_csv(C.CX / "c2b_sample.csv")).key.tolist() if a.set != "full_native" \
                else C.dry_subset(C.tf_videos()).key.tolist()
        js = [j for j in js if j[0] in set(sub)]
    js = js[a.shard::a.nshards]
    outdir = C.CX / "extract" / a.set
    t0, n_ok, n_bad, n_skip = time.time(), 0, 0, 0
    for i, (key, kind, path) in enumerate(js):
        out = outdir / f"{key}.npz"
        if out.exists():
            n_skip += 1; continue
        if not os.path.exists(path):          # input not produced yet: write nothing, so a later run retries it
            print(f"missing input, skipped: {path}", flush=True); continue
        try:
            d = C.extract_video(path, kind, key, with_rf=with_rf)
        except Exception as e:
            d = dict(status=f"error:{type(e).__name__}:{str(e)[:120]}", windows=[])
        d["key"], d["kind"] = key, kind
        C.save_npz(out, d)
        if d["status"] == "ok": n_ok += 1
        else: n_bad += 1
        if (i + 1) % 200 == 0:
            print(f"[{a.set} shard {a.shard}] {i + 1}/{len(js)} ok={n_ok} bad={n_bad} skip={n_skip} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"[{a.set} shard {a.shard}] DONE {len(js)} jobs ok={n_ok} bad={n_bad} skip={n_skip} {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
