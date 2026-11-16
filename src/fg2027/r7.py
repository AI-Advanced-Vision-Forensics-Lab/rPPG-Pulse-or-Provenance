#!/usr/bin/env python3
"""
r7.py — R7: extraction failures and excluded videos per dataset, class and method (no new extraction).
For every extraction store used in the paper: sample size, status counts (ok / too_short / no_face / no_window / error /
missing file), windows extracted, and dataset-specific exclusions:
  C/extract/<set>  (traces + RhythmFormer; stored-waveform sets also lose windows whose stored Paper-1 waveform is missing)
  R/extract/<set>  (R1/R2 matched sampling: excluded when < 160 native frames or no RhythmFormer window 0)
  P/extract, I/extract, H/extract, Q/extract (one row per store), feature cache (E1/E2/L2: videos without all three features)
→ R/r7_failures.csv (per dataset × class × method) and R/r7_summary.csv (per dataset × class)
"""

import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import c_train as T
import fglib as L
import r_lib as R

FG = L.FG


def sample_map(name):
    if name in ("f_native",): s = pd.read_csv(FG / "F" / "f_sample.csv"); return {r.key: (r.kind, r.method) for r in s.itertuples()}
    if name in ("g_native",): s = pd.read_csv(FG / "G" / "g_sample.csv", dtype={"stem": str}); return {r.key: (r.kind, r.method) for r in s.itertuples()}
    if name in ("yt_native", "yt_fps30"): return {p.stem: ("real", "YouTube-real") for p in (C.CELEB / "YouTube-real").glob("*.mp4")}
    if name == "full_native":
        v = C.tf_videos(); return {r.key: (r.kind, r.key.split("__")[0] if r.kind == "fake" else "Celeb-real") for r in v.itertuples()}
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    if name in ("fps25", "res25") or name.startswith("fps25_crf"): s = s[s.method != "EchoMimic"]
    if name in ("j1b_ctl", "j1b_mod"): s = pd.read_csv(FG / "J" / "j1b_sample.csv")
    return {r.key: (r.kind, r.method if r.kind == "fake" else "Celeb-real") for r in s.itertuples()}


def store(dataset, d, smap, stored_rf=False, r1=False):
    rows = []
    files = {p.stem: p for p in d.glob("*.npz")} if d.exists() else {}
    for key, (kind, method) in smap.items():
        p = files.get(key)
        r = dict(dataset=dataset, key=key, kind=kind, method=method)
        if p is None: r.update(status="not extracted (missing input or skipped)"); rows.append(r); continue
        z = np.load(p); st = str(z["status"]) if "status" in z.files else "ok"
        r["status"] = st.split(":")[0]
        w = z["windows"].tolist() if "windows" in z.files else []
        r["n_windows"] = len(w)
        if stored_rf and st == "ok":
            stem = key.split("__", 1)[1] if "__" in key else key
            n_drop = 0
            for k in w:
                if dataset.endswith("g_native"):
                    mm, ss, _ = T.g_map().get(key, (method, stem, None)); f = T.stored_rf(mm, kind, ss, k, "g_native")
                else:
                    f = T.stored_rf(method, kind, stem, k, "f_native" if dataset.endswith("f_native") else None)
                n_drop += not f.exists()
            r["windows_dropped_no_stored_rf"] = n_drop
        if r1 and st == "ok":
            r["r1_excluded_lt160_frames"] = int(int(z["n_read"]) < 160)
        rows.append(r)
    return rows


def main():
    out = []
    for s in ("native", "fps30", "reenc_native_fps", "fps25", "res_norm", "res25", "fps25_crf35", "fps25_crf40", "yt_native", "f_native", "g_native"):
        out += store(f"C/{s}", C.CX / "extract" / s, sample_map(s), stored_rf=s in ("f_native", "g_native"))
    for s in ("native", "fps25", "f_native", "g_native", "yt_native"):
        rows = store(f"R/{s}", R.RD / "extract" / s, sample_map(s), r1=True)
        vs = set(R.video_set(s, 160, need_rf=(s != "yt_native")))
        for r in rows:
            if r.get("status") == "ok": r["r1_in_matched_set"] = int(r["key"] in vs)
        out += rows
    for name, d in (("P1/native", FG / "P" / "extract" / "native"), ("P1/fps25", FG / "P" / "extract" / "fps25"), ("P1/f_native", FG / "P" / "extract" / "f_native"),
                    ("P1/g_native", FG / "P" / "extract" / "g_native"), ("I/native", FG / "I" / "extract" / "native"), ("I/f_native", FG / "I" / "extract" / "f_native"),
                    ("I/g_native", FG / "I" / "extract" / "g_native"), ("H3/g_native", FG / "H" / "extract")):
        files = list(d.glob("*.npz"))
        for p in files:
            z = np.load(p); key = str(z["key"]) if "key" in z.files else p.stem
            kind = str(z["kind"]) if "kind" in z.files else "?"; method = str(z["method"]) if "method" in z.files else "?"
            out.append(dict(dataset=name, key=key, kind=kind, method=method if kind == "fake" else "real", status=str(z["status"]).split(":")[0] if "status" in z.files else "ok"))
    q = pd.read_csv(FG / "Q" / "q1_sample.csv")
    for v in ("real_full", "a", "a2", "real_crop", "b"):
        for k in q.key:
            p = FG / "Q" / "extract" / v / f"{k}.npz"
            out.append(dict(dataset="Q1", key=k, kind="real" if v.startswith("real") else "fake", method=v,
                            status=("ok" if str(np.load(p)["status"]) == "ok" else "fail") if p.exists() else "not generated / not extracted"))
    meta = pd.read_csv(FG / "cache" / "celeb_meta.csv", keep_default_na=False); have = set(meta.stem)
    it = pd.read_csv(FG / "L" / "l1_items.csv", keep_default_na=False, dtype=str)
    for r in it.itertuples():
        cs = r.stem if r.kind == "real" else f"{r.method}__{r.stem}"
        out.append(dict(dataset="feature cache (E1/E2/L2)", key=cs, kind=r.kind, method=r.method, status="ok" if cs in have else "missing rPPG/DCT/CLIP feature"))
    d = pd.DataFrame(out)
    agg = {"n": ("key", "size"), "ok": ("status", lambda s: int((s == "ok").sum()))}
    f = d.assign(failed=lambda x: (x.status != "ok").astype(int))
    tab = f.groupby(["dataset", "kind", "method"]).agg(n=("key", "size"), ok=("status", lambda s: int((s == "ok").sum())), failed=("failed", "sum"),
                                                     reasons=("status", lambda s: "; ".join(f"{k}: {v}" for k, v in s[s != "ok"].value_counts().items())))
    for c in ("windows_dropped_no_stored_rf", "r1_excluded_lt160_frames", "r1_in_matched_set"):
        if c in f: tab[c] = f.groupby(["dataset", "kind", "method"])[c].sum(min_count=1)
    tab = tab.reset_index()
    L.write_csv_atomic(R.RD / "r7_failures.csv", tab)
    summ = tab.groupby(["dataset", "kind"])[[c for c in ("n", "ok", "failed", "windows_dropped_no_stored_rf", "r1_excluded_lt160_frames", "r1_in_matched_set") if c in tab]].sum().reset_index()
    L.write_csv_atomic(R.RD / "r7_summary.csv", summ)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
