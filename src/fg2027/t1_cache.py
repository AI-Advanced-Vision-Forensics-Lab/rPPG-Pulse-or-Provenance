#!/usr/bin/env python3
"""
t1_cache.py — T1: matched cache (one row per VIDEO = window 0, frames 0–159) in the fglib cache format, plus checks.
  build   T/root/cache/celeb.npz + celeb_meta.csv and ff.npz + ff_meta.csv (same columns / order rules as build_cache.py):
            W  window-0 RhythmFormer waveform, per-window z-score — fakes: the stored per-video waveform (extract_waveforms_*: early
               stop at 160 frames = frames 0–159); reals: the stored _w0 waveform (frames 0–159)
            D  window-0 lip DCT at frame 80 (t1_extract), C  window-0 CLIP (t1_extract)
          + T/root/L/xception_celeb.npz / xception_ff.npz (stems, X) in the l2.XCACHE format (window-0 Xception).
          Inclusion: t1_extract status ok (>= 160 decodable frames, lip landmarks at frame 80) AND a stored window-0 waveform —
          the original rule (all three features) restricted to window 0. Old cache untouched.
  verify  (a) CLIP / Xception vs the old stores on videos with exactly 160 frames (old 10 frames = total·i/10 = 0, 16, …, 144 =
          the window-0 frames), cosine similarity; (b) lip DCT vs dct_*_lip.csv for fakes with 160–161 frames (old frame
          total // 2 = 80); (c) W is the stored waveform itself (identical by construction; checked on rows).
          → T/t1_verification.csv ; coverage per store → T/t1_coverage.csv
"""

import argparse
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import fglib as L

TD = L.FG / "T"; CD = TD / "root" / "cache"; FD = TD / "feat"; XC = TD / "root" / "L"


def zscore(w): return (w - w.mean()) / (w.std() + 1e-6)


def feat(ds, key):
    p = FD / ds / f"{key}.npz"
    if not p.exists(): return None
    z = np.load(p)
    return z if str(z["status"]) == "ok" else None


def build_celeb():
    wave = L.DATA / "waveforms" / "CelebDF"
    celeb_ids = {p.stem.split('_')[0] for p in (L.DATA / "Celeb-DF-v3" / "Celeb-real").glob("*.mp4")}
    tl = pd.read_csv(L.DATA / "Celeb-DF-v3" / "List_of_testing_videos.txt", sep=" ", header=None, names=["label", "path"])
    test_reals = {p.split("/")[1][:-4] for p in tl.loc[tl.label == 1, "path"]}
    rows, W, D, Cc, X, cov = [], [], [], [], [], {}
    for cat, method in L.METHOD_ORDER:
        for p in sorted((wave / L.CAT_DIR[cat] / method).glob("*.npy")):
            key = f"{method}__{p.stem}"; z = feat("celeb", key); cov[method] = cov.get(method, [0, 0]); cov[method][0] += 1
            if z is None: continue
            cov[method][1] += 1
            ids = [t for t in re.findall(r"id\d+", p.stem) if t in celeb_ids]
            rows.append(dict(kind="fake", dataset="celeb", method=method, category=cat, stem=key, window=key, ids="|".join(ids), in_testlist=False))
            W.append(zscore(np.load(p).astype(np.float32))); D.append(z["dct"]); Cc.append(z["clip"]); X.append(z["xcep"])
    for src in ("Celeb-real", "YouTube-real"):
        for p in sorted((wave / src).glob("*_w0.npy")):
            base = p.stem[:-3]; z = feat("celeb", base); cov[src] = cov.get(src, [0, 0]); cov[src][0] += 1
            if z is None: continue
            cov[src][1] += 1
            rows.append(dict(kind="real", dataset="celeb", method=src, category="real", stem=base, window=p.stem,
                             ids=base.split('_')[0] if base.startswith("id") else "", in_testlist=base in test_reals))
            W.append(zscore(np.load(p).astype(np.float32))); D.append(z["dct"]); Cc.append(z["clip"]); X.append(z["xcep"])
    return pd.DataFrame(rows), np.stack(W), np.stack(D), np.stack(Cc), np.stack(X), cov


def build_ff():
    wave = L.DATA / "waveforms" / "FaceForensics++"
    rows, W, D, Cc, X, cov = [], [], [], [], [], {}
    for method in L.FF_METHODS:
        for p in sorted((wave / method).glob("*.npy")):
            raw = p.stem.split("__", 1)[1]; z = feat("ff", p.stem); cov[method] = cov.get(method, [0, 0]); cov[method][0] += 1
            if z is None: continue
            cov[method][1] += 1
            rows.append(dict(kind="fake", dataset="ff", method=method, category="FF", stem=raw, window=p.stem, ids="", in_testlist=False, vid=p.stem))
            W.append(zscore(np.load(p).astype(np.float32))); D.append(z["dct"]); Cc.append(z["clip"]); X.append(z["xcep"])
    for p in sorted((wave / "original").glob("*_w0.npy")):
        base = p.stem[:-3]; raw = base.split("__", 1)[1]; z = feat("ff", base); cov["original"] = cov.get("original", [0, 0]); cov["original"][0] += 1
        if z is None: continue
        cov["original"][1] += 1
        rows.append(dict(kind="real", dataset="ff", method="original", category="real", stem=raw, window=p.stem, ids="", in_testlist=False, vid=base))
        W.append(zscore(np.load(p).astype(np.float32))); D.append(z["dct"]); Cc.append(z["clip"]); X.append(z["xcep"])
    return pd.DataFrame(rows), np.stack(W), np.stack(D), np.stack(Cc), np.stack(X), cov


def cmd_build(a):
    CD.mkdir(parents=True, exist_ok=True); cov_rows = []
    for name, fn in (("celeb", build_celeb), ("ff", build_ff)):
        if a.only and name != a.only: continue
        meta, W, D, Cc, X, cov = fn()
        tmp = CD / f"{name}.npz.tmp.npz"; np.savez(tmp, W=W, D=D, C=Cc); tmp.rename(CD / f"{name}.npz")
        L.write_csv_atomic(CD / f"{name}_meta.csv", meta)
        key = meta.stem.values if name == "celeb" else meta.vid.values
        XC.mkdir(parents=True, exist_ok=True)               # l2.XCACHE location under T/root
        tmp = XC / f"xception_{name}.npz.tmp.npz"; np.savez(tmp, stems=key.astype(str), X=X); tmp.rename(XC / f"xception_{name}.npz")
        for g, (n_all, n_ok) in cov.items(): cov_rows.append(dict(dataset=name, group=g, videos_with_stored_waveform=n_all, in_matched_cache=n_ok))
        print(name, len(meta), "rows")
    # store-level coverage (all extracted videos)
    st = []
    for p in FD.rglob("*.npz"):
        z = np.load(p); st.append(dict(dataset=p.parent.name, group=str(z["group"]), status=str(z["status"]).split(":")[0]))
    s = pd.DataFrame(st).groupby(["dataset", "group", "status"]).size().unstack("status", fill_value=0).reset_index()
    L.write_csv_atomic(TD / "t1_store_status.csv", s)
    cp = TD / "t1_coverage.csv"
    if a.only and cp.exists():                         # keep the coverage rows of the dataset not rebuilt
        old = pd.read_csv(cp); cov_rows = old[old.dataset != a.only].to_dict("records") + cov_rows
    L.write_csv_atomic(cp, pd.DataFrame(cov_rows)); print(pd.DataFrame(cov_rows).to_string(index=False))


def cos(a, b): a, b = np.ravel(a), np.ravel(b); return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cmd_verify(a):
    out = []
    man = pd.read_csv(L.DATA / "xception_manifest.csv")
    xpath = dict(zip(man.video_id.astype(str), man.feature_path))
    dct_old = {}
    for f in ("dct_celebdf_lip.csv", "dct_ff_lip.csv"):
        d = pd.read_csv(L.DATA / f); dct_old.update(dict(zip(d.video_id, d[L.DCT_COLS].to_numpy(np.float32))))
    n160 = {"clip": 0, "dct": 0}
    for p in sorted(FD.rglob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok": continue
        key, ds, nt = str(z["key"]), p.parent.name, int(z["n_total"])
        grp = str(z["group"]); fake = not (grp.endswith("Celeb-real") or grp.endswith("YouTube-real") or grp.endswith("original"))
        if nt == 160 and n160["clip"] < 25:
            if ds == "celeb":
                meth = key.split("__")[0] if "__" in key else grp.split("/")[-1]
                cdir = L.DATA / "clip_features" / "celeb"
                cf = (cdir / L.CAT_DIR[L.CAT_OF[meth]] / meth / f"{key.split('__', 1)[1]}.npy") if fake else (cdir / grp.split("/")[-1] / f"{key}.npy")
            else:
                meth, raw = key.split("__", 1); cf = L.DATA / "clip_features" / "ff" / meth / f"{raw}.npy"
            xf = L.DATA / xpath[key] if key in xpath else None
            out.append(dict(check="CLIP vs old store (160-frame video)", key=key, cosine=cos(np.load(cf), z["clip"]) if cf.exists() else np.nan))
            if xf is not None and xf.exists(): out.append(dict(check="Xception vs old store (160-frame video)", key=key, cosine=cos(np.load(xf), z["xcep"])))
            n160["clip"] += 1
        if fake and nt in (160, 161) and key in dct_old and n160["dct"] < 25:
            out.append(dict(check="lip DCT vs old store (fake, frame 80)", key=key, max_abs_diff=float(np.abs(dct_old[key] - z["dct"]).max()),
                            cosine=cos(dct_old[key], z["dct"]))); n160["dct"] += 1
    m = pd.read_csv(CD / "celeb_meta.csv", keep_default_na=False).head(5); W = np.load(CD / "celeb.npz")["W"][:5]
    for i, r in m.iterrows():
        meth = r.method; f = L.DATA / "waveforms" / "CelebDF" / L.CAT_DIR[L.CAT_OF[meth]] / meth / f"{r.stem.split('__', 1)[1]}.npy"
        out.append(dict(check="W = stored window-0 waveform (z-scored)", key=r.stem, max_abs_diff=float(np.abs(zscore(np.load(f).astype(np.float32)) - W[i]).max())))
    d = pd.DataFrame(out); L.write_csv_atomic(TD / "t1_verification.csv", d)
    print(d.groupby("check").agg(n=("key", "size"), cos_min=("cosine", "min"), cos_med=("cosine", "median"), diff_max=("max_abs_diff", "max")).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--only")
    a = ap.parse_args(); TD.mkdir(parents=True, exist_ok=True)
    {"build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
