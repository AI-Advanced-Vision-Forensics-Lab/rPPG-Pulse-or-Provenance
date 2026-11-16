#!/usr/bin/env python3
"""
c_meta.py — C2a: container/stream metadata of TF videos (and of the normalized variants).

ffprobe is not available (imageio-ffmpeg ships ffmpeg only), so fields are parsed from
`ffmpeg -hide_banner -i FILE` and the keyframe interval from
`ffmpeg -skip_frame nokey -i FILE -vf showinfo -f null -` (decodes keyframes only).
Fields: codec, profile, pix_fmt, width, height, fps, tbn, stream_kbps, container_kbps, duration,
container_encoder (format 'encoder' tag), stream_encoder, major_brand, handler_name, has_audio,
n_keyframes, mean / max keyframe interval (frames).

Usage: c_meta.py --set original|sample:VARIANT [--dry]
Outputs: results/fg2027/C/c2a_metadata_<set>.csv, c2a_summary_<set>.csv, c2a_separability_<set>.csv
"""

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import c_lib as C
import fglib as L

FF = C.ffmpeg_exe()


def probe(path):
    r = dict(path=str(path))
    try:
        txt = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True, timeout=120).stderr
    except Exception as e:
        r["error"] = str(e); return r
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+).*?bitrate: (\d+) kb/s", txt)
    if m:
        r["duration"] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); r["container_kbps"] = int(m[4])
    v = re.search(r"Stream #\S+.*?: Video: (.*)", txt)
    if v:
        s = v[1]
        cm = re.match(r"(\w+)(?: \(([^)]*)\))?", s)
        r["codec"] = cm[1] if cm else None
        r["profile"] = cm[2] if cm and cm[2] and "/" not in cm[2] else None
        pm = re.search(r"\), (\w+)[(,]", s) or re.search(r", (yuv\w+|rgb\w+|gray\w*|nv\w+)", s)
        r["pix_fmt"] = pm[1] if pm else None
        wh = re.search(r", (\d{2,5})x(\d{2,5})", s)
        if wh: r["width"], r["height"] = int(wh[1]), int(wh[2])
        b = re.search(r"(\d+) kb/s", s); r["stream_kbps"] = int(b[1]) if b else None
        f = re.search(r"([\d.]+) fps", s); r["fps"] = float(f[1]) if f else None
        t = re.search(r"([\d.]+k?) tbn", s); r["tbn"] = t[1] if t else None
    r["has_audio"] = bool(re.search(r"Stream #\S+.*?: Audio:", txt))
    head = txt.split("Stream #")[0]
    e = re.search(r"^\s+encoder\s*:\s*(.+)$", head, re.M); r["container_encoder"] = e[1].strip() if e else None
    after = txt.split("Video:", 1)[1] if "Video:" in txt else ""
    se = re.search(r"^\s+encoder\s*:\s*(.+)$", after, re.M); r["stream_encoder"] = se[1].strip() if se else None
    mb = re.search(r"major_brand\s*:\s*(\S+)", txt); r["major_brand"] = mb[1] if mb else None
    hn = re.search(r"handler_name\s*:\s*(.+)", after); r["handler_name"] = hn[1].strip() if hn else None
    try:
        k = subprocess.run([FF, "-hide_banner", "-skip_frame", "nokey", "-i", str(path), "-vf", "showinfo",
                            "-an", "-f", "null", "-"], capture_output=True, text=True, timeout=300).stderr
        pts = [float(x) for x in re.findall(r"pts_time:([\d.]+)", k)]
        r["n_keyframes"] = len(pts)
        if len(pts) > 1 and r.get("fps"):
            d = np.diff(pts) * r["fps"]
            r["kf_interval_mean"], r["kf_interval_max"] = float(d.mean()), float(d.max())
        elif len(pts) == 1 and r.get("fps") and r.get("duration"):
            r["kf_interval_mean"] = r["kf_interval_max"] = float(r["duration"] * r["fps"])   # one GOP = whole clip
    except Exception as e:
        r["kf_error"] = str(e)[:100]
    return r


def separability(df):
    """Per field: perfect / near-perfect separation of real vs fake."""
    out = []
    y = (df.kind == "fake").values
    for col in ["codec", "profile", "pix_fmt", "width", "height", "fps", "tbn", "stream_kbps", "container_kbps",
                "duration", "container_encoder", "stream_encoder", "major_brand", "handler_name", "has_audio",
                "n_keyframes", "kf_interval_mean", "kf_interval_max"]:
        if col not in df: continue
        s = df[col]
        num = pd.api.types.is_numeric_dtype(s) and s.dtype != bool
        if num and s.notna().sum() > 1 and s.nunique() > 2:
            ok = s.notna().values
            a = roc_auc_score(y[ok], s.values[ok]); a = max(a, 1 - a)
            out.append(dict(field=col, type="numeric", single_feature_auc=round(a, 4),
                            flag="PERFECT" if a >= 0.9999 else "NEAR-PERFECT" if a >= 0.99 else ""))
        else:
            sv = s.astype(str)
            rv, fv = set(sv[~y]), set(sv[y])
            shared = rv & fv
            f_in_shared = float(sv[y].isin(shared).mean()); r_in_shared = float(sv[~y].isin(shared).mean())
            overlap = max(f_in_shared, r_in_shared)
            out.append(dict(field=col, type="categorical", real_values="; ".join(sorted(rv))[:200],
                            fake_values="; ".join(sorted(fv))[:200],
                            frac_fake_with_real_value=round(f_in_shared, 4), frac_real_with_fake_value=round(r_in_shared, 4),
                            flag="PERFECT" if not shared else "NEAR-PERFECT" if overlap < 0.01 else ""))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="original"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.set == "original":
        vids = C.tf_videos()
        yt = sorted((C.CELEB / "YouTube-real").glob("*.mp4"))
        vids = pd.concat([vids, pd.DataFrame(dict(key=[p.stem for p in yt], kind="real", method="YouTube-real",
                                                  stem=[p.stem for p in yt], path=[str(p) for p in yt]))])
    else:
        variant = a.set.split(":", 1)[1]
        vids = pd.read_csv(C.CX / "c2b_sample.csv")
        if variant in ("fps25", "res25") or variant.startswith("fps25_crf"):
            vids = vids[vids.method != "EchoMimic"]
        if variant != "native":
            vids["path"] = [str(C.NORM_DIR / variant / r.relpath) for r in vids.itertuples()]
    if a.dry:
        vids = vids.groupby("method").head(3) if a.set == "original" else C.dry_subset(vids)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(probe, vids.path))
    df = vids.reset_index(drop=True).join(pd.DataFrame(res).drop(columns="path"))
    tag = a.set.replace(":", "_") + ("_dry" if a.dry else "")
    out = C.CX; out.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(out / f"c2a_metadata_{tag}.csv", df)
    cols = ["codec", "profile", "pix_fmt", "width", "height", "fps", "container_encoder", "stream_encoder",
            "major_brand", "has_audio"]
    summ = []
    for m, g in df.groupby("method"):
        r = dict(method=m, kind=g.kind.iloc[0], n=len(g))
        for c in cols:
            if c in g: r[c] = "; ".join(f"{k}:{v}" for k, v in g[c].astype(str).value_counts().head(4).items())
        for c in ("stream_kbps", "container_kbps", "duration", "kf_interval_mean"):
            if c in g and g[c].notna().any(): r[c + "_median"] = round(float(g[c].median()), 2)
        summ.append(r)
    L.write_csv_atomic(out / f"c2a_summary_{tag}.csv", pd.DataFrame(summ))
    tf = df[df.method != "YouTube-real"]
    sep = separability(tf)
    L.write_csv_atomic(out / f"c2a_separability_{tag}.csv", sep)
    print(sep.to_string(index=False))


if __name__ == "__main__":
    main()
